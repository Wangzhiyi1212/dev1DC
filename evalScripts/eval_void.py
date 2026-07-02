"""Zero-shot evaluation on VOID test split."""
import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.ours.any2full import Any2Full
from evalScripts.eval_kitti_dc import (
    load_checkpoint, make_model_args, image_metrics,
    empty_totals, update_totals, averaged_metrics, global_metrics,
    format_metrics,
)

RGB_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
RGB_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class VoidDataset(Dataset):
    def __init__(self, root: str, split: str = "test", density: int = 150):
        self.root = Path(root)
        txt_dir = self.root / f"void_{density}"
        lines_img   = (txt_dir / f"{split}_image.txt").read_text().splitlines()
        lines_dep   = (txt_dir / f"{split}_sparse_depth.txt").read_text().splitlines()
        lines_gt    = (txt_dir / f"{split}_ground_truth.txt").read_text().splitlines()
        self.samples = list(zip(lines_img, lines_dep, lines_gt))

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        img_rel, dep_rel, gt_rel = self.samples[idx]
        rgb_pil = Image.open(self.root / img_rel).convert("RGB")
        rgb = torch.from_numpy(__import__("numpy").array(rgb_pil)).permute(2, 0, 1).float() / 255.0
        rgb = (rgb - RGB_MEAN) / RGB_STD

        dep_arr = __import__("numpy").array(Image.open(self.root / dep_rel)).astype("float32")
        gt_arr  = __import__("numpy").array(Image.open(self.root / gt_rel)).astype("float32")
        # VOID stores depth as uint16 in mm -> convert to metres
        dep = torch.from_numpy(dep_arr).unsqueeze(0) / 256.0
        gt  = torch.from_numpy(gt_arr).unsqueeze(0)  / 256.0
        return {"rgb": rgb, "dep": dep, "gt": gt, "name": Path(img_rel).stem}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="datasets/void_release")
    p.add_argument("--density", type=int, default=150, choices=[150, 500, 1500])
    p.add_argument("--checkpoint", default="pretrained/Any2Full_vitb.pth.tar")
    p.add_argument("--encoder", default="vitb", choices=["vits", "vitb", "vitl"])
    p.add_argument("--da_ckpt_path", default=None)
    p.add_argument("--eval_min_depth", type=float, default=0.2)
    p.add_argument("--eval_max_depth", type=float, default=5.0)
    p.add_argument("--pred_clip_min", type=float, default=0.1)
    p.add_argument("--pred_clip_max", type=float, default=8.0)
    p.add_argument("--min_depth", type=float, default=1e-6)
    p.add_argument("--max_depth", type=float, default=10.0)
    p.add_argument("--clip_pred", action="store_true", default=True)
    p.add_argument("--no_clip_pred", dest="clip_pred", action="store_false")
    p.add_argument("--init_scailing", action="store_true", default=True)
    p.add_argument("--current_step", type=int, default=1000000000)
    p.add_argument("--use_dma", type=int, default=0, help="enable RAMP-DC Phase 1 DMA")
    p.add_argument("--dma_eps", type=float, default=1e-6)
    p.add_argument("--dma_min_points", type=int, default=2)
    p.add_argument("--use_da_frp", type=int, default=0, help="enable inference-only DA-FRP")
    p.add_argument("--frp_iters", type=int, default=2)
    p.add_argument("--frp_lam", type=float, default=0.2)
    p.add_argument("--frp_mu", type=float, default=0.05)
    p.add_argument("--frp_tau", type=float, default=2.0)
    p.add_argument("--frp_gamma_max", type=float, default=0.25)
    p.add_argument("--frp_residual_clip", type=float, default=0.05)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out_dir", default="eval_results/void")
    p.add_argument("--gpus", default=None)
    args = p.parse_args()
    if args.use_da_frp:
        args.use_dma = 1
    return args


def _run_shard(args, gpu, shard_start, shard_end):
    device = torch.device(f"cuda:{gpu}")
    dataset = VoidDataset(args.data_root, density=args.density)
    if args.limit is not None:
        dataset.samples = dataset.samples[:args.limit]
    dataset.samples = dataset.samples[shard_start:shard_end]
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)
    model = Any2Full(encoder=args.encoder, da_ckpt_path=args.da_ckpt_path, args=make_model_args(args))
    load_checkpoint(model, args.checkpoint, torch.device("cpu"))
    model = model.to(device).eval()
    totals = empty_totals()
    t0 = time.time()
    with torch.no_grad():
        for i, batch in enumerate(loader, 1):
            rgb = batch["rgb"].to(device); dep = batch["dep"].to(device); gt = batch["gt"].to(device)
            pred = model({"rgb": rgb, "dep": dep})["pred"]
            if args.clip_pred: pred = pred.clamp(args.pred_clip_min, args.pred_clip_max)
            valid = (gt[0] >= args.eval_min_depth) & (gt[0] <= args.eval_max_depth)
            if not torch.any(valid): continue
            update_totals(totals, image_metrics(pred[0], gt[0], valid))
            if i == 1 or i % 100 == 0 or i == len(loader):
                print(f"[GPU{gpu}][{shard_start+i}/{shard_end}] {time.time()-t0:.1f}s | {format_metrics(averaged_metrics(totals))}", flush=True)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.out_dir) / f"partial_{gpu}.json").write_text(json.dumps(totals))


def main():
    args = parse_args()
    dataset = VoidDataset(args.data_root, density=args.density)
    if args.limit is not None:
        dataset.samples = dataset.samples[:args.limit]
    print(f"VOID-{args.density} test samples: {len(dataset)}")

    if args.gpus:
        gpu_ids = [int(g) for g in args.gpus.split(",")]
        n = len(dataset.samples); sz = (n + len(gpu_ids) - 1) // len(gpu_ids)
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=_run_shard, args=(args, gpu, i*sz, min((i+1)*sz, n)))
                 for i, gpu in enumerate(gpu_ids)]
        for p in procs: p.start()
        for p in procs: p.join()
        totals = empty_totals()
        for gpu in gpu_ids:
            part = json.loads((Path(args.out_dir) / f"partial_{gpu}.json").read_text())
            for k in totals: totals[k] += part[k]
            (Path(args.out_dir) / f"partial_{gpu}.json").unlink()
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)
        model = Any2Full(encoder=args.encoder, da_ckpt_path=args.da_ckpt_path, args=make_model_args(args))
        load_checkpoint(model, args.checkpoint, device)
        model = model.to(device).eval()
        totals = empty_totals(); t0 = time.time()
        with torch.no_grad():
            for i, batch in enumerate(loader, 1):
                rgb = batch["rgb"].to(device); dep = batch["dep"].to(device); gt = batch["gt"].to(device)
                pred = model({"rgb": rgb, "dep": dep})["pred"]
                if args.clip_pred: pred = pred.clamp(args.pred_clip_min, args.pred_clip_max)
                valid = (gt[0] >= args.eval_min_depth) & (gt[0] <= args.eval_max_depth)
                if not torch.any(valid): continue
                update_totals(totals, image_metrics(pred[0], gt[0], valid))
                if i == 1 or i % 100 == 0 or i == len(loader):
                    print(f"[{i}/{len(loader)}] {time.time()-t0:.1f}s | {format_metrics(averaged_metrics(totals))}", flush=True)

    avg = averaged_metrics(totals); glob = global_metrics(totals)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"Dataset        : VOID-{args.density}",
        f"Checkpoint     : {args.checkpoint}",
        f"Use DMA        : {args.use_dma}",
        f"DMA eps/points : {args.dma_eps}/{args.dma_min_points}",
        f"Use DA-FRP     : {args.use_da_frp}",
        f"FRP iters      : {args.frp_iters}",
        f"FRP lam/mu/tau : {args.frp_lam}/{args.frp_mu}/{args.frp_tau}",
        f"FRP gamma max  : {args.frp_gamma_max}",
        f"FRP residual clip: {args.frp_residual_clip}",
        f"Samples evaled : {totals['num_images']}",
        f"Valid GT mask  : gt >= {args.eval_min_depth} and gt <= {args.eval_max_depth}",
        f"Pred clip      : {args.clip_pred} [{args.pred_clip_min}, {args.pred_clip_max}]",
        f"Depth scale    : 256.0",
        "", "[per-image mean]",
        f"RMSE           {avg['rmse']:.4f}", f"MAE            {avg['mae']:.4f}",
        f"iRMSE          {avg['irmse']:.4f}", f"iMAE           {avg['imae']:.4f}",
        f"REL            {avg['rel']:.4f}",
        f"D^1            {avg['d1']:.4f}", f"D^2            {avg['d2']:.4f}", f"D^3            {avg['d3']:.4f}",
        "[global pixel]", f"RMSE={glob['rmse']:.4f}, MAE={glob['mae']:.4f}, REL={glob['rel']:.4f}",
    ]
    (out_dir / "eval_void.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved to {out_dir / 'eval_void.txt'}")


if __name__ == "__main__":
    main()
