"""Zero-shot evaluation on DIODE indoor/outdoor splits with random sparse input."""
import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.ours.any2full import Any2Full
from evalScripts.eval_kitti_dc import (
    load_checkpoint,
    make_model_args,
    image_metrics,
    empty_totals,
    update_totals,
    averaged_metrics,
    global_metrics,
    format_metrics,
)

RGB_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
RGB_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def _canonical_split(split: str) -> str:
    aliases = {
        "indoor": "indoors",
        "indoors": "indoors",
        "outdoor": "outdoor",
        "outdoors": "outdoor",
        "all": "all",
        "overall": "all",
    }
    if split not in aliases:
        raise ValueError(f"Unknown DIODE split: {split}")
    return aliases[split]


def _stable_seed(name: str, seed: int) -> int:
    digest = hashlib.md5(name.encode("utf-8")).hexdigest()
    return (int(digest[:8], 16) + seed) % (2**32)


def _sample_sparse(gt: np.ndarray, valid: np.ndarray, sparse_ratio: float, n_sparse, seed: int) -> np.ndarray:
    sparse = np.zeros_like(gt, dtype=np.float32)
    yx = np.argwhere(valid)
    if len(yx) == 0:
        return sparse
    n = int(n_sparse) if n_sparse is not None else int(round(len(yx) * sparse_ratio))
    n = max(1, min(n, len(yx)))
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(yx), n, replace=False)
    rows, cols = yx[chosen, 0], yx[chosen, 1]
    sparse[rows, cols] = gt[rows, cols]
    return sparse


class DIODEDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: str,
        sparse_ratio: float = 0.001,
        n_sparse=None,
        seed: int = 42,
        eval_min_depth: float = 0.6,
        eval_max_depth: float = 350.0,
    ):
        self.root = Path(root)
        self.split = _canonical_split(split)
        if self.split == "all":
            self.paths = sorted((self.root / "indoors").glob("**/*.png"))
            self.paths += sorted((self.root / "outdoor").glob("**/*.png"))
        else:
            self.paths = sorted((self.root / self.split).glob("**/*.png"))
        if not self.paths:
            raise FileNotFoundError(f"No RGB .png files found for DIODE split {self.split} under {self.root}")
        self.sparse_ratio = sparse_ratio
        self.n_sparse = n_sparse
        self.seed = seed
        self.eval_min_depth = eval_min_depth
        self.eval_max_depth = eval_max_depth

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        rgb_path = self.paths[idx]
        depth_path = rgb_path.with_name(rgb_path.stem + "_depth.npy")
        mask_path = rgb_path.with_name(rgb_path.stem + "_depth_mask.npy")
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.float32) / 255.0
        gt = np.load(depth_path).astype(np.float32).squeeze()
        depth_mask = np.load(mask_path).astype(bool)
        valid = (
            depth_mask
            & np.isfinite(gt)
            & (gt >= self.eval_min_depth)
            & (gt <= self.eval_max_depth)
        )
        dep = _sample_sparse(gt, valid, self.sparse_ratio, self.n_sparse, _stable_seed(str(rgb_path), self.seed))

        rgb_t = torch.from_numpy(rgb).permute(2, 0, 1)
        rgb_t = (rgb_t - RGB_MEAN) / RGB_STD
        return {
            "rgb": rgb_t,
            "dep": torch.from_numpy(dep).unsqueeze(0),
            "gt": torch.from_numpy(gt).unsqueeze(0),
            "valid": torch.from_numpy(valid),
            "name": rgb_path.stem,
        }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="datasets/diode")
    p.add_argument("--split", default="indoor", choices=["indoor", "indoors", "outdoor", "outdoors", "all", "overall"])
    p.add_argument("--sparse_ratio", type=float, default=0.001)
    p.add_argument("--n_sparse", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint", default="pretrained/Any2Full_vitb.pth.tar")
    p.add_argument("--encoder", default="vitb", choices=["vits", "vitb", "vitl"])
    p.add_argument("--da_ckpt_path", default=None)
    p.add_argument("--eval_min_depth", type=float, default=0.6)
    p.add_argument("--eval_max_depth", type=float, default=350.0)
    p.add_argument("--pred_clip_min", type=float, default=0.6)
    p.add_argument("--pred_clip_max", type=float, default=350.0)
    p.add_argument("--min_depth", type=float, default=1e-6)
    p.add_argument("--max_depth", type=float, default=350.0)
    p.add_argument("--clip_pred", action="store_true", default=True)
    p.add_argument("--no_clip_pred", dest="clip_pred", action="store_false")
    p.add_argument("--init_scailing", action="store_true", default=True)
    p.add_argument("--current_step", type=int, default=1000000000)
    p.add_argument("--use_dma", type=int, default=0)
    p.add_argument("--dma_eps", type=float, default=1e-6)
    p.add_argument("--dma_min_points", type=int, default=2)
    p.add_argument("--use_da_frp", type=int, default=0)
    p.add_argument("--frp_iters", type=int, default=2)
    p.add_argument("--frp_lam", type=float, default=0.2)
    p.add_argument("--frp_mu", type=float, default=0.05)
    p.add_argument("--frp_tau", type=float, default=2.0)
    p.add_argument("--frp_gamma_max", type=float, default=0.25)
    p.add_argument("--frp_residual_clip", type=float, default=0.05)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out_dir", default="eval_results/diode")
    p.add_argument("--gpus", default=None)
    args = p.parse_args()
    args.split = _canonical_split(args.split)
    if args.use_da_frp:
        args.use_dma = 1
    return args


def _make_dataset(args):
    dataset = DIODEDataset(
        args.data_root,
        split=args.split,
        sparse_ratio=args.sparse_ratio,
        n_sparse=args.n_sparse,
        seed=args.seed,
        eval_min_depth=args.eval_min_depth,
        eval_max_depth=args.eval_max_depth,
    )
    if args.limit is not None:
        dataset.paths = dataset.paths[: args.limit]
    return dataset


def _run_loop(args, dataset, device, gpu_label=None):
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)
    model = Any2Full(encoder=args.encoder, da_ckpt_path=args.da_ckpt_path, args=make_model_args(args))
    load_checkpoint(model, args.checkpoint, torch.device("cpu"))
    model = model.to(device).eval()
    totals = empty_totals()
    t0 = time.time()
    with torch.no_grad():
        for i, batch in enumerate(loader, 1):
            rgb = batch["rgb"].to(device)
            dep = batch["dep"].to(device)
            gt = batch["gt"].to(device)
            valid = batch["valid"].to(device).bool()[0].unsqueeze(0)
            pred = model({"rgb": rgb, "dep": dep})["pred"]
            if args.clip_pred:
                pred = pred.clamp(args.pred_clip_min, args.pred_clip_max)
            if not torch.any(valid):
                continue
            update_totals(totals, image_metrics(pred[0], gt[0], valid))
            if i == 1 or i % 50 == 0 or i == len(loader):
                prefix = f"[GPU{gpu_label}]" if gpu_label is not None else ""
                print(f"{prefix}[{i}/{len(loader)}] {time.time()-t0:.1f}s | {format_metrics(averaged_metrics(totals))}", flush=True)
    return totals


def _run_shard(args, gpu, shard_start, shard_end):
    dataset = _make_dataset(args)
    dataset.paths = dataset.paths[shard_start:shard_end]
    totals = _run_loop(args, dataset, torch.device(f"cuda:{gpu}"), gpu_label=gpu)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.out_dir) / f"partial_{gpu}.json").write_text(json.dumps(totals))


def _merge_partials(args, gpu_ids):
    totals = empty_totals()
    for gpu in gpu_ids:
        part_path = Path(args.out_dir) / f"partial_{gpu}.json"
        part = json.loads(part_path.read_text())
        for k in totals:
            totals[k] += part[k]
        part_path.unlink()
    return totals


def _write_outputs(args, dataset, totals):
    avg = averaged_metrics(totals)
    glob = global_metrics(totals)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sparse_desc = f"{args.sparse_ratio:g} of valid GT pixels" if args.n_sparse is None else f"{args.n_sparse} random valid GT points"
    lines = [
        f"Dataset        : DIODE {args.split}",
        f"Data directory : {args.data_root}",
        f"Samples loaded : {len(dataset)}",
        f"Samples evaled : {totals['num_images']}",
        f"Valid pixels   : {totals['valid_pixels']}",
        f"Checkpoint     : {args.checkpoint}",
        f"Sparse input   : {sparse_desc}",
        "Depth scale    : 1.0 (.npy metric depth)",
        f"Valid GT mask  : depth_mask == 1 and gt >= {args.eval_min_depth} and gt <= {args.eval_max_depth}",
        f"Pred clip      : {args.clip_pred} [{args.pred_clip_min}, {args.pred_clip_max}]",
        f"Use DMA        : {args.use_dma}",
        f"Use DA-FRP     : {args.use_da_frp}",
        "",
        "[per-image mean]",
        f"RMSE           {avg['rmse']:.4f}",
        f"MAE            {avg['mae']:.4f}",
        f"iRMSE          {avg['irmse']:.4f}",
        f"iMAE           {avg['imae']:.4f}",
        f"REL            {avg['rel']:.4f}",
        f"D^1            {avg['d1']:.4f}",
        f"D^2            {avg['d2']:.4f}",
        f"D^3            {avg['d3']:.4f}",
        "[global pixel]",
        f"RMSE={glob['rmse']:.4f}, MAE={glob['mae']:.4f}, REL={glob['rel']:.4f}",
    ]
    (out_dir / "eval_diode.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved to {out_dir / 'eval_diode.txt'}")


def main():
    args = parse_args()
    dataset = _make_dataset(args)
    print(f"DIODE {args.split} samples: {len(dataset)}")
    if args.gpus:
        gpu_ids = [int(g) for g in args.gpus.split(",")]
        n = len(dataset.paths)
        sz = (n + len(gpu_ids) - 1) // len(gpu_ids)
        ctx = mp.get_context("spawn")
        procs = []
        for i, gpu in enumerate(gpu_ids):
            p = ctx.Process(target=_run_shard, args=(args, gpu, i * sz, min((i + 1) * sz, n)))
            p.start()
            procs.append((gpu, p))
        failed = []
        for gpu, p in procs:
            p.join()
            if p.exitcode != 0:
                failed.append((gpu, p.exitcode))
        if failed:
            raise RuntimeError(f"DIODE shard failed: {failed}")
        totals = _merge_partials(args, gpu_ids)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        totals = _run_loop(args, dataset, device)
    _write_outputs(args, dataset, totals)


if __name__ == "__main__":
    main()
