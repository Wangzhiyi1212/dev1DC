import argparse
import csv
import math
import sys
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataload.kitti_dc_val_loader import KittiDCValDataset
from model.ours.any2full import Any2Full
from utils.denoise import remove_outliers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Any2Full on KITTI DC val_selection_cropped")
    parser.add_argument(
        "--data_root",
        type=str,
        default="datasets/kitti_dc/depth_selection/val_selection_cropped",
        help="KITTI DC val_selection_cropped root with image/ velodyne_raw/ groundtruth_depth/",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="pretrained/Any2Full_vitb.pth.tar",
        help="Any2Full checkpoint path",
    )
    parser.add_argument("--encoder", type=str, default="vitb", choices=["vits", "vitb", "vitl"])
    parser.add_argument("--da_ckpt_path", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=1000, help="Evaluate only the first N samples")
    parser.add_argument("--depth_scale", type=float, default=256.0, help="KITTI PNG depth scale")
    parser.add_argument("--min_depth", type=float, default=1e-6)
    parser.add_argument("--max_depth", type=float, default=1000.0, help="Model output clamp max depth")
    parser.add_argument("--eval_min_depth", type=float, default=1e-4)
    parser.add_argument("--eval_max_depth", type=float, default=80.0)
    parser.add_argument("--clip_pred", action="store_true", default=True)
    parser.add_argument("--no_clip_pred", dest="clip_pred", action="store_false")
    parser.add_argument("--disable_init_scailing", dest="init_scailing", action="store_false")
    parser.set_defaults(init_scailing=True)
    parser.add_argument("--use_dma", type=int, default=0, help="enable RAMP-DC Phase 1 DMA")
    parser.add_argument("--dma_eps", type=float, default=1e-6)
    parser.add_argument("--dma_min_points", type=int, default=2)
    parser.add_argument("--use_da_frp", type=int, default=0, help="enable inference-only DA-FRP")
    parser.add_argument("--frp_iters", type=int, default=2)
    parser.add_argument("--frp_lam", type=float, default=0.2)
    parser.add_argument("--frp_mu", type=float, default=0.05)
    parser.add_argument("--frp_tau", type=float, default=2.0)
    parser.add_argument("--frp_gamma_max", type=float, default=0.25)
    parser.add_argument("--frp_residual_clip", type=float, default=0.05)
    parser.add_argument("--current_step", type=int, default=1000000000)
    parser.add_argument("--denoise", action="store_true")
    parser.add_argument("--denoise_threshold", type=float, default=2.0)
    parser.add_argument("--denoise_kernel_size", type=int, default=None)
    parser.add_argument("--denoise_min_valid", type=int, default=5)
    parser.add_argument("--out_dir", type=str, default="eval_results/kitti_dc_val_vitbb")
    parser.add_argument("--save_per_image", action="store_true")
    parser.add_argument("--gpus", type=str, default=None, help="comma-separated GPU ids for 4-GPU sharding, e.g. 0,1,2,3")
    parser.add_argument("--shard_gpu", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--shard_start", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--shard_end", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.use_da_frp:
        args.use_dma = 1
    return args


def load_checkpoint(model: Any2Full, ckpt_path: str, device: torch.device) -> None:
    try:
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(ckpt_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_args" in checkpoint:
        for key, value in checkpoint["model_args"].items():
            setattr(model.args, key, value)
    if isinstance(checkpoint, dict) and "ema" in checkpoint:
        state = checkpoint["ema"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model" in checkpoint:
        state = checkpoint["model"]
    else:
        state = checkpoint
    model.load_any2full_state_dict(state)


def make_model_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        stage=1,
        init_scailing=args.init_scailing,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        current_step=args.current_step,
        use_dma=args.use_dma,
        dma_eps=args.dma_eps,
        dma_min_points=args.dma_min_points,
        use_da_frp=args.use_da_frp,
        frp_iters=args.frp_iters,
        frp_lam=args.frp_lam,
        frp_mu=args.frp_mu,
        frp_tau=args.frp_tau,
        frp_gamma_max=args.frp_gamma_max,
        frp_residual_clip=args.frp_residual_clip,
    )


def image_metrics(pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor) -> dict:
    pred_valid = pred[valid]
    gt_valid = gt[valid]
    diff = pred_valid - gt_valid
    abs_diff = diff.abs()
    sq = diff.square()
    inv_diff = (1.0 / pred_valid.clamp_min(1e-8)) - (1.0 / gt_valid.clamp_min(1e-8))
    ratio = torch.maximum(pred_valid / gt_valid, gt_valid / pred_valid.clamp_min(1e-8))

    return {
        "rmse": torch.sqrt(sq.mean()).item(),
        "mae": abs_diff.mean().item(),
        "irmse": torch.sqrt(inv_diff.square().mean()).item(),
        "imae": inv_diff.abs().mean().item(),
        "rel": (abs_diff / gt_valid).mean().item(),
        "d1": (ratio < 1.25).float().mean().item(),
        "d2": (ratio < 1.25**2).float().mean().item(),
        "d3": (ratio < 1.25**3).float().mean().item(),
        "d102": (ratio < 1.02).float().mean().item(),
        "d105": (ratio < 1.05).float().mean().item(),
        "d110": (ratio < 1.10).float().mean().item(),
        "valid_pixels": int(valid.sum().item()),
        "sq_sum": sq.sum().item(),
        "abs_sum": abs_diff.sum().item(),
        "rel_sum": (abs_diff / gt_valid).sum().item(),
    }


def empty_totals() -> dict:
    keys = ("rmse", "mae", "irmse", "imae", "rel", "d1", "d2", "d3", "d102", "d105", "d110")
    totals = {key: 0.0 for key in keys}
    totals.update({"valid_pixels": 0, "sq_sum": 0.0, "abs_sum": 0.0, "rel_sum": 0.0, "num_images": 0})
    return totals


def update_totals(totals: dict, metrics: dict) -> None:
    for key in ("rmse", "mae", "irmse", "imae", "rel", "d1", "d2", "d3", "d102", "d105", "d110"):
        totals[key] += metrics[key]
    for key in ("valid_pixels", "sq_sum", "abs_sum", "rel_sum"):
        totals[key] += metrics[key]
    totals["num_images"] += 1


def averaged_metrics(totals: dict) -> dict:
    count = max(totals["num_images"], 1)
    return {
        key: totals[key] / count
        for key in ("rmse", "mae", "irmse", "imae", "rel", "d1", "d2", "d3", "d102", "d105", "d110")
    }


def global_metrics(totals: dict) -> dict:
    pixels = max(totals["valid_pixels"], 1)
    return {
        "rmse": math.sqrt(totals["sq_sum"] / pixels),
        "mae": totals["abs_sum"] / pixels,
        "rel": totals["rel_sum"] / pixels,
    }


def format_metrics(metrics: dict) -> str:
    return (
        f"RMSE {metrics['rmse']:.4f} | MAE {metrics['mae']:.4f} | "
        f"iRMSE {metrics['irmse']:.4f} | iMAE {metrics['imae']:.4f} | "
        f"REL {metrics['rel']:.4f} | D^1 {metrics['d1']:.4f}"
    )


def write_outputs(args: argparse.Namespace, dataset: KittiDCValDataset, totals: dict, per_image_rows: list) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    avg = averaged_metrics(totals)
    glob = global_metrics(totals)

    lines = [
        "Dataset        : KITTI DC val_selection_cropped",
        f"Data directory : {args.data_root}",
        "Protocol       : standard validation images; sparse=velodyne_raw; gt=groundtruth_depth",
        f"Metric         : per-image mean; mask gt > {args.eval_min_depth} and gt < {args.eval_max_depth}",
        f"Samples loaded : {len(dataset)}",
        f"Samples evaled : {totals['num_images']}",
        f"Valid pixels   : {totals['valid_pixels']}",
        f"Checkpoint     : {args.checkpoint}",
        f"Encoder        : {args.encoder}",
        f"Depth scale    : {args.depth_scale}",
        f"Denoise        : {args.denoise}",
        f"Model min depth: {args.min_depth}",
        f"Model max depth: {args.max_depth}",
        f"Clip pred      : {args.clip_pred}",
        f"Use DMA        : {args.use_dma}",
        f"DMA eps/points : {args.dma_eps}/{args.dma_min_points}",
        f"Use DA-FRP     : {args.use_da_frp}",
        f"FRP iters      : {args.frp_iters}",
        f"FRP lam/mu/tau : {args.frp_lam}/{args.frp_mu}/{args.frp_tau}",
        f"FRP gamma max  : {args.frp_gamma_max}",
        f"FRP residual clip: {args.frp_residual_clip}",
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
        f"D102           {avg['d102']:.4f}",
        f"D105           {avg['d105']:.4f}",
        f"D110           {avg['d110']:.4f}",
        "[global pixel]",
        f"RMSE={glob['rmse']:.4f}, MAE={glob['mae']:.4f}, REL={glob['rel']:.4f}",
    ]
    (out_dir / "eval_kitti_dc.txt").write_text("\n".join(lines) + "\n")

    if args.save_per_image:
        with (out_dir / "per_image_metrics.csv").open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=per_image_rows[0].keys())
            writer.writeheader()
            writer.writerows(per_image_rows)


def _run_shard(args, gpu: int, shard_start: int, shard_end: int) -> None:
    """Run eval on a dataset shard on one GPU, write partial JSON result."""
    import json
    device = torch.device(f"cuda:{gpu}")
    dataset = KittiDCValDataset(args.data_root, depth_scale=args.depth_scale)
    dataset.samples = dataset.samples[shard_start:shard_end]
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2, pin_memory=False)
    model = Any2Full(encoder=args.encoder, da_ckpt_path=args.da_ckpt_path, args=make_model_args(args))
    load_checkpoint(model, args.checkpoint, torch.device("cpu"))
    model = model.to(device).eval()
    totals = empty_totals()
    t0 = time.time()
    with torch.no_grad():
        for i, batch in enumerate(loader, 1):
            rgb = batch["rgb"].to(device, non_blocking=True)
            dep = batch["dep"].to(device, non_blocking=True)
            gt  = batch["gt"].to(device, non_blocking=True)
            pred = model({"rgb": rgb, "dep": dep})["pred"]
            if args.clip_pred:
                pred = pred.clamp(args.eval_min_depth, args.eval_max_depth)
            valid = (gt[0] > args.eval_min_depth) & (gt[0] < args.eval_max_depth)
            if not torch.any(valid):
                continue
            update_totals(totals, image_metrics(pred[0], gt[0], valid))
            global_i = shard_start + i
            if i == 1 or i % 50 == 0 or i == len(loader):
                avg = averaged_metrics(totals)
                print(f"[GPU{gpu}][{global_i}/{shard_end}] {time.time()-t0:.1f}s | {format_metrics(avg)}", flush=True)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.out_dir) / f"partial_{gpu}.json").write_text(json.dumps(totals))


def main() -> None:
    import json, multiprocessing as mp
    args = parse_args()

    # Multi-GPU sharding (Any2Full cannot use DataParallel)
    if args.gpus:
        gpu_ids = [int(g) for g in args.gpus.split(",")]
        dataset = KittiDCValDataset(args.data_root, depth_scale=args.depth_scale)
        if args.limit is not None:
            dataset.samples = dataset.samples[:args.limit]
        n = len(dataset.samples)
        sz = (n + len(gpu_ids) - 1) // len(gpu_ids)
        ctx = mp.get_context("spawn")
        procs = []
        for i, gpu in enumerate(gpu_ids):
            s, e = i * sz, min((i + 1) * sz, n)
            p = ctx.Process(target=_run_shard, args=(args, gpu, s, e))
            p.start(); procs.append(p)
        for p in procs: p.join()
        totals = empty_totals()
        for gpu in gpu_ids:
            part = json.loads((Path(args.out_dir) / f"partial_{gpu}.json").read_text())
            for k in totals: totals[k] += part[k]
            (Path(args.out_dir) / f"partial_{gpu}.json").unlink()
        write_outputs(args, dataset, totals, [])
        print(f"Saved results to {Path(args.out_dir) / 'eval_kitti_dc.txt'}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = KittiDCValDataset(args.data_root, depth_scale=args.depth_scale)
    if args.limit is not None:
        dataset.samples = dataset.samples[: args.limit]
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = Any2Full(encoder=args.encoder, da_ckpt_path=args.da_ckpt_path, args=make_model_args(args))
    load_checkpoint(model, args.checkpoint, device)
    model = model.to(device).eval()
    num_gpus = torch.cuda.device_count()
    if num_gpus > 1:
        model = torch.nn.DataParallel(model)
        args.batch_size = args.batch_size * num_gpus
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )

    totals = empty_totals()
    per_image_rows = []
    start_time = time.time()

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, 1):
            rgb = batch["rgb"].to(device, non_blocking=True)
            dep = batch["dep"].to(device, non_blocking=True)
            gt = batch["gt"].to(device, non_blocking=True)

            if args.denoise:
                dep = remove_outliers(
                    dep,
                    min_valid=args.denoise_min_valid,
                    threshold=args.denoise_threshold,
                    kernel_size=args.denoise_kernel_size,
                )

            pred = model({"rgb": rgb, "dep": dep})["pred"]
            if args.clip_pred:
                pred = pred.clamp(args.eval_min_depth, args.eval_max_depth)

            for i, name in enumerate(batch["name"]):
                valid = (gt[i] > args.eval_min_depth) & (gt[i] < args.eval_max_depth)
                if not torch.any(valid):
                    continue
                metrics = image_metrics(pred[i], gt[i], valid)
                update_totals(totals, metrics)
                if args.save_per_image:
                    row = {"name": name}
                    row.update({key: metrics[key] for key in ("rmse", "mae", "irmse", "imae", "rel", "d1", "d2", "d3", "d102", "d105", "d110", "valid_pixels")})
                    per_image_rows.append(row)

            if batch_idx == 1 or batch_idx % 50 == 0 or batch_idx == len(loader):
                elapsed = time.time() - start_time
                avg = averaged_metrics(totals)
                print(
                    f"[{batch_idx}/{len(loader)}] images={totals['num_images']} "
                    f"pixels={totals['valid_pixels']} elapsed={elapsed:.1f}s | {format_metrics(avg)}",
                    flush=True,
                )

    write_outputs(args, dataset, totals, per_image_rows)
    print(f"Saved results to {Path(args.out_dir) / 'eval_kitti_dc.txt'}")


if __name__ == "__main__":
    main()
