"""Evaluate OMNI-DC (v1.0) on KITTI DC val_selection_cropped."""
import math
import sys
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
OMNIDC_SRC = REPO_ROOT / "thirdparty/OMNI-DC/src"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(OMNIDC_SRC))

# Parse OMNI-DC's full config first (before other imports that use it at module level)
import importlib.util, os
_spec = importlib.util.spec_from_file_location("omnidc_config", OMNIDC_SRC / "config.py")
_cfg_mod = importlib.util.module_from_spec(_spec)
# Patch sys.argv so argparse doesn't pick up our args
_orig_argv = sys.argv
sys.argv = ["config.py"]
_spec.loader.exec_module(_cfg_mod)
sys.argv = _orig_argv
OMNIDC_ARGS = _cfg_mod.args

from model.ognidc import OGNIDC  # noqa: E402
from dataload.kitti_dc_val_loader import KittiDCValDataset  # noqa: E402

# ── config ────────────────────────────────────────────────────────────────────
CHECKPOINT   = "pretrained/model_best_72epochs.pt"
DATA_ROOT    = "datasets"          # dir_data for OMNI-DC
SPLIT_JSON   = "thirdparty/OMNI-DC/data_json/kitti_dc_val_selection.json"
OUT_DIR      = "eval_results/kitti_dc_1000_omnidc"
BATCH_SIZE   = 4
NUM_WORKERS  = 4
EVAL_MIN     = 1e-4
EVAL_MAX     = 80.0

def make_args():
    args = OMNIDC_ARGS
    args.dir_data = DATA_ROOT
    args.split_json = SPLIT_JSON
    args.augment = False
    args.top_crop = 0
    args.test_crop = False
    args.lidar_lines = 64
    return args

METRIC_KEYS = ("rmse", "mae", "irmse", "imae", "rel", "d1", "d2", "d3", "d102", "d105", "d110")

def image_metrics(pred, gt, valid):
    p, g = pred[valid], gt[valid]
    diff = p - g
    sq = diff.square()
    inv_diff = 1.0 / p.clamp_min(1e-8) - 1.0 / g.clamp_min(1e-8)
    ratio = torch.maximum(p / g, g / p.clamp_min(1e-8))
    return {
        "rmse":  torch.sqrt(sq.mean()).item(),
        "mae":   diff.abs().mean().item(),
        "irmse": torch.sqrt(inv_diff.square().mean()).item(),
        "imae":  inv_diff.abs().mean().item(),
        "rel":   (diff.abs() / g).mean().item(),
        "d1":    (ratio < 1.25).float().mean().item(),
        "d2":    (ratio < 1.25**2).float().mean().item(),
        "d3":    (ratio < 1.25**3).float().mean().item(),
        "d102":  (ratio < 1.02).float().mean().item(),
        "d105":  (ratio < 1.05).float().mean().item(),
        "d110":  (ratio < 1.10).float().mean().item(),
        "sq_sum":  sq.sum().item(),
        "abs_sum": diff.abs().sum().item(),
        "rel_sum": (diff.abs() / g).sum().item(),
        "valid_pixels": int(valid.sum().item()),
    }

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    args = make_args()

    ckpt  = torch.load(CHECKPOINT, map_location=device)
    state = ckpt.get("net", ckpt.get("state_dict", ckpt))
    saved_args = ckpt.get("args", None)
    if saved_args is not None:
        for k, v in vars(saved_args).items():
            setattr(args, k, v)
    # restore eval-time data paths (saved_args has training paths)
    args.dir_data = DATA_ROOT
    args.split_json = SPLIT_JSON
    args.augment = False
    args.top_crop = 0
    args.test_crop = False
    args.lidar_lines = 64

    dataset = KittiDCValDataset(DATA_ROOT + "/kitti_dc/depth_selection/val_selection_cropped")
    dataset.samples = dataset.samples[:1000]  # test split
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                         num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"))

    model = OGNIDC(args).to(device).eval()
    model.load_state_dict(OrderedDict((k.replace("module.", ""), v) for k, v in state.items()), strict=True)

    num_gpus = torch.cuda.device_count()
    if num_gpus > 1:
        model = torch.nn.DataParallel(model)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE * num_gpus, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)

    totals = {k: 0.0 for k in METRIC_KEYS}
    totals.update({"sq_sum": 0.0, "abs_sum": 0.0, "rel_sum": 0.0, "valid_pixels": 0, "num_images": 0})
    t0 = time.time()

    with torch.no_grad():
        for i, batch in enumerate(loader, 1):
            sample = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                      for k, v in batch.items()}
            B = sample["rgb"].shape[0]
            sample["pattern"] = torch.ones(B, dtype=torch.long, device=device)
            sample["K"] = torch.zeros(B, 4, device=device)
            gt   = sample["gt"]
            pred = model(sample)["pred"].clamp(EVAL_MIN, EVAL_MAX)

            for b in range(gt.shape[0]):
                valid = (gt[b] > EVAL_MIN) & (gt[b] < EVAL_MAX)
                if not valid.any():
                    continue
                m = image_metrics(pred[b], gt[b], valid)
                for k in METRIC_KEYS:
                    totals[k] += m[k]
                for k in ("sq_sum", "abs_sum", "rel_sum", "valid_pixels"):
                    totals[k] += m[k]
                totals["num_images"] += 1

            if i == 1 or i % 50 == 0 or i == len(loader):
                n = max(totals["num_images"], 1)
                print(f"[{i}/{len(loader)}] elapsed={time.time()-t0:.1f}s "
                      f"RMSE={totals['rmse']/n:.4f} MAE={totals['mae']/n:.4f} "
                      f"REL={totals['rel']/n:.4f} D^1={totals['d1']/n:.4f}", flush=True)

    n  = max(totals["num_images"], 1)
    px = max(totals["valid_pixels"], 1)
    avg = {k: totals[k] / n for k in METRIC_KEYS}

    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "Dataset        : KITTI DC val_selection_cropped",
        f"Checkpoint     : {CHECKPOINT}",
        f"Samples evaled : {totals['num_images']}",
        "",
        "[per-image mean]",
        *[f"{k:<15}{avg[k]:.4f}" for k in METRIC_KEYS],
        "[global pixel]",
        f"RMSE={math.sqrt(totals['sq_sum']/px):.4f}, "
        f"MAE={totals['abs_sum']/px:.4f}, REL={totals['rel_sum']/px:.4f}",
    ]
    (out_dir / "eval_kitti_dc.txt").write_text("\n".join(lines) + "\n")
    print(f"Saved to {out_dir / 'eval_kitti_dc.txt'}")

if __name__ == "__main__":
    main()
