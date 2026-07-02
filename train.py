#!/usr/bin/env python3
import csv
import os, math, argparse
from contextlib import nullcontext
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from copy import deepcopy
from tqdm import tqdm

from model.ours.any2full import Any2Full
from train_datasets import HypersimDataset, VKITTI2Dataset, TartanAirDataset, TrainDataset, build_balanced_distributed_sampler
from train_losses import DepthCompletionLoss, RampMetricLoss
from evalScripts.eval_kitti_dc import image_metrics, empty_totals, update_totals, averaged_metrics, global_metrics
from evalScripts.eval_nyu import NYUValDataset
from evalScripts.eval_void import VoidDataset
from evalScripts.eval_ibims import IBimsDataset
from evalScripts.eval_diode import DIODEDataset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root',     default=os.environ.get('ANY2FULL_DATA_ROOT', '/data1/wzy/datasets'))
    p.add_argument('--da_ckpt_path',  default=os.environ.get('ANY2FULL_DA_CKPT', '/data1/wzy/ws/pretrained/pretraind2/depth_anything_v2_vitb.pth'))
    p.add_argument('--encoder',       default='vitb', choices=['vits','vitb','vitl','vitg'])
    p.add_argument('--out_dir',       default='experiments/any2full_vitb')
    p.add_argument('--batch_size',    type=int,   default=4)   # per GPU micro-batch
    p.add_argument('--accum_steps',   type=int,   default=1)   # gradient accumulation
    p.add_argument('--num_workers',   type=int,   default=4)
    p.add_argument('--prefetch_factor', type=int, default=2)
    p.add_argument('--total_steps',   type=int,   default=224000)
    p.add_argument('--scheduler_total_steps', type=int, default=None,
                   help='cosine scheduler horizon; defaults to total_steps')
    p.add_argument('--start_step',    type=int,   default=0,
                   help='starting optimizer step for warm-start continuation')
    p.add_argument('--resume_model',  default='',
                   help='raw model state_dict to load before training')
    p.add_argument('--resume_any2full', default='',
                   help='Any2Full checkpoint to load before training; prefers ema, then state_dict, then model')
    p.add_argument('--resume_ema',    default='',
                   help='EMA model state_dict to load before training')
    p.add_argument('--restore_checkpoint_model_args', action='store_true',
                   help='restore model_args saved in checkpoint; default keeps current CLI training args')
    p.add_argument('--best_rmse',     type=float, default=float('inf'),
                   help='initial best validation RMSE for continued runs')
    p.add_argument('--warmup_steps',  type=int,   default=10000)
    p.add_argument('--lr',            type=float, default=5e-5)
    p.add_argument('--max_depth',     type=float, default=80.0)
    p.add_argument('--min_depth',     type=float, default=0.001)
    p.add_argument('--save_interval', type=int,   default=10000)
    p.add_argument('--eval_interval', type=int,   default=5000)
    p.add_argument('--log_interval',  type=int,   default=50)
    p.add_argument('--use_wandb',     action='store_true')
    p.add_argument('--wandb_project', default='any2full-training')
    p.add_argument('--kitti_val_root',default='datasets/kitti_dc/depth_selection/val_selection_cropped')
    p.add_argument('--nyu_val_root',  default='datasets/nyudepthv2/val/official')
    p.add_argument('--void_val_root', default='datasets/void_release')
    p.add_argument('--ibims_val_root',default='datasets/ibims')
    p.add_argument('--diode_val_root',default='datasets/diode')
    p.add_argument('--val_ibims_sparse_points', type=int, default=1000)
    p.add_argument('--val_diode_sparse_ratio', type=float, default=0.001)
    p.add_argument('--val_samples',   type=int,   default=200,  help='# val images per dataset per eval')
    p.add_argument('--val_seed',      type=int,   default=2026, help='fixed seed for validation subset')
    p.add_argument('--val_num_workers', type=int, default=2)
    p.add_argument('--val_vis_samples', type=int, default=4,
                   help='# validation samples to upload to W&B per eval')
    p.add_argument('--val_vis_tile_width', type=int, default=320,
                   help='tile width for W&B validation visualizations')
    p.add_argument('--no_pre_val_checkpoint', action='store_true',
                   help='(legacy, unused)')
    p.add_argument('--n_hypersim',    type=int,   default=60000)
    p.add_argument('--n_vkitti2',     type=int,   default=10000)
    p.add_argument('--n_tartanair',   type=int,   default=15000)
    p.add_argument('--weight_decay',  type=float, default=0.0)
    p.add_argument('--use_adamw',     action='store_true',
                   help='use AdamW instead of Adam (default: Adam)')
    # Any2Full internal flags
    p.add_argument('--stage',         type=int,   default=0)
    p.add_argument('--init_scailing', type=bool,  default=True)
    p.add_argument('--debug_one_batch', action='store_true')
    p.add_argument('--grad_clip',     type=float, default=1.0)
    p.add_argument('--disable_rssim', action='store_true',
                   help='disable relative-structure SSIM loss for ablation/debug')
    p.add_argument('--loss_w_ssi', type=float, default=0.5)
    p.add_argument('--loss_w_gm', type=float, default=0.5)
    p.add_argument('--loss_w_anchor', type=float, default=0.5)
    p.add_argument('--loss_w_rssim', type=float, default=0.5)
    p.add_argument('--norm_std_floor', type=float, default=1e-3,
                   help='minimum per-image std for normalized-disparity training targets')
    p.add_argument('--disp_reg_weight', type=float, default=0.0,
                   help='optional hinge guard on raw disparity_pre magnitude')
    p.add_argument('--disp_reg_max', type=float, default=10.0,
                   help='raw disparity_pre absolute-value threshold for disp_reg')
    p.add_argument('--train_inner_prompt_depth', type=int, default=1,
                   help='0: auto mode trains decoder FiLM only; 1: auto mode trains full SAPE prompt_depth branches')
    p.add_argument('--prompt_train_mode', default='auto',
                   choices=['auto', 'film', 'sape_le', 'sape_full'],
                   help='film: train decoder FiLM only; sape_le: train local enrichment + FiLM; sape_full: train local enrichment + global propagation + FiLM; auto follows train_inner_prompt_depth')
    p.add_argument('--prompt_residual_mode', default='raw', choices=['bounded', 'raw'],
                   help='raw: paper-style unconstrained FiLM residual; bounded: optional tanh-limited debug guard')
    p.add_argument('--prompt_scale_limit', type=float, default=1.0,
                   help='bounded-mode max multiplicative prompt scale residual')
    p.add_argument('--prompt_fusion_scale', type=float, default=1.0,
                   help='bounded-mode max additive prompt fusion residual')
    p.add_argument('--prompt_scale_final_limit', type=float, default=None,
                   help='optional post-warmup final multiplicative prompt limit')
    p.add_argument('--prompt_fusion_final_scale', type=float, default=None,
                   help='optional post-warmup final additive prompt fusion scale')
    p.add_argument('--prompt_capacity_ramp_start', type=int, default=-1,
                   help='step to start ramping prompt limits to final values; <0 uses prompt_warmup_steps')
    p.add_argument('--prompt_capacity_ramp_steps', type=int, default=0,
                   help='steps used to ramp prompt limits from base to final; 0 jumps at ramp_start')
    p.add_argument('--prompt_warmup_steps', type=int, default=10000,
                   help='linearly warm prompt residual limits from zero to target')
    p.add_argument('--prompt_delta_reg_weight', type=float, default=0.0,
                   help='optional debug regularizer for prompt perturbation energy')
    p.add_argument('--fusion_delta_reg_weight', type=float, default=0.0,
                   help='optional debug regularizer for additive fusion perturbation energy')
    # RAMP-DC Phase 1: Differentiable Metric Alignment only
    p.add_argument('--use_dma', type=int, default=0,
                   help='enable forward-internal differentiable metric alignment')
    p.add_argument('--dma_eps', type=float, default=1e-6,
                   help='numeric epsilon for DMA affine solve')
    p.add_argument('--dma_min_points', type=int, default=2,
                   help='minimum sparse anchors required for DMA affine solve')
    p.add_argument('--loss_w_metric_disp', type=float, default=0.0,
                   help='weight for dense metric-disparity L1 on p_final')
    p.add_argument('--loss_w_metric_anchor', type=float, default=0.0,
                   help='weight for sparse-anchor metric-disparity L1 on p_final')
    p.add_argument('--loss_w_align_anchor', type=float, default=0.0,
                   help='weight for sparse-anchor metric-disparity L1 on p_align')
    p.add_argument('--loss_spike_threshold', type=float, default=-1.0,
                   help='optional finite-loss microbatch skip threshold; <=0 disables')
    p.add_argument('--prompt_identity_init', action=argparse.BooleanOptionalAction, default=True,
                   help='initialize new prompt fusion heads as identity residuals')
    # ── sanity check ─────────────────────────────────────────────────────────
    p.add_argument('--enable_data_sanity_check', action='store_true')
    p.add_argument('--sanity_check_only', action='store_true')
    p.add_argument('--num_sanity_samples', type=int, default=20)
    p.add_argument('--sanity_sample_mode', default='sequential', choices=['sequential', 'stratified'],
                   help='sequential: first N samples; stratified: evenly spread across dataset')
    p.add_argument('--train_depth_protocol', default='omnidc_like', choices=['any2full_safe', 'omnidc_like'],
                   help='any2full_safe: vkitti max=80; omnidc_like: vkitti max=250, tartanair max=100')
    p.add_argument('--print_depth_stats', action='store_true')
    # ── bad batch dump ────────────────────────────────────────────────────────
    p.add_argument('--debug_bad_batch', action='store_true')
    p.add_argument('--bad_loss_threshold', type=float, default=5.0)
    p.add_argument('--bad_batch_dir', default='')
    p.add_argument('--max_bad_batches', type=int, default=50)
    return p.parse_args()


def select_checkpoint_state(checkpoint, keys=('ema', 'state_dict', 'model')):
    if isinstance(checkpoint, dict):
        for key in keys:
            if key in checkpoint:
                return checkpoint[key], key
    return checkpoint, '<root>'


def normalize_state_dict_keys(state):
    if isinstance(state, dict):
        keys = list(state.keys())
        if keys and all(isinstance(k, str) and k.startswith('module.') for k in keys):
            return {k[len('module.'):]: v for k, v in state.items()}, 'strip_module'
    return state, 'as_is'


def append_csv(path, row, fieldnames):
    exists = os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def as_float(value):
    if torch.is_tensor(value):
        return float(value.detach().cpu().item())
    return float(value)


def model_runtime_config(args):
    return {
        'loss_w_ssi': args.loss_w_ssi,
        'loss_w_gm': args.loss_w_gm,
        'loss_w_anchor': args.loss_w_anchor,
        'loss_w_rssim': args.loss_w_rssim,
        'norm_std_floor': args.norm_std_floor,
        'disp_reg_weight': args.disp_reg_weight,
        'disp_reg_max': args.disp_reg_max,
        'train_inner_prompt_depth': args.train_inner_prompt_depth,
        'prompt_train_mode': args.prompt_train_mode,
        'prompt_residual_mode': args.prompt_residual_mode,
        'prompt_scale_limit': args.prompt_scale_limit,
        'prompt_fusion_scale': args.prompt_fusion_scale,
        'prompt_scale_final_limit': args.prompt_scale_final_limit,
        'prompt_fusion_final_scale': args.prompt_fusion_final_scale,
        'prompt_capacity_ramp_start': args.prompt_capacity_ramp_start,
        'prompt_capacity_ramp_steps': args.prompt_capacity_ramp_steps,
        'prompt_warmup_steps': args.prompt_warmup_steps,
        'prompt_delta_reg_weight': args.prompt_delta_reg_weight,
        'fusion_delta_reg_weight': args.fusion_delta_reg_weight,
        'use_dma': args.use_dma,
        'dma_eps': args.dma_eps,
        'dma_min_points': args.dma_min_points,
        'loss_w_metric_disp': args.loss_w_metric_disp,
        'loss_w_metric_anchor': args.loss_w_metric_anchor,
        'loss_w_align_anchor': args.loss_w_align_anchor,
        'loss_spike_threshold': args.loss_spike_threshold,
        'prompt_identity_init': args.prompt_identity_init,
    }


def _safe_quantile(x, qs):
    x = x.detach()
    x = x[torch.isfinite(x)]
    if x.numel() == 0:
        return [float("nan")] * len(qs)
    return [float(torch.quantile(x.float(), q).cpu()) for q in qs]


def _safe_min_med_max(x):
    x = x.detach()
    x = x[torch.isfinite(x)]
    if x.numel() == 0:
        return (float("nan"), float("nan"), float("nan"))
    return (float(x.min().cpu()), float(x.median().cpu()), float(x.max().cpu()))


def _masked_mean_std(x, mask, std_floor, detach=True):
    vals = x[mask.bool() & torch.isfinite(x)]
    if vals.numel() < 2:
        return x.new_tensor(0.0), x.new_tensor(1.0)
    mean = vals.mean()
    std = vals.std(unbiased=False).clamp(min=std_floor)
    if detach:
        mean = mean.detach()
        std = std.detach()
    return mean, std


def _rgb_to_uint8(rgb_t):
    rgb = rgb_t.detach().float().cpu()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    rgb = (rgb * std + mean).clamp(0, 1)
    return (rgb.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def _depth_to_color(depth_t, valid_mask_t, vmin, vmax):
    import cv2

    depth = depth_t.detach().float().cpu().squeeze().numpy()
    valid = valid_mask_t.detach().cpu().squeeze().numpy().astype(bool)
    norm = (depth - vmin) / max(vmax - vmin, 1e-6)
    gray = (np.clip(norm, 0, 1) * 255).astype(np.uint8)
    cmap = getattr(cv2, 'COLORMAP_TURBO', cv2.COLORMAP_JET)
    color = cv2.applyColorMap(gray, cmap)[:, :, ::-1]
    color[~valid] = 0
    return color


def _resize_tile(tile, width):
    import cv2

    h, w = tile.shape[:2]
    if w == width:
        return tile
    height = max(1, int(round(h * width / max(1, w))))
    return cv2.resize(tile, (width, height), interpolation=cv2.INTER_AREA)


def make_val_vis_images(rgb_t, sparse_t, pred_t, gt_t, args):
    gt_valid = (gt_t > args.min_depth) & (gt_t < args.max_depth)
    sparse_valid = sparse_t > args.min_depth
    gt_vals = gt_t[gt_valid].detach().float().cpu().numpy()
    if gt_vals.size:
        vmin, vmax = np.percentile(gt_vals, [1, 99])
    else:
        vmin, vmax = args.min_depth, args.max_depth
    vmax = max(float(vmax), float(vmin) + 1e-3)
    vmin = max(float(vmin), args.min_depth)

    pred_valid = (pred_t > args.min_depth) & (pred_t < args.max_depth)
    err = (pred_t - gt_t).abs()
    err_valid = gt_valid & pred_valid
    err_vals = err[err_valid].detach().float().cpu().numpy()
    err_vmax = float(np.percentile(err_vals, 95)) if err_vals.size else 1.0
    err_vmax = max(err_vmax, 1e-3)

    return {
        'rgb': _resize_tile(_rgb_to_uint8(rgb_t), args.val_vis_tile_width),
        'sparse': _resize_tile(_depth_to_color(sparse_t, sparse_valid, vmin, vmax), args.val_vis_tile_width),
        'pred': _resize_tile(_depth_to_color(pred_t, pred_valid, vmin, vmax), args.val_vis_tile_width),
        'gt': _resize_tile(_depth_to_color(gt_t, gt_valid, vmin, vmax), args.val_vis_tile_width),
        'error_map': _resize_tile(_depth_to_color(err, err_valid, 0.0, err_vmax), args.val_vis_tile_width),
    }


# ── Data sanity check ─────────────────────────────────────────────────────────
def run_data_sanity_check(args):
    from train_datasets import HypersimDataset, VKITTI2Dataset, TartanAirDataset

    protocol = getattr(args, 'train_depth_protocol', 'omnidc_like')
    vkitti_max  = 250.0 if protocol == 'omnidc_like' else 80.0
    tartan_max  = 100.0 if protocol == 'omnidc_like' else 80.0
    hyper_max   = 50.0

    print(f'[sanity] protocol={protocol}  hypersim<={hyper_max}  vkitti<={vkitti_max}  tartanair<={tartan_max}')
    ds_configs = [
        ('hypersim',  HypersimDataset,  os.path.join(args.data_root, 'hypersim'),  hyper_max),
        ('vkitti2',   VKITTI2Dataset,   os.path.join(args.data_root, 'vkitti2'),   vkitti_max),
        ('tartanair', TartanAirDataset, os.path.join(args.data_root, 'tartanair'), tartan_max),
    ]

    sample_mode = getattr(args, 'sanity_sample_mode', 'sequential')

    for name, cls, root, max_d in ds_configs:
        try:
            ds = cls(root, augment=False)
        except Exception as e:
            print(f'[sanity] {name}: failed to load: {e}')
            continue
        total = len(ds)
        n = min(args.num_sanity_samples, total)
        if sample_mode == 'stratified':
            indices = [int(i * total / n) for i in range(n)]
        else:
            indices = list(range(n))
        print(f'\n[sanity] === {name.upper()} ({sample_mode}, {n}/{total} samples) ===')

        for i in indices:
            try:
                s = ds[i]
            except Exception as e:
                print(f'[sanity] {name}[{i}] ERROR: {e}')
                continue
            dep_np   = s["depth"].squeeze().numpy()
            valid_np = s["valid_mask"].squeeze().numpy()
            valid_depths = dep_np[valid_np]

            num_valid   = int(valid_np.sum())
            num_total   = int(valid_np.size)
            num_zero    = int((dep_np == 0).sum())
            num_nan_inf = int((~np.isfinite(dep_np)).sum())
            valid_ratio = float(valid_np.mean())
            loaded_min  = float(valid_depths.min())  if valid_depths.size else float('nan')
            loaded_max  = float(valid_depths.max())  if valid_depths.size else float('nan')
            loaded_mean = float(valid_depths.mean()) if valid_depths.size else float('nan')
            loaded_p95  = float(np.percentile(valid_depths, 95)) if valid_depths.size else float('nan')
            loaded_p99  = float(np.percentile(valid_depths, 99)) if valid_depths.size else float('nan')
            raw_max     = s.get("raw_depth_max", float('nan'))

            print(f'  [{i:05d}] {s["depth_path"]}')
            print(f'    raw=[{s.get("raw_depth_min",float("nan")):.2f},{raw_max:.2f}]'
                  f'  loaded=[{loaded_min:.3f},{loaded_max:.3f}]'
                  f'  mean={loaded_mean:.3f}  p95={loaded_p95:.3f}  p99={loaded_p99:.3f}')
            print(f'    valid_ratio={valid_ratio:.3f}  valid={num_valid}/{num_total}'
                  f'  zero={num_zero}  nan/inf={num_nan_inf}')

            # ── protocol-aware warnings ──────────────────────────────────
            if loaded_max < 2.0 and loaded_max > 0:
                print(f'  [WARN] loaded_max={loaded_max:.4f}<2.0 — depth may be normalized to [0,1]!')
            if valid_ratio < 0.05:
                print(f'  [WARN] valid_ratio={valid_ratio:.3f}<5% — very sparse or bug!')
            if num_nan_inf > 0:
                print(f'  [WARN] {num_nan_inf} NaN/Inf pixels after cleaning — bug!')
            if name == 'hypersim' and loaded_max > hyper_max + 0.1:
                print(f'  [WARN] Hypersim loaded_max={loaded_max:.3f}>{hyper_max} — clean_depth bug!')
            if name == 'vkitti2' and loaded_max > vkitti_max + 0.1:
                print(f'  [WARN] VKITTI2 loaded_max={loaded_max:.3f}>{vkitti_max} — invalid pixels leaking!')
            if name == 'tartanair':
                if loaded_max > tartan_max + 0.1:
                    print(f'  [WARN] TartanAir loaded_max={loaded_max:.3f}>{tartan_max} — sky not masked!')
                elif raw_max > tartan_max and loaded_max > tartan_max + 0.1:
                    print(f'  [WARN] TartanAir has raw_max={raw_max:.1f} but loaded_max={loaded_max:.3f} — sky leak!')

    print('\n[sanity] Done.')


# ── Bad batch dump ─────────────────────────────────────────────────────────────
def dump_bad_batch(batch, step, loss_val, loss_dict, lr, pred_nd, gt_nd, gt_valid, sparse_valid, args):
    import json
    bad_dir = args.bad_batch_dir or os.path.join(args.out_dir, 'bad_batches')
    os.makedirs(bad_dir, exist_ok=True)
    fname = os.path.join(bad_dir, f'step{step:07d}')

    B = batch['depth'].shape[0]
    dep_t = batch['depth']
    dep_valid = batch.get('valid_mask', dep_t > 0)

    info = {
        'step': step, 'loss': float(loss_val), 'lr': float(lr),
        'loss_breakdown': {k: float(v.item() if torch.is_tensor(v) else v) for k, v in loss_dict.items()},
        'dataset_id':   batch.get('dataset_id', [-1] * B),
        'dataset_name': batch.get('dataset_name', ['?'] * B),
        'sparse_pattern': batch.get('sparse_pattern', [-1] * B),
        'rgb_path':     batch.get('rgb_path', ['?'] * B),
        'depth_path':   batch.get('depth_path', ['?'] * B),
        'valid_ratio':  batch.get('valid_ratio', [float('nan')] * B),
        'sparse_valid_count': batch.get('sparse_valid_count', [-1] * B),
    }
    for bi in range(B):
        dep_bi = dep_t[bi][dep_valid[bi].bool()].detach().cpu().numpy() if dep_valid[bi].any() else np.array([])
        info[f'depth_stats_{bi}'] = {
            'min': float(dep_bi.min()) if dep_bi.size else float('nan'),
            'max': float(dep_bi.max()) if dep_bi.size else float('nan'),
            'mean': float(dep_bi.mean()) if dep_bi.size else float('nan'),
            'num_eq_80': int((np.abs(dep_bi - 80.0) < 1e-3).sum()),
            'num_eq_20': int((np.abs(dep_bi - 20.0) < 1e-3).sum()),
            'num_gt_80': int((dep_bi > 80.0).sum()),
        }
        if gt_nd is not None:
            gn_vals = gt_nd[bi][gt_valid[bi]].detach().cpu().numpy() if gt_valid[bi].any() else np.array([])
            pn_vals = pred_nd[bi].detach().cpu().numpy().ravel()
            info[f'gt_nd_stats_{bi}'] = {
                'min': float(gn_vals.min()) if gn_vals.size else float('nan'),
                'max': float(gn_vals.max()) if gn_vals.size else float('nan'),
                'p99': float(np.percentile(gn_vals, 99)) if gn_vals.size else float('nan'),
            }
            info[f'pred_nd_stats_{bi}'] = {
                'min': float(pn_vals.min()), 'max': float(pn_vals.max()),
                'p99': float(np.percentile(pn_vals, 99)),
            }

    # convert tensors in lists to plain Python
    for k, v in info.items():
        if isinstance(v, torch.Tensor):
            info[k] = v.tolist()
        elif isinstance(v, (list, tuple)) and len(v) > 0 and torch.is_tensor(v[0]):
            info[k] = [x.item() for x in v]

    with open(fname + '.json', 'w') as f:
        json.dump(info, f, indent=2, default=str)
    # save tensors for further analysis
    torch.save({'batch_depth': batch['depth'].cpu(),
                'batch_sparse': batch['sparse_depth'].cpu(),
                'pred_nd': pred_nd.detach().cpu() if pred_nd is not None else None,
                'gt_nd': gt_nd.detach().cpu() if gt_nd is not None else None,
                'info': info}, fname + '.pt')
    print(f'[bad_batch] dumped to {fname}.json/.pt')


# ── EMA helper ────────────────────────────────────────────────────────────────
class EMA:
    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = deepcopy(model.module if hasattr(model, 'module') else model)
        self.shadow.eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        src = model.module if hasattr(model, 'module') else model
        for (n, sp), (_, mp) in zip(self.shadow.named_parameters(), src.named_parameters()):
            sp.data.mul_(self.decay).add_(mp.data, alpha=1 - self.decay)


# ── Per-dataset validation ────────────────────────────────────────────────────
@torch.no_grad()
def _eval_dataset(
    eval_model,
    dataset,
    device,
    n_samples,
    seed,
    num_workers,
    eval_min,
    eval_max,
    vis_n=0,
    pred_min=None,
    pred_max=None,
    min_inclusive=False,
    max_inclusive=False,
    model_min_depth=None,
    model_max_depth=None,
):
    """Run evaluation on a subset of dataset. Returns (totals_dict, vis_images_list)."""
    rng = np.random.default_rng(seed)
    n = min(n_samples, len(dataset)) if n_samples > 0 else len(dataset)
    indices = rng.choice(len(dataset), n, replace=False)
    sub = torch.utils.data.Subset(dataset, indices)
    loader = DataLoader(sub, batch_size=1, num_workers=num_workers, pin_memory=(device.type == 'cuda'))
    totals = empty_totals()
    vis_images = []
    clip_min = eval_min if pred_min is None else pred_min
    clip_max = eval_max if pred_max is None else pred_max
    model_args = getattr(eval_model, 'args', None)
    old_model_args = {}
    if model_args is not None:
        for name, value in (('min_depth', model_min_depth), ('max_depth', model_max_depth)):
            if value is not None:
                old_model_args[name] = getattr(model_args, name, None)
                setattr(model_args, name, value)
    try:
        for batch in loader:
            rgb    = batch['rgb'].to(device)
            sparse = batch['dep'].to(device)
            gt     = batch['gt'].to(device)
            pred   = eval_model({'rgb': rgb, 'dep': sparse})['pred'].float().clamp(clip_min, clip_max)
            if 'valid' in batch:
                valid = batch['valid'].to(device).bool()[0]
                if valid.ndim == 2:
                    valid = valid.unsqueeze(0)
            else:
                lower = (gt[0] >= eval_min) if min_inclusive else (gt[0] > eval_min)
                upper = (gt[0] <= eval_max) if max_inclusive else (gt[0] < eval_max)
                valid = lower & upper
            if not valid.any():
                continue
            update_totals(totals, image_metrics(pred[0], gt[0], valid))
            if len(vis_images) < vis_n:
                name = batch.get('name', [''])
                if isinstance(name, (list, tuple)):
                    name = name[0]
                vis_images.append((name, rgb[0], sparse[0], pred[0], gt[0]))
    finally:
        if model_args is not None:
            for name, value in old_model_args.items():
                setattr(model_args, name, value)
    return totals, vis_images


@torch.no_grad()
def run_val(model, args, device, step, wandb_run=None):
    model.eval()
    from dataload.kitti_dc_val_loader import KittiDCValDataset
    all_metrics = {}
    wandb_log = {}
    world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    epoch = step * args.accum_steps * args.batch_size * world_size / (args.n_hypersim + args.n_vkitti2 + args.n_tartanair)

    val_specs = [
        dict(
            tag='kitti', name='KITTI-DC', metric_key='kitti_rmse',
            dataset=lambda: KittiDCValDataset(args.kitti_val_root),
            eval_min=1e-4, eval_max=80.0, pred_min=1e-4, pred_max=80.0,
            min_inclusive=False, max_inclusive=False, model_max_depth=80.0,
        ),
        dict(
            tag='void1500', name='VOID-1500', metric_key='void1500_rmse',
            dataset=lambda: VoidDataset(args.void_val_root, density=1500),
            eval_min=0.2, eval_max=5.0, pred_min=0.1, pred_max=8.0,
            min_inclusive=True, max_inclusive=True, model_max_depth=10.0,
        ),
        dict(
            tag='void500', name='VOID-500', metric_key='void500_rmse',
            dataset=lambda: VoidDataset(args.void_val_root, density=500),
            eval_min=0.2, eval_max=5.0, pred_min=0.1, pred_max=8.0,
            min_inclusive=True, max_inclusive=True, model_max_depth=10.0,
        ),
        dict(
            tag='void150', name='VOID-150', metric_key='void150_rmse',
            dataset=lambda: VoidDataset(args.void_val_root, density=150),
            eval_min=0.2, eval_max=5.0, pred_min=0.1, pred_max=8.0,
            min_inclusive=True, max_inclusive=True, model_max_depth=10.0,
        ),
        dict(
            tag='nyu', name='NYU-D-V2', metric_key='nyu_rmse',
            dataset=lambda: NYUValDataset(args.nyu_val_root, n_sparse=500, seed=args.val_seed),
            eval_min=0.0, eval_max=10.0, pred_min=1e-6, pred_max=10.0,
            min_inclusive=False, max_inclusive=True, model_max_depth=10.0,
        ),
        dict(
            tag='ibims', name='iBims-1', metric_key='ibims_rmse',
            dataset=lambda: IBimsDataset(
                args.ibims_val_root,
                n_sparse=args.val_ibims_sparse_points,
                seed=args.val_seed,
                eval_min_depth=0.1,
                eval_max_depth=50.0,
            ),
            eval_min=0.1, eval_max=50.0, pred_min=0.1, pred_max=50.0,
            min_inclusive=True, max_inclusive=True, model_max_depth=50.0,
        ),
        dict(
            tag='diode_indoor', name='DIODE-indoor', metric_key='diode_indoor_rmse',
            dataset=lambda: DIODEDataset(
                args.diode_val_root,
                split='indoor',
                sparse_ratio=args.val_diode_sparse_ratio,
                seed=args.val_seed,
                eval_min_depth=0.6,
                eval_max_depth=350.0,
            ),
            eval_min=0.6, eval_max=350.0, pred_min=0.6, pred_max=350.0,
            min_inclusive=True, max_inclusive=True, model_max_depth=350.0,
        ),
        dict(
            tag='diode_outdoor', name='DIODE-outdoor', metric_key='diode_outdoor_rmse',
            dataset=lambda: DIODEDataset(
                args.diode_val_root,
                split='outdoor',
                sparse_ratio=args.val_diode_sparse_ratio,
                seed=args.val_seed,
                eval_min_depth=0.6,
                eval_max_depth=350.0,
            ),
            eval_min=0.6, eval_max=350.0, pred_min=0.6, pred_max=350.0,
            min_inclusive=True, max_inclusive=True, model_max_depth=350.0,
        ),
    ]

    for spec in val_specs:
        try:
            dataset = spec['dataset']()
            totals, vis_imgs = _eval_dataset(
                model, dataset, device,
                n_samples=args.val_samples, seed=args.val_seed,
                num_workers=args.val_num_workers,
                eval_min=spec['eval_min'], eval_max=spec['eval_max'],
                pred_min=spec['pred_min'], pred_max=spec['pred_max'],
                min_inclusive=spec['min_inclusive'],
                max_inclusive=spec['max_inclusive'],
                model_min_depth=1e-6,
                model_max_depth=spec['model_max_depth'],
                vis_n=args.val_vis_samples if wandb_run else 0,
            )
            avg = averaged_metrics(totals); glob = global_metrics(totals)
            print(f'[val {step}] {spec["name"]:<13} RMSE={avg["rmse"]:.4f} MAE={avg["mae"]:.4f} '
                  f'REL={avg["rel"]:.4f} D1={avg["d1"]:.4f} D2={avg["d2"]:.4f} D3={avg["d3"]:.4f}')
            all_metrics[spec['metric_key']] = avg['rmse']
            for k, v in avg.items():
                wandb_log[f'val/{spec["tag"]}/{k}'] = v
            wandb_log[f'val/{spec["tag"]}/rmse_global'] = glob['rmse']
            if wandb_run:
                _add_vis_to_wandb(wandb_log, spec['tag'], vis_imgs, step, args)
        except Exception as e:
            print(f'[val] {spec["name"]} skipped: {e}')

    if wandb_run and wandb_log:
        import wandb as wandb_mod
        wandb_log['epoch'] = epoch
        wandb_run.log(wandb_log, step=step)

    model.train()
    return all_metrics


def _add_vis_to_wandb(wandb_log, tag, vis_images, step, args):
    import wandb as wandb_mod
    for sample_idx, (name, rgb_t, sp_t, pr_t, gt_t) in enumerate(vis_images):
        images = make_val_vis_images(rgb_t, sp_t, pr_t, gt_t, args)
        caption = f'step={step} {tag} s={sample_idx:02d} {name}'
        for key, img in images.items():
            wandb_log.setdefault(f'val/vis_{tag}_{key}', []).append(
                wandb_mod.Image(img, caption=caption)
            )


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    if args.scheduler_total_steps is None:
        args.scheduler_total_steps = args.total_steps
    # Clamp warmup so it never exceeds the scheduler horizon
    if args.warmup_steps > args.scheduler_total_steps:
        args.warmup_steps = args.scheduler_total_steps

    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    device  = torch.device('cuda', local_rank)
    
    dist.init_process_group('nccl')
    rank       = dist.get_rank()
    world_size = dist.get_world_size()
    is_main = (rank == 0)

    # deterministic seed per rank for data diversity
    torch.manual_seed(42 + rank)
    np.random.seed(42 + rank)

    if is_main:
        os.makedirs(args.out_dir, exist_ok=True)
        train_csv = os.path.join(args.out_dir, 'train_metrics.csv')
        val_csv = os.path.join(args.out_dir, 'val_metrics.csv')
        wandb_run = None
        if args.use_wandb:
            print("-----------------------------\n\n")
            try:
                import wandb
                # vars(args) may contain non-serializable objects; convert to strings
                safe_config = {k: str(v) if not isinstance(v, (int, float, bool, str)) else v
                               for k, v in vars(args).items()}
                wandb_run = wandb.init(
                    project=args.wandb_project,
                    name=os.path.basename(args.out_dir),
                    config=safe_config,
                    resume='allow',
                )
                print(f'[wandb] Run: {wandb_run.url}')
            except Exception as e:
                print(f'[wandb] init failed: {e}  — continuing without W&B')
                wandb_run = None

    # ── Sanity check (rank-0 only, before model load) ─────────────────────
    if is_main and (args.enable_data_sanity_check or args.sanity_check_only):
        run_data_sanity_check(args)
        if args.sanity_check_only:
            dist.destroy_process_group()
            return

    # ── Model ─────────────────────────────────────────────────────────────
    model = Any2Full(encoder=args.encoder, da_ckpt_path=args.da_ckpt_path, args=args).to(device)
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=False,
                gradient_as_bucket_view=True)
    model.module.args = args
    resume_model_path = args.resume_any2full or args.resume_model
    if resume_model_path:
        checkpoint = torch.load(resume_model_path, map_location='cpu')
        if isinstance(checkpoint, dict) and 'model_args' in checkpoint and args.restore_checkpoint_model_args:
            for key, value in checkpoint['model_args'].items():
                if hasattr(args, key):
                    setattr(args, key, value)
            model.module.args = args
        state, state_key = select_checkpoint_state(checkpoint, keys=('ema', 'state_dict', 'model'))
        state, key_norm = normalize_state_dict_keys(state)
        missing, unexpected = model.module.load_state_dict(state, strict=False)
        if is_main:
            label = 'resume Any2Full' if args.resume_any2full else 'resume model'
            print(f'Loaded {label} from {resume_model_path} [{state_key}, {key_norm}]: '
                  f'missing={len(missing)} unexpected={len(unexpected)}')
            if isinstance(checkpoint, dict) and 'model_args' in checkpoint and not args.restore_checkpoint_model_args:
                print('Checkpoint model_args ignored for continued training; using current CLI args.')
    ema   = EMA(model, decay=0.9999) if is_main else None
    if is_main and args.resume_ema:
        checkpoint = torch.load(args.resume_ema, map_location='cpu')
        if isinstance(checkpoint, dict) and 'model_args' in checkpoint and args.restore_checkpoint_model_args:
            for key, value in checkpoint['model_args'].items():
                if hasattr(args, key):
                    setattr(args, key, value)
            model.module.args = args
            ema.shadow.args = args
        state, state_key = select_checkpoint_state(checkpoint, keys=('ema', 'state_dict', 'model'))
        state, key_norm = normalize_state_dict_keys(state)
        missing, unexpected = ema.shadow.load_state_dict(state, strict=False)
        print(f'Loaded resume EMA from {args.resume_ema}: '
              f'[{state_key}, {key_norm}] missing={len(missing)} unexpected={len(unexpected)}')
        if isinstance(checkpoint, dict) and 'model_args' in checkpoint and not args.restore_checkpoint_model_args:
            print('Checkpoint EMA model_args ignored for continued training; using current CLI args.')

    if is_main:
        tp = sum(p.numel() for p in model.parameters() if p.requires_grad)
        tt = sum(p.numel() for p in model.parameters())
        print(f'Trainable: {tp:,}/{tt:,} ({100*tp/tt:.1f}%)')

    # ── Datasets ──────────────────────────────────────────────────────────
    if is_main: print('Building datasets...')
    train_ds = TrainDataset(
        HypersimDataset( f'{args.data_root}/hypersim',  augment=True),
        VKITTI2Dataset(  f'{args.data_root}/vkitti2',   augment=True),
        TartanAirDataset(f'{args.data_root}/tartanair', augment=True),
    )
    target_counts = [args.n_hypersim, args.n_vkitti2, args.n_tartanair]
    sampler = build_balanced_distributed_sampler(
        train_ds,
        target_counts,
        num_replicas=world_size,
        rank=rank,
        seed=42,
    )
    if is_main:
        total_samples = sum(target_counts)
        effective_batch = args.batch_size * args.accum_steps * world_size
        print(f'Training mix per global epoch: Hypersim={args.n_hypersim:,} '
              f'VKITTI2={args.n_vkitti2:,} TartanAir={args.n_tartanair:,} '
              f'total={total_samples:,}')
        print(f'Effective batch size: {args.batch_size} x {args.accum_steps} x {world_size} = {effective_batch}')
    loader_kwargs = dict(
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    if args.num_workers > 0:
        loader_kwargs.update(
            persistent_workers=True,
            prefetch_factor=args.prefetch_factor,
        )
    loader = DataLoader(train_ds, **loader_kwargs)

    # ── Optimiser + scheduler ─────────────────────────────────────────────
    criterion = DepthCompletionLoss(
        w_ssi=args.loss_w_ssi,
        w_gm=args.loss_w_gm,
        w_anchor=args.loss_w_anchor,
        w_rssim=args.loss_w_rssim,
        disable_rssim=args.disable_rssim,
    )
    ramp_criterion = RampMetricLoss(
        w_metric_disp=args.loss_w_metric_disp,
        w_metric_anchor=args.loss_w_metric_anchor,
        w_align_anchor=args.loss_w_align_anchor,
    )
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    if args.use_adamw:
        optimizer = optim.AdamW(trainable_params, lr=args.lr, eps=1e-8, weight_decay=args.weight_decay)
    else:
        optimizer = optim.Adam(trainable_params, lr=args.lr, eps=1e-8, weight_decay=args.weight_decay)
    if is_main:
        print(f'Optimizer: {"AdamW" if args.use_adamw else "Adam"}  lr={args.lr:.2e}  weight_decay={args.weight_decay}')
        print(
            f'Loss weights: ssi={criterion.w_ssi:.3f} gm={criterion.w_gm:.3f} '
            f'anchor={criterion.w_anchor:.3f} rssim={criterion.w_rssim:.3f}'
        )
        print(
            f'Prompt regularization: prompt_delta={args.prompt_delta_reg_weight:.3f} '
            f'fusion_delta={args.fusion_delta_reg_weight:.3f}'
        )
        if args.use_dma:
            print(
                f'RAMP-DC Phase 1 DMA: enabled  eps={args.dma_eps:.1e} '
                f'min_points={args.dma_min_points}  '
                f'metric_loss_weights disp={args.loss_w_metric_disp:.3f} '
                f'anchor={args.loss_w_metric_anchor:.3f} '
                f'align={args.loss_w_align_anchor:.3f}'
            )
        else:
            print('RAMP-DC Phase 1 DMA: disabled')
        if args.prompt_residual_mode == 'bounded':
            print(
                f'Prompt bounded guard: scale_limit={args.prompt_scale_limit:.4f} '
                f'fusion_scale={args.prompt_fusion_scale:.4f} '
                f'scale_final={args.prompt_scale_final_limit if args.prompt_scale_final_limit is not None else args.prompt_scale_limit:.4f} '
                f'fusion_final={args.prompt_fusion_final_scale if args.prompt_fusion_final_scale is not None else args.prompt_fusion_scale:.4f} '
                f'capacity_ramp_start={args.prompt_capacity_ramp_start} '
                f'capacity_ramp_steps={args.prompt_capacity_ramp_steps} '
                f'warmup_steps={args.prompt_warmup_steps}'
            )
        else:
            print('Prompt bounded guard: disabled (raw paper-style FiLM residuals)')
        print(
            f'Prompt trainable mode: train_inner_prompt_depth={args.train_inner_prompt_depth} '
            f'prompt_train_mode={args.prompt_train_mode} '
            f'identity_init={args.prompt_identity_init}'
        )
        if args.use_dma:
            print('Training objective: normalized Any2Full loss + optional DMA metric losses')
        else:
            print('Training objective: Lssi + Lgm + Lanchor + Lr-ssim')

    def lr_lambda(step):
        # step here is last_epoch (0-based optimizer step count)
        s = step + 1  # 1-based step
        if s <= args.warmup_steps:
            return s / args.warmup_steps
        t = (s - args.warmup_steps) / max(1, args.scheduler_total_steps - args.warmup_steps)
        t = min(max(t, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * t))

    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda,
        last_epoch=args.start_step - 1 if args.start_step > 0 else -1,
    )

    # LR sanity check on rank 0
    if is_main:
        check_steps = sorted({
            max(1, min(args.scheduler_total_steps, s))
            for s in (1, 20, 1000, args.warmup_steps // 2, args.warmup_steps, args.scheduler_total_steps)
        })
        sampled_lrs = [args.lr * lr_lambda(s - 1) for s in check_steps]
        print('LR schedule sanity check (step -> lr):')
        for s, lr_v in zip(check_steps, sampled_lrs):
            print(f'  step {s:>8d} -> lr={lr_v:.6e}')
        assert max(sampled_lrs) <= args.lr * 1.0001, \
            f'LR exceeds base_lr! max={max(sampled_lrs):.6e} base={args.lr:.6e}'
        print('LR assertion OK')

    # ── Training loop ─────────────────────────────────────────────────────
    model.train()
    step      = args.start_step
    epoch     = 0
    best_rmse = args.best_rmse
    skipped_batches       = 0
    consecutive_bad       = 0
    _diag_dump_count      = 0
    _nd_cmp_done          = [False]
    loss_keys = [
        'total', 'ssi', 'gm', 'anchor', 'rssim', 'disp_reg', 'prompt_reg',
        'metric_total', 'metric_disp', 'metric_anchor', 'align_anchor',
    ]
    if is_main and args.start_step > 0:
        print(f'Warm-start continuation from step {args.start_step}; '
              f'initial lr={scheduler.get_last_lr()[0]:.2e}; '
              f'initial best_rmse={best_rmse:.4f}')

    while step < args.total_steps:
        epoch += 1
        sampler.set_epoch(epoch)
        optimizer.zero_grad()
        accum_loss = {k: 0.0 for k in loss_keys}
        log_count = 0

        for i, batch in enumerate(tqdm(loader, desc=f'epoch {epoch}', disable=not is_main)):
            if step >= args.total_steps:
                break

            rgb    = batch['rgb'].to(device, non_blocking=True)
            gt     = batch['depth'].to(device, non_blocking=True)
            sparse = batch['sparse_depth'].to(device, non_blocking=True)
            # batch meta (keep on CPU for logging)
            b_dataset_id   = batch.get('dataset_id',   None)
            b_dataset_name = batch.get('dataset_name', None)
            b_sparse_pat   = batch.get('sparse_pattern', None)
            b_valid_ratio  = batch.get('valid_ratio',  None)
            b_sparse_valid = batch.get('sparse_valid_count', None)

            sync_grad = (i + 1) % args.accum_steps == 0
            sync_ctx = nullcontext() if sync_grad else model.no_sync()
            batch_skipped = False
            skip_reason   = ''
            skip_code     = 0
            loss_dict = {k: rgb.new_tensor(0.0) for k in loss_keys}
            with sync_ctx:
                args.current_step = step
                model.module.args = args
                model_out     = model({'rgb': rgb, 'dep': sparse})
                raw_disparity_pre = model_out['disparity_pre']
                if args.use_dma:
                    disparity_pre = model_out['p_final']
                else:
                    # Loss in relative domain (paper Sec C.1); init_scailing is inference-only
                    disparity_pre = raw_disparity_pre

                eps = args.min_depth
                if 'valid_mask' in batch:
                    gt_valid = batch['valid_mask'].to(device, non_blocking=True).bool()
                    gt_valid = gt_valid & torch.isfinite(gt) & (gt > eps)
                else:
                    gt_valid = torch.isfinite(gt) & (gt > eps)
                sparse_valid = torch.isfinite(sparse) & (sparse > eps)
                anchor_valid = sparse_valid & gt_valid
                min_anchors  = anchor_valid.view(sparse.shape[0], -1).sum(dim=1).min().item()

                if min_anchors < 10:
                    batch_skipped = True
                    skip_reason   = f'sparse anchors={min_anchors}'
                    skip_code     = 1
                else:
                    gt_disp  = torch.where(gt_valid, 1.0 / gt.clamp(min=eps), gt.new_tensor(0.0))
                    # Fix 1: mask invalid sparse pixels (avoid 1/eps = 1e6 contamination)
                    sp_disp  = torch.where(anchor_valid, 1.0 / sparse.clamp(min=eps), sparse.new_tensor(0.0))

                    pred_nd_list, gt_nd_list = [], []
                    pred_sigma_list, gt_sigma_list = [], []
                    for bi in range(sparse.shape[0]):
                        pred_i = disparity_pre[bi]
                        gt_i   = gt_disp[bi]
                        gv_i   = gt_valid[bi]

                        # Paper C.1/C.3: normalize pred and GT with full-image (Omega) stats.
                        # All loss terms (Lssi, Lgm, Lanchor, Lrssim) operate in this space.
                        # Lanchor uses the same pred_nd/gt_nd, just masked to Omega_s (Eq.8).
                        # Prediction statistics must stay differentiable. Detaching them makes the
                        # loss value scale/shift invariant but leaves a non-invariant gradient that
                        # can drive the frozen DPT head output toward low-variance collapse.
                        pred_mu, pred_sigma = _masked_mean_std(pred_i, gv_i, args.norm_std_floor, detach=False)
                        gt_mu, gt_sigma = _masked_mean_std(gt_i, gv_i, args.norm_std_floor, detach=True)

                        pred_nd_i = (pred_i - pred_mu) / pred_sigma
                        gt_nd_i   = torch.where(gv_i, (gt_i - gt_mu) / gt_sigma, gt_i.new_tensor(0.0))

                        pred_nd_list.append(pred_nd_i)
                        gt_nd_list.append(gt_nd_i)
                        pred_sigma_list.append(pred_sigma.detach())
                        gt_sigma_list.append(gt_sigma.detach())

                    pred_nd = torch.stack(pred_nd_list)
                    gt_nd   = torch.stack(gt_nd_list)
                    pred_sigma_batch = torch.stack(pred_sigma_list)
                    gt_sigma_batch = torch.stack(gt_sigma_list)

                    finite_ok = (
                        torch.isfinite(pred_nd).all()
                        and torch.isfinite(gt_nd[gt_valid]).all()
                    )
                    if not finite_ok:
                        batch_skipped = True
                        skip_reason   = 'non-finite pred_nd/gt_nd'
                        skip_code     = 2
                    else:
                        # one-batch diagnostic
                        if is_main and not _nd_cmp_done[0]:
                            _nd_cmp_done[0] = True
                            pn_p99 = _safe_quantile(pred_nd, [0.99])[0]
                            gn_p99 = _safe_quantile(gt_nd[gt_valid], [0.99])[0]
                            dr_p99 = _safe_quantile((pred_nd - gt_nd).abs()[gt_valid], [0.99])[0]
                            ar_p99 = _safe_quantile((pred_nd - gt_nd).abs()[anchor_valid], [0.99])[0]
                            print(
                                f'[nd_cmp] pred_nd p99={pn_p99:.3f} | gt_nd p99={gn_p99:.3f} | '
                                f'dense_res_p99={dr_p99:.3f} | anc_res_p99={ar_p99:.3f}'
                            )
                        # Lanchor uses same pred_nd/gt_nd as dense losses, masked to Omega_s (paper Eq.8)
                        loss_dict = criterion(
                            pred_nd, gt_nd, gt_nd, gt_valid, anchor_valid,
                        )
                        if args.use_dma:
                            metric_loss = ramp_criterion(
                                model_out=model_out,
                                gt_depth=gt,
                                gt_disp=gt_disp,
                                gt_valid=gt_valid,
                                sparse_depth=sparse,
                                sparse_disp=sp_disp,
                                sparse_valid=anchor_valid,
                            )
                        else:
                            zero_metric = raw_disparity_pre.sum() * 0.0
                            metric_loss = {
                                'metric_total': zero_metric,
                                'metric_disp': zero_metric,
                                'metric_anchor': zero_metric,
                                'align_anchor': zero_metric,
                            }
                        loss_dict.update(metric_loss)
                        loss_dict['total'] = loss_dict['total'] + metric_loss['metric_total']
                        raw_finite = torch.isfinite(raw_disparity_pre)
                        if args.disp_reg_weight > 0 and raw_finite.any():
                            disp_excess = torch.relu(
                                raw_disparity_pre[raw_finite].abs() - args.disp_reg_max
                            )
                            disp_reg = disp_excess.pow(2).mean()
                        else:
                            disp_reg = raw_disparity_pre.sum() * 0.0
                        loss_dict['disp_reg'] = disp_reg
                        loss_dict['total'] = loss_dict['total'] + args.disp_reg_weight * disp_reg
                        prompt_reg = (
                            args.prompt_delta_reg_weight * model_out['prompt_delta_reg']
                            + args.fusion_delta_reg_weight * model_out['fusion_delta_reg']
                        )
                        loss_dict['prompt_reg'] = prompt_reg
                        loss_dict['total'] = loss_dict['total'] + prompt_reg
                        loss_val = float(loss_dict['total'].detach().cpu().item())
                        if not torch.isfinite(loss_dict['total']):
                            batch_skipped = True
                            skip_reason   = f'non-finite loss={loss_val}'
                            skip_code     = 3
                        elif args.loss_spike_threshold > 0 and loss_val > args.loss_spike_threshold:
                            batch_skipped = True
                            skip_reason   = (
                                f'finite loss spike={loss_val:.6f} > '
                                f'loss_spike_threshold={args.loss_spike_threshold:.6f}'
                            )
                            skip_code     = 4
                        else:
                            if is_main and args.debug_bad_batch and loss_val > args.bad_loss_threshold:
                                if _diag_dump_count < args.max_bad_batches:
                                    _diag_dump_count += 1
                                    lr_now_dump = scheduler.get_last_lr()[0]
                                    dump_bad_batch(batch, step, loss_val, loss_dict,
                                                   lr_now_dump, pred_nd, gt_nd, gt_valid,
                                                   anchor_valid, args)

            # Sync skip decision BEFORE backward to prevent NCCL deadlock
            if world_size > 1:
                skip_flag = torch.tensor(int(batch_skipped), device=device)
                dist.all_reduce(skip_flag, op=dist.ReduceOp.MAX)
                batch_skipped = skip_flag.item() > 0
                skip_code_t = torch.tensor(skip_code, device=device)
                dist.all_reduce(skip_code_t, op=dist.ReduceOp.MAX)
                skip_code = int(skip_code_t.item())
                min_anchors_t = torch.tensor(float(min_anchors), device=device)
                dist.all_reduce(min_anchors_t, op=dist.ReduceOp.MIN)
                global_min_anchors = int(min_anchors_t.item())
                if batch_skipped and not skip_reason:
                    if skip_code == 1:
                        skip_reason = f'global sparse anchors={global_min_anchors}'
                    elif skip_code == 2:
                        skip_reason = 'global non-finite pred_nd/gt_nd'
                    elif skip_code == 3:
                        skip_reason = 'global non-finite loss'
                    elif skip_code == 4:
                        skip_reason = 'global finite loss spike'
                    else:
                        skip_reason = 'global skip'

            if not batch_skipped and torch.is_tensor(loss_dict.get('total')):
                loss = loss_dict['total'] / args.accum_steps
                loss.backward()

            if batch_skipped:
                skipped_batches += 1
                consecutive_bad += 1
                if is_main:
                    print(f'[warn] step={step} i={i} skipping microbatch: {skip_reason} '
                          f'(total_skipped={skipped_batches} consecutive={consecutive_bad})')
                if consecutive_bad >= 20:
                    raise RuntimeError(
                        f'20 consecutive bad batches at step={step}. '
                        f'sparse stats: min={sparse.min():.4f} max={sparse.max():.4f} '
                        f'raw_disparity_pre: min={raw_disparity_pre.min():.4f} max={raw_disparity_pre.max():.4f} '
                        f'train_disparity: min={disparity_pre.min():.4f} max={disparity_pre.max():.4f} '
                        f'finite={torch.isfinite(raw_disparity_pre).all() and torch.isfinite(disparity_pre).all()}'
                    )
                # Zero out any partial grads from the forward pass and skip optimizer step
                optimizer.zero_grad()
            else:
                consecutive_bad = 0

            for k in accum_loss:
                v = loss_dict[k]
                accum_loss[k] += (v.item() if torch.is_tensor(v) else v) / args.accum_steps

            # gradient accumulation step — skip if this microbatch was bad
            if (i + 1) % args.accum_steps == 0 and not batch_skipped:
                grad_norm_preclip = nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
                log_count += 1

                if ema is not None:
                    ema.update(model)

                # ── logging ───────────────────────────────────────────────
                if is_main and step % args.log_interval == 0:
                    log_loss = {k: v / max(1, log_count) for k, v in accum_loss.items()}
                    lr_now  = scheduler.get_last_lr()[0]
                    ep_frac = step * args.accum_steps * args.batch_size * world_size / (args.n_hypersim + args.n_vkitti2 + args.n_tartanair)
                    gnp_value = as_float(grad_norm_preclip)
                    prompt_diag = {
                        'film_warmup': as_float(model_out['prompt_warmup_factor']),
                        'film_scale_limit': as_float(model_out['runtime_prompt_scale_limit']),
                        'film_fusion_limit': as_float(model_out['runtime_prompt_fusion_scale']),
                        'fusion_delta_ratio': as_float(model_out['fusion_delta_ratio']),
                        'film_scale_sat': as_float(model_out['prompt_scale_saturation']),
                        'film_fusion_sat': as_float(model_out['prompt_fusion_saturation']),
                        'pred_sigma': as_float(pred_sigma_batch.mean()),
                        'gt_sigma': as_float(gt_sigma_batch.mean()),
                    }
                    if args.use_dma:
                        def _out_mean(key, default=0.0):
                            value = model_out.get(key, None)
                            if torch.is_tensor(value):
                                return as_float(value.float().mean())
                            return default

                        prompt_diag.update({
                            'dma_align_a': _out_mean('align_a', 1.0),
                            'dma_align_b': _out_mean('align_b', 0.0),
                            'dma_fit_rate': _out_mean('align_fit_ok', 0.0),
                            'dma_anchor_count': _out_mean('anchor_count', 0.0),
                            'dma_anchor_res_before': _out_mean('anchor_residual_before', 0.0),
                            'dma_anchor_res_after': _out_mean('anchor_residual_after', 0.0),
                        })
                    log_msg = (
                        f'step {step}/{args.total_steps} ep {ep_frac:.2f} | '
                        f'lr {lr_now:.2e} | loss {log_loss["total"]:.4f} | '
                        f'ssi {log_loss["ssi"]:.4f} gm {log_loss["gm"]:.4f} '
                        f'anchor {log_loss["anchor"]:.4f} rssim {log_loss["rssim"]:.4f} '
                        f'disp_reg {log_loss["disp_reg"]:.4f} '
                    )
                    if args.prompt_delta_reg_weight != 0 or args.fusion_delta_reg_weight != 0:
                        log_msg += f'prompt_reg {log_loss["prompt_reg"]:.4f} '
                    log_msg += (
                        f'| gnorm_preclip {gnp_value:.3e} '
                        f'| film warm/lim={prompt_diag["film_warmup"]:.3f}/'
                        f'{prompt_diag["film_scale_limit"]:.4f}/'
                        f'{prompt_diag["film_fusion_limit"]:.4f} '
                        f'delta={prompt_diag["fusion_delta_ratio"]:.4e} '
                        f'sat={prompt_diag["film_scale_sat"]:.3f}/'
                        f'{prompt_diag["film_fusion_sat"]:.3f} '
                        f'sigma={prompt_diag["pred_sigma"]:.3e}/{prompt_diag["gt_sigma"]:.3e}'
                    )
                    if args.use_dma:
                        log_msg += (
                            f' | dma a/b={prompt_diag["dma_align_a"]:.3e}/'
                            f'{prompt_diag["dma_align_b"]:.3e} '
                            f'fit={prompt_diag["dma_fit_rate"]:.2f} '
                            f'anchors={prompt_diag["dma_anchor_count"]:.1f} '
                            f'anc_raw/align={prompt_diag["dma_anchor_res_before"]:.3e}/'
                            f'{prompt_diag["dma_anchor_res_after"]:.3e} '
                            f'metric={log_loss["metric_total"]:.4f}/'
                            f'{log_loss["metric_disp"]:.4f}/'
                            f'{log_loss["metric_anchor"]:.4f}/'
                            f'{log_loss["align_anchor"]:.4f}'
                        )
                    print(log_msg)

                    train_row = {
                        'step': step, 'epoch': ep_frac, 'lr': lr_now,
                        'loss': log_loss['total'], 'ssi': log_loss['ssi'],
                        'gm': log_loss['gm'], 'anchor': log_loss['anchor'],
                        'rssim': log_loss['rssim'], 'disp_reg': log_loss['disp_reg'],
                        'grad_norm_preclip': gnp_value,
                        **prompt_diag,
                    }
                    train_fields = [
                        'step','epoch','lr','loss','ssi','gm','anchor','rssim','disp_reg',
                        'prompt_reg','grad_norm_preclip','film_warmup','film_scale_limit',
                        'film_fusion_limit','fusion_delta_ratio','film_scale_sat','film_fusion_sat',
                        'pred_sigma','gt_sigma'
                    ]
                    if args.use_dma:
                        train_row.update({
                            'metric_total': log_loss['metric_total'],
                            'metric_disp': log_loss['metric_disp'],
                            'metric_anchor': log_loss['metric_anchor'],
                            'align_anchor': log_loss['align_anchor'],
                        })
                        train_fields.extend([
                            'metric_total', 'metric_disp', 'metric_anchor', 'align_anchor',
                            'dma_align_a', 'dma_align_b', 'dma_fit_rate', 'dma_anchor_count',
                            'dma_anchor_res_before', 'dma_anchor_res_after',
                        ])
                    if args.prompt_delta_reg_weight != 0 or args.fusion_delta_reg_weight != 0:
                        train_row['prompt_reg'] = log_loss['prompt_reg']
                    else:
                        train_fields.remove('prompt_reg')
                    append_csv(train_csv, train_row, train_fields)
                    if wandb_run:
                        wandb_payload = {
                            'train/loss':              log_loss['total'],
                            'train/ssi':               log_loss['ssi'],
                            'train/gm':                log_loss['gm'],
                            'train/anchor':            log_loss['anchor'],
                            'train/rssim':             log_loss['rssim'],
                            'train/disp_reg':          log_loss['disp_reg'],
                            'train/grad_norm_preclip': gnp_value,
                            'train/grad_clip':         args.grad_clip,
                            'train/lr':                lr_now,
                            'epoch':                   ep_frac,
                        }
                        if args.prompt_delta_reg_weight != 0 or args.fusion_delta_reg_weight != 0:
                            wandb_payload['train/prompt_reg'] = log_loss['prompt_reg']
                        if args.use_dma:
                            wandb_payload.update({
                                'train/metric_total': log_loss['metric_total'],
                                'train/metric_disp': log_loss['metric_disp'],
                                'train/metric_anchor': log_loss['metric_anchor'],
                                'train/align_anchor': log_loss['align_anchor'],
                                'dma/align_a': prompt_diag['dma_align_a'],
                                'dma/align_b': prompt_diag['dma_align_b'],
                                'dma/fit_rate': prompt_diag['dma_fit_rate'],
                                'dma/anchor_count': prompt_diag['dma_anchor_count'],
                                'dma/anchor_res_before': prompt_diag['dma_anchor_res_before'],
                                'dma/anchor_res_after': prompt_diag['dma_anchor_res_after'],
                            })
                        wandb_payload.update({
                            'prompt/film_warmup': prompt_diag['film_warmup'],
                            'prompt/film_scale_limit': prompt_diag['film_scale_limit'],
                            'prompt/film_fusion_limit': prompt_diag['film_fusion_limit'],
                            'prompt/fusion_delta_ratio': prompt_diag['fusion_delta_ratio'],
                            'prompt/film_scale_sat': prompt_diag['film_scale_sat'],
                            'prompt/film_fusion_sat': prompt_diag['film_fusion_sat'],
                            'train/pred_sigma': prompt_diag['pred_sigma'],
                            'train/gt_sigma': prompt_diag['gt_sigma'],
                        })
                        wandb_run.log(wandb_payload, step=step)

                    # ── diagnostics ──────────────────────────────────────
                    if not batch_skipped:
                        # sparse anchor stats per batch element
                        anchor_counts = anchor_valid.view(sparse.shape[0], -1).sum(dim=1).float()
                        sp_vals_list = [sp_disp[bi][anchor_valid[bi]].detach() for bi in range(sparse.shape[0])]
                        sparse_means = torch.stack([v.mean() for v in sp_vals_list])
                        sparse_stds  = torch.stack([v.std() if v.numel() > 1 else v.new_tensor(0.0) for v in sp_vals_list])

                        ac_min, ac_med, ac_max = _safe_min_med_max(anchor_counts)
                        sm_min, sm_med, sm_max = _safe_min_med_max(sparse_means)
                        ss_min, ss_p1, ss_med, ss_p99, ss_max = _safe_quantile(sparse_stds, [0.0, 0.01, 0.5, 0.99, 1.0])

                        rdp_min, rdp_p1, rdp_med, rdp_p99, rdp_max = _safe_quantile(raw_disparity_pre, [0.0, 0.01, 0.5, 0.99, 1.0])
                        dp_min, dp_p1, dp_med, dp_p99, dp_max = _safe_quantile(disparity_pre, [0.0, 0.01, 0.5, 0.99, 1.0])
                        if args.use_dma and torch.is_tensor(model_out.get('p_align', None)):
                            pa_min, pa_p1, pa_med, pa_p99, pa_max = _safe_quantile(model_out['p_align'], [0.0, 0.01, 0.5, 0.99, 1.0])
                        else:
                            pa_min = pa_p1 = pa_med = pa_p99 = pa_max = float('nan')
                        p_align_msg = (
                            f'p_align={pa_min:.3f}/{pa_p1:.3f}/{pa_med:.3f}/{pa_p99:.3f}/{pa_max:.3f} '
                            if args.use_dma else ''
                        )
                        pn_min, pn_p1, pn_med, pn_p99, pn_max = _safe_quantile(pred_nd, [0.0, 0.01, 0.5, 0.99, 1.0])
                        gn_min, gn_p1, gn_med, gn_p99, gn_max = _safe_quantile(gt_nd[gt_valid], [0.0, 0.01, 0.5, 0.99, 1.0])

                        dense_res = (pred_nd - gt_nd).abs()[gt_valid]
                        dr_p50, dr_p90, dr_p99 = _safe_quantile(dense_res, [0.5, 0.9, 0.99])

                        anc_res = (pred_nd - gt_nd).abs()[anchor_valid]
                        ar_p50, ar_p90, ar_p99 = _safe_quantile(anc_res, [0.5, 0.9, 0.99])

                        print(
                            f'[diag] step={step} '
                            f'anchor_count={ac_min:.0f}/{ac_med:.0f}/{ac_max:.0f} '
                            f'sparse_mean={sm_min:.3f}/{sm_med:.3f}/{sm_max:.3f} '
                            f'sparse_std={ss_min:.3e}/{ss_p1:.3e}/{ss_med:.3e}/{ss_p99:.3e}/{ss_max:.3e} '
                            f'raw_disp={rdp_min:.3f}/{rdp_p1:.3f}/{rdp_med:.3f}/{rdp_p99:.3f}/{rdp_max:.3f} '
                            f'train_disp={dp_min:.3f}/{dp_p1:.3f}/{dp_med:.3f}/{dp_p99:.3f}/{dp_max:.3f} '
                            f'{p_align_msg}'
                            f'pred_nd={pn_min:.2f}/{pn_p1:.2f}/{pn_med:.2f}/{pn_p99:.2f}/{pn_max:.2f} '
                            f'gt_nd={gn_min:.2f}/{gn_p1:.2f}/{gn_med:.2f}/{gn_p99:.2f}/{gn_max:.2f} '
                            f'dense_res_p50/p90/p99={dr_p50:.3f}/{dr_p90:.3f}/{dr_p99:.3f} '
                            f'anc_res_p50/p90/p99={ar_p50:.3f}/{ar_p90:.3f}/{ar_p99:.3f}'
                        )

                        warnings_triggered = []
                        if ss_min < 1e-3:
                            warnings_triggered.append(f'sparse_std_min={ss_min:.3e}<1e-3')
                        if abs(pn_p99) > 100:
                            warnings_triggered.append(f'abs(pred_nd)_p99={pn_p99:.2f}>100')
                        if abs(gn_p99) > 100:
                            warnings_triggered.append(f'abs(gt_nd)_p99={gn_p99:.2f}>100')
                        if dr_p99 > 100:
                            warnings_triggered.append(f'dense_res_p99={dr_p99:.3f}>100')
                        if ar_p99 > 100:
                            warnings_triggered.append(f'anc_res_p99={ar_p99:.3f}>100')
                        if gnp_value > 1e5:
                            warnings_triggered.append(f'grad_norm_preclip={gnp_value:.3e}>1e5')
                        if abs(rdp_p99) > 100:
                            warnings_triggered.append(f'abs(raw_disp)_p99={rdp_p99:.2f}>100')

                        if warnings_triggered:
                            print(f'[warn_diag] step={step}: ' + ', '.join(warnings_triggered))

                    accum_loss = {k: 0.0 for k in accum_loss}
                    log_count = 0

                # ── validation ────────────────────────────────────────────
                if args.eval_interval > 0 and step % args.eval_interval == 0:
                    dist.barrier()
                    if is_main:
                        ema.shadow.args = args
                        metrics = run_val(ema.shadow, args, device, step, wandb_run)
                        if metrics:
                            append_csv(val_csv, {
                                'step': step,
                                'best_score_before': best_rmse,
                                **metrics,
                            }, ['step', 'best_score_before'] + list(metrics.keys()))
                        rmse_vals = [v for k, v in metrics.items() if k.endswith('_rmse')]
                        score = sum(rmse_vals) / len(rmse_vals) if rmse_vals else float('inf')
                        if score < best_rmse:
                            best_rmse = score
                            ep_frac = step * args.accum_steps * args.batch_size * dist.get_world_size() / (args.n_hypersim + args.n_vkitti2 + args.n_tartanair)
                            torch.save({
                                'state_dict': ema.shadow.state_dict(),
                                'step': step,
                                'epoch': ep_frac,
                                'score': score,
                                'model_args': model_runtime_config(args),
                            }, f'{args.out_dir}/best.pth')
                            print(f'  -> new best score {score:.4f} (mean RMSE over {len(rmse_vals)} datasets) at step {step} ep {ep_frac:.2f}')
                    dist.barrier()

                # ── checkpoint ───────────────────────────────────────────
                if args.save_interval > 0 and step % args.save_interval == 0:
                    dist.barrier()
                    if is_main:
                        ep_frac_ckpt = step * args.accum_steps * args.batch_size * world_size / (args.n_hypersim + args.n_vkitti2 + args.n_tartanair)
                        torch.save({
                            'step': step,
                            'model': model.module.state_dict(),
                            'ema': ema.shadow.state_dict(),
                            'optimizer': optimizer.state_dict(),
                            'scheduler': scheduler.state_dict(),
                            'best_rmse': best_rmse,
                            'model_args': model_runtime_config(args),
                        }, f'{args.out_dir}/train_state_{step:07d}.pth')
                        torch.save({
                            'state_dict': ema.shadow.state_dict(),
                            'step': step,
                            'model_args': model_runtime_config(args),
                        }, f'{args.out_dir}/ckpt_{step:07d}.pth')
                    dist.barrier()

                if step >= args.total_steps or args.debug_one_batch:
                    break

    if is_main:
        torch.save({
            'state_dict': ema.shadow.state_dict(),
            'step': step,
            'model_args': model_runtime_config(args),
        }, f'{args.out_dir}/final.pth')
        print('Done.')
        if wandb_run:
            wandb_run.finish()

    dist.destroy_process_group()


if __name__ == '__main__':
    main()
