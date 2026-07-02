"""Evaluate on OMNI-DC Uniformat KITTI DC (top_crop=96, 256x1216)."""
import argparse, math, sys, time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]

IMG_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMG_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

class UniformatDataset(Dataset):
    def __init__(self, root):
        self.files = sorted(Path(root).glob("*.npy"))
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        d = np.load(self.files[i], allow_pickle=True).item()
        rgb = torch.from_numpy(d['rgb'].astype(np.float32) / 255.0).permute(2,0,1)
        rgb = (rgb - IMG_MEAN) / IMG_STD
        dep = torch.from_numpy(d['dep']).unsqueeze(0)
        gt  = torch.from_numpy(d['gt']).unsqueeze(0)
        return {'rgb': rgb, 'dep': dep, 'gt': gt}

METRIC_KEYS = ('rmse','mae','irmse','imae','rel','d1','d2','d3','d102','d105','d110')

def metrics(pred, gt, valid):
    p, g = pred[valid], gt[valid]
    diff = p - g; sq = diff.square()
    inv  = 1/p.clamp_min(1e-8) - 1/g.clamp_min(1e-8)
    ratio = torch.maximum(p/g, g/p.clamp_min(1e-8))
    return dict(rmse=sq.mean().sqrt().item(), mae=diff.abs().mean().item(),
                irmse=inv.square().mean().sqrt().item(), imae=inv.abs().mean().item(),
                rel=(diff.abs()/g).mean().item(),
                d1=(ratio<1.25).float().mean().item(),
                d2=(ratio<1.25**2).float().mean().item(),
                d3=(ratio<1.25**3).float().mean().item(),
                d102=(ratio<1.02).float().mean().item(),
                d105=(ratio<1.05).float().mean().item(),
                d110=(ratio<1.10).float().mean().item(),
                sq_sum=sq.sum().item(), abs_sum=diff.abs().sum().item(),
                rel_sum=(diff.abs()/g).sum().item(), valid_pixels=int(valid.sum()))

def run_a2f(args_):
    sys.path.insert(0, str(REPO_ROOT))
    from model.ours.any2full import Any2Full
    from types import SimpleNamespace
    margs = SimpleNamespace(stage=1, init_scailing=True, min_depth=1e-6, max_depth=1000.0)
    model = Any2Full(encoder=args_.encoder, da_ckpt_path=None, args=margs)
    ckpt  = torch.load(args_.checkpoint, map_location='cpu')
    state = OrderedDict((k.replace('module.',''),v) for k,v in ckpt['state_dict'].items())
    model.load_state_dict(state, strict=False)
    return model

def run_omnidc(args_):
    OMNIDC_SRC = REPO_ROOT / 'thirdparty/OMNI-DC/src'
    sys.path.insert(0, str(OMNIDC_SRC))
    import importlib.util, copy
    spec = importlib.util.spec_from_file_location('omnidc_config', OMNIDC_SRC/'config.py')
    mod  = importlib.util.module_from_spec(spec)
    _orig, sys.argv = sys.argv, ['config.py']
    spec.loader.exec_module(mod); sys.argv = _orig
    cfg = mod.args
    ckpt = torch.load(args_.checkpoint, map_location='cpu')
    if 'args' in ckpt:
        for k,v in vars(ckpt['args']).items(): setattr(cfg, k, v)
    from model.ognidc import OGNIDC
    model = OGNIDC(cfg)
    state = OrderedDict((k.replace('module.',''),v) for k,v in ckpt['net'].items())
    model.load_state_dict(state, strict=True)
    return model

def forward(model, batch, device, model_type):
    rgb = batch['rgb'].to(device); dep = batch['dep'].to(device)
    B   = rgb.shape[0]
    if model_type == 'a2f':
        out = model({'rgb': rgb, 'dep': dep})
    else:
        pat = torch.ones(B, dtype=torch.long, device=device)
        K   = torch.zeros(B, 4, device=device)
        out = model({'rgb': rgb, 'dep': dep, 'pattern': pat, 'K': K})
    return out['pred']

def run_shard(gpu, args_, shard_start, shard_end):
    """Run eval on a subset of the dataset on a specific GPU, return totals dict."""
    import json
    device = torch.device(f'cuda:{gpu}')
    dataset = UniformatDataset(args_.data_dir)
    dataset.files = dataset.files[shard_start:shard_end]
    loader = DataLoader(dataset, batch_size=1, shuffle=False,
                        num_workers=2, pin_memory=False)
    model = (run_a2f(args_) if args_.model_type == 'a2f' else run_omnidc(args_))
    model = model.to(device).eval()

    EVAL_MIN, EVAL_MAX = 1e-4, 80.0
    totals = {k: 0.0 for k in METRIC_KEYS}
    totals.update(sq_sum=0.0, abs_sum=0.0, rel_sum=0.0, valid_pixels=0, num_images=0)
    t0 = time.time()
    with torch.no_grad():
        for i, batch in enumerate(loader, 1):
            pred = forward(model, batch, device, args_.model_type).clamp(EVAL_MIN, EVAL_MAX)
            gt   = batch['gt'].to(device)
            valid = (gt[0] > EVAL_MIN) & (gt[0] < EVAL_MAX)
            if not valid.any(): continue
            m = metrics(pred[0], gt[0], valid)
            for k in METRIC_KEYS: totals[k] += m[k]
            for k in ('sq_sum','abs_sum','rel_sum','valid_pixels'): totals[k] += m[k]
            totals['num_images'] += 1
            global_idx = shard_start + i
            if i == 1 or i % 50 == 0 or i == len(loader):
                n = max(totals['num_images'], 1)
                print(f"[GPU{gpu}][{global_idx}/{shard_end}] {time.time()-t0:.1f}s "
                      f"RMSE={totals['rmse']/n:.4f} REL={totals['rel']/n:.4f}", flush=True)
    # write partial result to temp file
    Path(args_.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(args_.out_dir) / f'partial_{gpu}.json').write_text(json.dumps(totals))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='thirdparty/OMNI-DC/datasets/uniformat_release/KITTIDC_test_LiDAR_64')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--model_type', choices=['a2f','omnidc'], required=True)
    p.add_argument('--encoder', default='vitb')
    p.add_argument('--out_dir', required=True)
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--gpus', type=str, default=None, help='comma-separated GPU ids for multi-GPU sharding, e.g. 0,1,2,3')
    args_ = p.parse_args()

    gpu_ids = [int(g) for g in args_.gpus.split(',')] if args_.gpus else None

    # Multi-GPU sharding for a2f (which cannot use DataParallel)
    if gpu_ids and len(gpu_ids) > 1 and args_.model_type == 'a2f':
        import json, multiprocessing as mp
        dataset = UniformatDataset(args_.data_dir)
        n = len(dataset)
        shard_size = (n + len(gpu_ids) - 1) // len(gpu_ids)
        shards = [(i * shard_size, min((i+1) * shard_size, n)) for i in range(len(gpu_ids))]
        procs = []
        for gpu, (s, e) in zip(gpu_ids, shards):
            proc = mp.Process(target=run_shard, args=(gpu, args_, s, e))
            proc.start(); procs.append(proc)
        for proc in procs: proc.join()
        # merge partial results
        totals = {k: 0.0 for k in METRIC_KEYS}
        totals.update(sq_sum=0.0, abs_sum=0.0, rel_sum=0.0, valid_pixels=0, num_images=0)
        for gpu in gpu_ids:
            part = json.loads((Path(args_.out_dir) / f'partial_{gpu}.json').read_text())
            for k in totals: totals[k] += part[k]
            (Path(args_.out_dir) / f'partial_{gpu}.json').unlink()
    else:
        device = torch.device(f'cuda:{gpu_ids[0]}' if gpu_ids else ('cuda' if torch.cuda.is_available() else 'cpu'))
        dataset = UniformatDataset(args_.data_dir)
        loader  = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2, pin_memory=False)
        model = (run_a2f(args_) if args_.model_type == 'a2f' else run_omnidc(args_))
        model = model.to(device).eval()
        if args_.model_type == 'omnidc' and torch.cuda.device_count() > 1:
            model = torch.nn.DataParallel(model)
            loader = DataLoader(dataset, batch_size=args_.batch_size * torch.cuda.device_count(),
                                shuffle=False, num_workers=args_.num_workers, pin_memory=True)
        EVAL_MIN, EVAL_MAX = 1e-4, 80.0
        totals = {k: 0.0 for k in METRIC_KEYS}
        totals.update(sq_sum=0.0, abs_sum=0.0, rel_sum=0.0, valid_pixels=0, num_images=0)
        t0 = time.time()
        with torch.no_grad():
            for i, batch in enumerate(loader, 1):
                pred = forward(model, batch, device, args_.model_type).clamp(EVAL_MIN, EVAL_MAX)
                gt   = batch['gt'].to(device)
                for b in range(gt.shape[0]):
                    valid = (gt[b] > EVAL_MIN) & (gt[b] < EVAL_MAX)
                    if not valid.any(): continue
                    m = metrics(pred[b], gt[b], valid)
                    for k in METRIC_KEYS: totals[k] += m[k]
                    for k in ('sq_sum','abs_sum','rel_sum','valid_pixels'): totals[k] += m[k]
                    totals['num_images'] += 1
                if i==1 or i%50==0 or i==len(loader):
                    n = max(totals['num_images'],1)
                    print(f"[{i}/{len(loader)}] {time.time()-t0:.1f}s "
                          f"RMSE={totals['rmse']/n:.4f} REL={totals['rel']/n:.4f}", flush=True)

    n  = max(totals['num_images'], 1)
    px = max(totals['valid_pixels'], 1)
    avg = {k: totals[k]/n for k in METRIC_KEYS}
    Path(args_.out_dir).mkdir(parents=True, exist_ok=True)
    lines = [
        f"Dataset        : KITTI DC Uniformat (top_crop=96, 256x1216, 749 samples)",
        f"Checkpoint     : {args_.checkpoint}",
        f"Samples evaled : {totals['num_images']}",
        "", "[per-image mean]",
        *[f"{k:<15}{avg[k]:.4f}" for k in METRIC_KEYS],
        "[global pixel]",
        f"RMSE={math.sqrt(totals['sq_sum']/px):.4f}, MAE={totals['abs_sum']/px:.4f}, REL={totals['rel_sum']/px:.4f}",
    ]
    (Path(args_.out_dir)/'eval_kitti_dc.txt').write_text('\n'.join(lines)+'\n')
    print(f"Saved to {args_.out_dir}/eval_kitti_dc.txt")

if __name__ == '__main__': main()
