import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler
import torchvision.transforms.functional as TF
from torchvision.transforms import RandomCrop
from PIL import Image
import cv2
import random
from pathlib import Path
import os

# Optional override for the ml-hypersim camera parameters CSV.
_HYPERSIM_CAM_CSV_ENV = 'HYPERSIM_CAM_CSV'

cv2.setNumThreads(0)
try:
    cv2.ocl.setUseOpenCL(False)
except AttributeError:
    pass


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

_CROP_SIZE = (448, 448)
_CROP_RETRIES = 20
_MIN_CROP_VALID_RATIO = 0.02
_MIN_CROP_VALID_PIXELS = 4096
_MIN_SPARSE_ANCHORS = 10
_SAMPLE_RETRIES = 8


def clean_depth(depth, min_depth, max_depth, invalid_raw_mask=None):
    """Zero-out invalid depth pixels. Never clips — out-of-range → 0."""
    depth = depth.astype(np.float32)
    valid = np.isfinite(depth)
    valid &= depth > min_depth
    valid &= depth <= max_depth
    if invalid_raw_mask is not None:
        valid &= ~invalid_raw_mask
    depth = np.where(valid, depth, 0.0).astype(np.float32)
    return depth, valid


def augment(rgb, depth, valid):
    """Shared spatial augmentation keeping rgb/depth/valid_mask aligned."""
    if random.random() < 0.5:
        rgb   = TF.hflip(rgb)
        depth = TF.hflip(depth)
        valid = TF.hflip(valid)

    target_valid = max(
        _MIN_CROP_VALID_PIXELS,
        int(_CROP_SIZE[0] * _CROP_SIZE[1] * _MIN_CROP_VALID_RATIO),
    )
    best_params = None
    best_valid = -1
    for _ in range(_CROP_RETRIES):
        i, j, h, w = RandomCrop.get_params(rgb, output_size=_CROP_SIZE)
        valid_count = int(TF.crop(valid, i, j, h, w).sum().item())
        if valid_count > best_valid:
            best_valid = valid_count
            best_params = (i, j, h, w)
        if valid_count >= target_valid:
            break

    i, j, h, w = best_params
    rgb   = TF.crop(rgb,   i, j, h, w)
    depth = TF.crop(depth, i, j, h, w)
    valid = TF.crop(valid, i, j, h, w)

    # Color jitter on RGB only
    rgb = TF.adjust_brightness(rgb, 1 + random.uniform(-0.2, 0.2))
    rgb = TF.adjust_contrast(rgb,   1 + random.uniform(-0.2, 0.2))
    rgb = TF.adjust_saturation(rgb, 1 + random.uniform(-0.2, 0.2))

    return rgb, depth, valid


def to_tensor_pair(rgb_np, depth_np, valid_np):
    """(H,W,3) float32 [0,1], (H,W) float32, (H,W) bool → tensors, resize to 518×518."""
    rgb   = TF.to_tensor(rgb_np)                               # (3,H,W)
    depth = torch.from_numpy(depth_np).unsqueeze(0)            # (1,H,W)
    valid = torch.from_numpy(valid_np.astype(np.float32)).unsqueeze(0)  # (1,H,W)

    # RGB: bilinear; depth & valid: nearest (preserve exact values / mask)
    rgb   = TF.resize(rgb,   [518, 518], interpolation=TF.InterpolationMode.BILINEAR, antialias=True)
    depth = TF.resize(depth, [518, 518], interpolation=TF.InterpolationMode.NEAREST)
    valid = TF.resize(valid, [518, 518], interpolation=TF.InterpolationMode.NEAREST)

    return rgb, depth, valid.bool()


def _hypersim_distance2depth(distance, H, W, cam_row):
    """Euclidean distance → planar Z-depth using per-scene intrinsics."""
    M_cam_T_hcam = np.array([[1., 0., 0.], [0., -1., 0.], [0., 0., -1.]])
    M_hcam_T_huv = np.array([
        [cam_row["M_cam_from_uv_00"], 0.0, cam_row["M_cam_from_uv_02"]],
        [0.0, cam_row["M_cam_from_uv_11"], cam_row["M_cam_from_uv_12"]],
        [0.0, 0.0, -1.0]
    ])
    M_huv_T_uv = np.array([
        [1./(W/2.), 0., -1.],
        [0., -1./(H/2.), 1.],
        [0., 0., 1.]
    ])
    K_inv = M_cam_T_hcam @ M_hcam_T_huv @ M_huv_T_uv
    u = np.linspace(0.5, W-0.5, W, dtype=np.float32)
    v = np.linspace(0.5, H-0.5, H, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    uv1 = np.stack([uu.ravel(), vv.ravel(), np.ones(H*W, dtype=np.float32)], axis=0)
    rays = (K_inv @ uv1).reshape(3, H, W)
    ray_norm = np.linalg.norm(rays, axis=0)
    return (distance / ray_norm).astype(np.float32)


class HypersimDataset(Dataset):
    # invalid scenes per OMNI-DC filter (non-pinhole or shifted principal point)
    _FOCAL_MEAN = 0.5773502886169104
    _FOCAL_TOL  = 0.01
    _SHIFT_MEAN = -1.0
    _SHIFT_TOL  = 0.01

    def __init__(self, root_dir, augment=True):
        self.augment = augment
        self.root_dir = Path(root_dir)

        # load per-scene intrinsics
        cam_csv = Path(os.environ.get(_HYPERSIM_CAM_CSV_ENV, self.root_dir / 'metadata_camera_parameters.csv'))
        if not cam_csv.exists():
            raise FileNotFoundError(
                f'Hypersim camera metadata not found: {cam_csv}. '
                f'Set {_HYPERSIM_CAM_CSV_ENV}=/path/to/metadata_camera_parameters.csv '
                f'or place it under {self.root_dir}.'
            )
        df_cam = pd.read_csv(cam_csv, index_col='scene_name')
        inv_focal = set(df_cam[abs(df_cam['M_cam_from_uv_00'] - self._FOCAL_MEAN) > self._FOCAL_TOL].index)
        inv_shift = set(df_cam[abs(df_cam['M_cam_from_uv_22'] - self._SHIFT_MEAN) > self._SHIFT_TOL].index)
        invalid_scenes = inv_focal | inv_shift
        self._cam_params = df_cam  # keep for __getitem__

        self.samples = []
        for scene in sorted(self.root_dir.iterdir()):
            if scene.name in invalid_scenes:
                continue
            if scene.name not in df_cam.index:
                continue
            images_dir = scene / 'images'
            for preview in sorted(images_dir.glob('scene_cam_*_final_preview')):
                cam_id = preview.name.replace('_final_preview', '')
                geo = images_dir / f'{cam_id}_geometry_hdf5'
                if not geo.exists():
                    continue
                for rgb_f in sorted(preview.glob('frame.*.tonemap.jpg')):
                    fid   = rgb_f.stem.split('.')[1]
                    dep_f = geo / f'frame.{fid}.depth_meters.hdf5'
                    if dep_f.exists():
                        self.samples.append((str(rgb_f), str(dep_f), scene.name))
        print(f'[Hypersim]  {len(self.samples)} samples ({len(invalid_scenes)} invalid scenes filtered)')

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        rgb_path, dep_path, scene_name = self.samples[idx]
        rgb = np.array(Image.open(rgb_path).convert('RGB')).astype(np.float32) / 255.0
        with h5py.File(dep_path, 'r') as f:
            distance = f['dataset'][:].astype(np.float32)
        H, W = distance.shape
        cam_row = self._cam_params.loc[scene_name]
        depth_raw = _hypersim_distance2depth(distance, H, W, cam_row)
        # invalid Euclidean (inf/nan) → also invalid planar
        depth_raw[~np.isfinite(distance)] = 0.0
        depth, valid = clean_depth(depth_raw, 0.1, 50.0)
        rgb_t, dep_t, valid_t = to_tensor_pair(rgb, depth, valid)
        if self.augment:
            rgb_t, dep_t, valid_t = augment(rgb_t, dep_t, valid_t)
        rgb_np = rgb_t.permute(1, 2, 0).numpy()
        fin = np.isfinite(depth_raw)
        return {
            "rgb": rgb_t, "depth": dep_t, "valid_mask": valid_t, "rgb_np": rgb_np,
            "dataset_name": "hypersim", "rgb_path": rgb_path, "depth_path": dep_path,
            "raw_depth_min": float(depth_raw[fin].min()) if fin.any() else 0.0,
            "raw_depth_max": float(depth_raw[fin].max()) if fin.any() else 0.0,
            "loaded_depth_min": float(dep_t[dep_t > 0].min()) if (dep_t > 0).any() else 0.0,
            "loaded_depth_max": float(dep_t.max()),
            "valid_ratio": float(valid_t.float().mean()),
        }


class VKITTI2Dataset(Dataset):
    def __init__(self, root_dir, augment=True):
        self.augment = augment
        self.samples = []
        for scene in ['Scene01', 'Scene02', 'Scene06', 'Scene18', 'Scene20']:
            for variant in ['clone', 'fog', 'morning', 'overcast', 'rain', 'sunset']:
                rgb_d = Path(root_dir) / scene / variant / 'frames' / 'rgb'   / 'Camera_0'
                dep_d = Path(root_dir) / scene / variant / 'frames' / 'depth' / 'Camera_0'
                if not rgb_d.exists(): continue
                for rgb_f in sorted(rgb_d.glob('rgb_*.jpg')):
                    fid   = rgb_f.stem.replace('rgb_', '')
                    dep_f = dep_d / f'depth_{fid}.png'
                    if dep_f.exists():
                        self.samples.append((str(rgb_f), str(dep_f)))
        print(f'[VKITTI2]   {len(self.samples)} samples')

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        rgb_path, dep_path = self.samples[idx]
        rgb = np.array(Image.open(rgb_path).convert('RGB')).astype(np.float32) / 255.0
        raw = cv2.imread(dep_path, cv2.IMREAD_UNCHANGED)
        invalid_raw = (raw <= 0) | (raw >= 65535)
        depth_raw = raw.astype(np.float32) / 100.0  # cm → m
        depth, valid = clean_depth(depth_raw, 0.1, 250.0, invalid_raw_mask=invalid_raw)
        rgb_t, dep_t, valid_t = to_tensor_pair(rgb, depth, valid)
        if self.augment:
            rgb_t, dep_t, valid_t = augment(rgb_t, dep_t, valid_t)
        rgb_np = rgb_t.permute(1, 2, 0).numpy()
        return {
            "rgb": rgb_t, "depth": dep_t, "valid_mask": valid_t, "rgb_np": rgb_np,
            "dataset_name": "vkitti2", "rgb_path": rgb_path, "depth_path": dep_path,
            "raw_depth_min": float(depth_raw[~invalid_raw].min()) if (~invalid_raw).any() else 0.0,
            "raw_depth_max": float(depth_raw[~invalid_raw].max()) if (~invalid_raw).any() else 0.0,
            "loaded_depth_min": float(dep_t[dep_t > 0].min()) if (dep_t > 0).any() else 0.0,
            "loaded_depth_max": float(dep_t.max()),
            "valid_ratio": float(valid_t.float().mean()),
        }


class TartanAirDataset(Dataset):
    def __init__(self, root_dir, augment=True):
        self.augment = augment
        self.samples = []
        for env in sorted(Path(root_dir).iterdir()):
            env_sub = env / env.name
            if not env_sub.exists(): continue
            for diff in ['Easy', 'Hard']:
                for traj in sorted((env_sub / diff).iterdir() if (env_sub / diff).exists() else []):
                    if not traj.name.startswith('P'): continue
                    for rgb_f in sorted((traj / 'image_left').glob('*_left.png')):
                        fid   = rgb_f.stem.split('_')[0]
                        dep_f = traj / 'depth_left' / f'{fid}_left_depth.npy'
                        if dep_f.exists():
                            self.samples.append((str(rgb_f), str(dep_f)))
        print(f'[TartanAir] {len(self.samples)} samples')

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        rgb_path, dep_path = self.samples[idx]
        rgb = np.array(Image.open(rgb_path).convert('RGB')).astype(np.float32) / 255.0
        depth_raw = np.load(dep_path).astype(np.float32)
        # TartanAir: depth_left.npy is z-depth in meters; sky/inf objects > 100
        invalid_raw = depth_raw > 100.0
        depth, valid = clean_depth(depth_raw, 0.1, 100.0, invalid_raw_mask=invalid_raw)
        rgb_t, dep_t, valid_t = to_tensor_pair(rgb, depth, valid)
        if self.augment:
            rgb_t, dep_t, valid_t = augment(rgb_t, dep_t, valid_t)
        rgb_np = rgb_t.permute(1, 2, 0).numpy()
        return {
            "rgb": rgb_t, "depth": dep_t, "valid_mask": valid_t, "rgb_np": rgb_np,
            "dataset_name": "tartanair", "rgb_path": rgb_path, "depth_path": dep_path,
            "raw_depth_min": float(depth_raw.min()),
            "raw_depth_max": float(depth_raw.max()),
            "loaded_depth_min": float(dep_t[dep_t > 0].min()) if (dep_t > 0).any() else 0.0,
            "loaded_depth_max": float(dep_t.max()),
            "valid_ratio": float(valid_t.float().mean()),
        }


# ---------------------------------------------------------------------------
# Sparse depth simulation
# ---------------------------------------------------------------------------

def sample_sparse_random(depth, valid_mask=None, n=None):
    """Random point sampling: 500–2000 points from valid_mask pixels only."""
    _, H, W = depth.shape
    if valid_mask is not None:
        valid_flat = valid_mask.reshape(-1).nonzero(as_tuple=False).squeeze(1)
    else:
        valid_flat = (depth > 0).reshape(-1).nonzero(as_tuple=False).squeeze(1)
    if valid_flat.numel() == 0:
        return torch.zeros_like(depth)
    if n is None:
        n = random.randint(500, 2000)
    n = min(n, valid_flat.numel())
    idx = valid_flat[torch.randperm(valid_flat.numel(), device=depth.device)[:n]]
    mask = torch.zeros(H * W, dtype=depth.dtype, device=depth.device)
    mask[idx] = 1.0
    return depth * mask.view(1, H, W)


def sample_sparse_lidar(depth):
    """LiDAR scan-line pattern: 8–64 lines, random pitch/yaw range."""
    _, H, W = depth.shape
    focal = float(H)
    cx, cy = W / 2.0, H / 2.0

    num_lines = random.randint(8, 64)
    num_horiz = random.randint(400, 1000)

    pitch = np.linspace(np.random.uniform(-0.20, -0.15),
                        np.random.uniform(0.25, 0.30), num_lines)
    yaw = np.linspace(-np.pi / 2.1, np.pi / 2.1, num_horiz)

    pg, yg = np.meshgrid(pitch, yaw)
    y3 = np.sin(pg)
    x3 = np.cos(pg) * np.sin(yg)
    z3 = np.sqrt(np.clip(1.0 - x3**2 - y3**2, 0.0, 1.0))

    u = np.round(focal * x3 / (z3 + 1e-8) + cx).astype(int).ravel()
    v = np.round(focal * y3 / (z3 + 1e-8) + cy).astype(int).ravel()

    valid = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v = u[valid], v[valid]

    mask = torch.zeros(H, W, dtype=depth.dtype)
    mask[v, u] = 1.0
    result = depth * mask.unsqueeze(0)
    if (result > 0).sum() < 20:
        return sample_sparse_random(depth)
    return result


def sample_sparse_sift(depth, rgb_np):
    """SfM-like pattern via SIFT keypoints with random dropout."""
    _, H, W = depth.shape
    gray = cv2.cvtColor((rgb_np * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    try:
        detector = cv2.SIFT_create()
    except AttributeError:
        detector = cv2.xfeatures2d.SIFT_create()
    kps = detector.detect(gray)
    if len(kps) < 20:
        return sample_sparse_random(depth, n=1000)

    mask = torch.zeros(H, W, dtype=depth.dtype)
    for kp in kps:
        u, v = round(kp.pt[0]), round(kp.pt[1])
        if 0 <= u < W and 0 <= v < H:
            mask[v, u] = 1.0

    # random dropout [0%, 70%]
    keep = random.uniform(0.3, 1.0)
    mask = mask * torch.bernoulli(torch.full_like(mask, keep))
    return depth * mask.unsqueeze(0)


def sample_sparse_hole(depth, valid_mask=None):
    """
    Hole sampling: dense input with rectangular missing regions.
    Invalid pixels (valid_mask=False) stay 0 regardless of holes.
    """
    _, H, W = depth.shape
    mask = torch.ones_like(depth)
    for _ in range(random.randint(1, 4)):
        hh = random.randint(H // 10, H * 4 // 10)
        hw = random.randint(W // 10, W * 4 // 10)
        i  = random.randint(0, H - hh)
        j  = random.randint(0, W - hw)
        mask[:, i:i+hh, j:j+hw] = 0
    result = depth * mask
    # ensure invalid pixels never re-enter as valid
    if valid_mask is not None:
        result = result * valid_mask.float()
    return result


def ensure_sparse_anchors(depth, valid_mask, sparse, min_anchors=_MIN_SPARSE_ANCHORS):
    """Fallback to random valid-mask sampling when a sparse simulator produces too few anchors."""
    sparse_valid_count = int((sparse > 0).sum().item())
    if sparse_valid_count >= min_anchors:
        return sparse, sparse_valid_count, False

    valid_count = int(valid_mask.sum().item())
    if valid_count < min_anchors:
        return sparse, sparse_valid_count, False

    fallback_n = min(1000, valid_count)
    sparse = sample_sparse_random(depth, valid_mask, n=fallback_n)
    sparse_valid_count = int((sparse > 0).sum().item())
    return sparse, sparse_valid_count, True


# ---------------------------------------------------------------------------
# Mixed training dataset  (maintains exact ratio via WeightedRandomSampler)
# ---------------------------------------------------------------------------

# class TrainDataset(Dataset):
#     """
#     Wraps three datasets and applies sparse depth simulation.
#     Use with a WeightedRandomSampler in the DataLoader to achieve the
#     desired 60K:10K:15K effective ratio regardless of actual dataset sizes.
#     """
#     def __init__(self, hypersim, vkitti2, tartanair):
#         self.datasets = [hypersim, vkitti2, tartanair]
#         self.offsets  = [0]
#         for d in self.datasets:
#             self.offsets.append(self.offsets[-1] + len(d))

#     def __len__(self):
#         return self.offsets[-1]

#     def __getitem__(self, idx):
#         # Route to correct sub-dataset
#         ds_idx = 0
#         for k in range(1, len(self.offsets)):
#             if idx < self.offsets[k]:
#                 ds_idx = k - 1
#                 break
#         local_idx = idx - self.offsets[ds_idx]
#         rgb, depth, rgb_np = self.datasets[ds_idx][local_idx]

#         # Sparse depth simulation: 5 patterns matching paper Table 1 test scenarios
#         # random(25%) | hole(25%) | lidar(20%) | sift(15%) | hole-as-range(15%)
#         r = random.random()
#         if r < 0.25:
#             sparse = sample_sparse_random(depth)
#         elif r < 0.50:
#             sparse = sample_sparse_hole(depth)
#         elif r < 0.70:
#             sparse = sample_sparse_lidar(depth)
#         elif r < 0.85:
#             sparse = sample_sparse_sift(depth, rgb_np)
#         else:
#             sparse = sample_sparse_hole(depth)

#         # ImageNet normalisation for RGB
#         rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD

#         return {'rgb': rgb, 'depth': depth, 'sparse_depth': sparse}


class TrainDataset(Dataset):
    """
    Wraps three datasets and applies sparse depth simulation.

    Paper reproduction mode:
        Any2Full training uses two sparse-depth sampling strategies:
        1) Random Sampling
        2) Hole Sampling

    For each sample, randomly select one of the two strategies.
    Do not mix LiDAR/SIFT/range patterns during strict reproduction training.
    Those patterns can be used later for ablation/generalization experiments.
    """
    def __init__(self, hypersim, vkitti2, tartanair):
        self.datasets = [hypersim, vkitti2, tartanair]
        self.offsets = [0]
        for d in self.datasets:
            self.offsets.append(self.offsets[-1] + len(d))

    def __len__(self):
        return self.offsets[-1]

    def _resolve_index(self, idx):
        ds_idx = 0
        for k in range(1, len(self.offsets)):
            if idx < self.offsets[k]:
                ds_idx = k - 1
                break
        return ds_idx, idx - self.offsets[ds_idx]

    def __getitem__(self, idx):
        ds_idx, local_idx = self._resolve_index(idx)
        sample_retry_count = 0
        for attempt in range(_SAMPLE_RETRIES + 1):
            sample = self.datasets[ds_idx][local_idx]
            if int(sample["valid_mask"].sum().item()) >= _MIN_SPARSE_ANCHORS:
                sample_retry_count = attempt
                break
            sample_retry_count = attempt
            local_idx = random.randrange(len(self.datasets[ds_idx]))

        rgb        = sample["rgb"]
        depth      = sample["depth"]
        valid_mask = sample["valid_mask"]
        rgb_np     = sample["rgb_np"]

        # Strict Any2Full paper reproduction: 50% random / 50% hole.
        # The fallback only handles degenerate crops/simulators; it keeps the
        # batch trainable instead of letting one bad image skip all DDP ranks.
        if random.random() < 0.5:
            sparse = sample_sparse_random(depth, valid_mask)
            sparse_pattern = 0  # random
        else:
            sparse = sample_sparse_hole(depth, valid_mask)
            sparse_pattern = 1  # hole

        sparse, sparse_valid_count, sparse_fallback = ensure_sparse_anchors(
            depth, valid_mask, sparse,
        )
        if sparse_fallback:
            sparse_pattern = 2  # random fallback after a degenerate simulator/crop
        rgb_norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD

        return {
            "rgb":               rgb_norm,
            "depth":             depth,
            "sparse_depth":      sparse,
            "valid_mask":        valid_mask,
            "dataset_id":        ds_idx,
            "dataset_name":      sample["dataset_name"],
            "sparse_pattern":    sparse_pattern,
            "depth_max":         sample["loaded_depth_max"],
            "valid_ratio":       sample["valid_ratio"],
            "sparse_valid_count": sparse_valid_count,
            "sparse_fallback":    sparse_fallback,
            "sample_retry_count": sample_retry_count,
            "rgb_path":          sample["rgb_path"],
            "depth_path":        sample["depth_path"],
        }


class BalancedDistributedSampler(Sampler):
    """
    Draws the paper training mix once per global epoch, then shards it by rank.
    For Any2Full this means 60K Hypersim + 10K VKITTI2 + 15K TartanAir globally.
    """
    def __init__(self, dataset, target_counts, num_replicas=1, rank=0, seed=42):
        self.dataset = dataset
        self.target_counts = list(target_counts)
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        self.global_num_samples = int(sum(self.target_counts))
        self.num_samples = (self.global_num_samples + num_replicas - 1) // num_replicas
        self.total_size = self.num_samples * num_replicas

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        indices = []

        for ds_idx, target_count in enumerate(self.target_counts):
            start = self.dataset.offsets[ds_idx]
            actual_count = len(self.dataset.datasets[ds_idx])
            if target_count <= actual_count:
                local = torch.randperm(actual_count, generator=generator)[:target_count]
            else:
                local = torch.randint(actual_count, (target_count,), generator=generator)
            indices.append(local + start)

        indices = torch.cat(indices)
        indices = indices[torch.randperm(indices.numel(), generator=generator)]
        if indices.numel() < self.total_size:
            pad = indices[torch.randint(indices.numel(), (self.total_size - indices.numel(),), generator=generator)]
            indices = torch.cat([indices, pad])

        indices = indices[self.rank:self.total_size:self.num_replicas]
        return iter(indices.tolist())


def build_balanced_distributed_sampler(dataset, target_counts, num_replicas=1, rank=0, seed=42):
    return BalancedDistributedSampler(dataset, target_counts, num_replicas, rank, seed)
