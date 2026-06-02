from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class KittiDCValDataset(Dataset):
    """KITTI Depth Completion val_selection_cropped dataset."""

    def __init__(
        self,
        root: str,
        depth_scale: float = 256.0,
        rgb_mean=(0.485, 0.456, 0.406),
        rgb_std=(0.229, 0.224, 0.225),
    ) -> None:
        self.root = Path(root)
        self.image_dir = self.root / "image"
        self.sparse_dir = self.root / "velodyne_raw"
        self.gt_dir = self.root / "groundtruth_depth"
        self.depth_scale = float(depth_scale)
        self.rgb_mean = torch.tensor(rgb_mean, dtype=torch.float32).view(3, 1, 1)
        self.rgb_std = torch.tensor(rgb_std, dtype=torch.float32).view(3, 1, 1)

        for directory in (self.image_dir, self.sparse_dir, self.gt_dir):
            if not directory.is_dir():
                raise FileNotFoundError(f"Missing KITTI DC directory: {directory}")

        self.samples = self._collect_samples()
        if not self.samples:
            raise RuntimeError(f"No KITTI DC samples found under {self.root}")

    def _collect_samples(self) -> List[Dict[str, Path]]:
        sparse_by_stem = {p.stem: p for p in self.sparse_dir.glob("*.png")}
        gt_by_stem = {p.stem: p for p in self.gt_dir.glob("*.png")}

        samples = []
        for image_path in sorted(self.image_dir.glob("*.png")):
            sparse_stem = image_path.stem.replace("_image_", "_velodyne_raw_", 1)
            gt_stem = image_path.stem.replace("_image_", "_groundtruth_depth_", 1)
            sparse_path = sparse_by_stem.get(sparse_stem)
            gt_path = gt_by_stem.get(gt_stem)
            if sparse_path is None or gt_path is None:
                continue
            samples.append(
                {
                    "rgb_path": image_path,
                    "dep_path": sparse_path,
                    "gt_path": gt_path,
                    "name": image_path.stem,
                }
            )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[index]
        rgb = self._load_rgb(sample["rgb_path"])
        sparse = self._load_depth(sample["dep_path"])
        gt = self._load_depth(sample["gt_path"])

        return {
            "rgb": rgb,
            "dep": sparse,
            "gt": gt,
            "name": sample["name"],
            "rgb_path": str(sample["rgb_path"]),
            "dep_path": str(sample["dep_path"]),
            "gt_path": str(sample["gt_path"]),
        }

    def _load_rgb(self, path: Path) -> torch.Tensor:
        image = Image.open(path).convert("RGB")
        tensor = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        tensor = tensor.reshape(image.height, image.width, 3).permute(2, 0, 1).float() / 255.0
        return (tensor - self.rgb_mean) / self.rgb_std

    def _load_depth(self, path: Path) -> torch.Tensor:
        image = Image.open(path)  # mode I = int32
        tensor = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.int32)
        return tensor.reshape(image.height, image.width).float().unsqueeze(0) / self.depth_scale
