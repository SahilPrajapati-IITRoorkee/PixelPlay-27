from pathlib import Path

import torch
from torch.utils.data import Dataset

from metrics import load_rgb

CROP_SIZE = 96


class RestorationDataset(Dataset):
    """Dataset returning raw 3-channel RGB tensors (x_in, raw_rgb, target_or_id) in [0, 1]."""

    def __init__(self, paths, target_dir=None, train=False, crop_size=CROP_SIZE, seed=42):
        self.paths = [Path(p) for p in paths]
        self.target_dir = Path(target_dir) if target_dir is not None else None
        self.train = train
        self.crop_size = crop_size
        self.rng = torch.Generator().manual_seed(seed)

    def __len__(self):
        return len(self.paths)

    def _transform_pair(self, raw_rgb, target):
        # Horizontal flip only (no vertical flips, no 90-degree rotations)
        if torch.rand((), generator=self.rng).item() < 0.5:
            raw_rgb = torch.flip(raw_rgb, dims=[2])
            target = torch.flip(target, dims=[2])

        _, h, w = raw_rgb.shape
        if self.crop_size is not None and (h > self.crop_size or w > self.crop_size):
            top = int(torch.randint(0, h - self.crop_size + 1, (), generator=self.rng).item())
            left = int(torch.randint(0, w - self.crop_size + 1, (), generator=self.rng).item())
            raw_rgb = raw_rgb[:, top : top + self.crop_size, left : left + self.crop_size]
            target = target[:, top : top + self.crop_size, left : left + self.crop_size]

        return raw_rgb, target

    def __getitem__(self, index):
        path = self.paths[index]
        raw_rgb = load_rgb(path).to(torch.float32)

        if self.target_dir is None:
            return raw_rgb.clone(), raw_rgb, path.stem

        target = load_rgb(self.target_dir / path.name).to(torch.float32)
        if self.train:
            raw_rgb, target = self._transform_pair(raw_rgb, target)

        return raw_rgb.clone(), raw_rgb, target
