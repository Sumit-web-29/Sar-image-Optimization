"""
Dataset for the terrain-structured SAR-to-Optical dataset.

Expected directory layout (matching the uploaded screenshot):
    root/
      agri/
        s1/   ← SAR .tif / .png images
        s2/   ← Optical .tif / .png images  (same filenames)
      barrenland/
        s1/
        s2/
      grassland/
        s1/
        s2/
      urban/
        s1/
        s2/

Both s1 and s2 images are matched by filename.
"""

import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


TERRAIN_CLASSES = ["agri", "barrenland", "grassland", "urban"]
TERRAIN2IDX     = {t: i for i, t in enumerate(TERRAIN_CLASSES)}


class SAROpticalDataset(Dataset):
    """
    Paired SAR (s1) → Optical (s2) dataset.
    Supports multi-terrain loading with optional terrain-label output.

    Args:
        root         : dataset root directory
        terrains     : list of terrain names to include (None = all)
        split        : "train" | "val" | "test"
        val_frac     : fraction of each terrain used for val
        test_frac    : fraction of each terrain used for test
        image_size   : resize target (default 256)
        sar_channels : 1 (greyscale) or 3 (replicate to RGB)
        augment      : apply random flips / rotations during training
        seed         : reproducibility
    """
    def __init__(
        self,
        root: str,
        terrains=None,
        split: str = "train",
        val_frac: float = 0.10,
        test_frac: float = 0.10,
        image_size: int = 256,
        sar_channels: int = 1,
        augment: bool = True,
        seed: int = 42,
    ):
        self.root         = Path(root)
        self.split        = split
        self.image_size   = image_size
        self.sar_channels = sar_channels
        self.augment      = augment and (split == "train")

        terrains = terrains or TERRAIN_CLASSES
        self.samples = []   # list of (sar_path, opt_path, terrain_idx)

        rng = random.Random(seed)

        for terrain in terrains:
            s1_dir = self.root / terrain / "s1"
            s2_dir = self.root / terrain / "s2"
            if not s1_dir.exists():
                print(f"[WARNING] {s1_dir} not found, skipping.")
                continue

            exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
            fnames = sorted(
                f.name for f in s1_dir.iterdir()
                if f.suffix.lower() in exts
            )

            # Deterministic shuffle then split
            rng.shuffle(fnames)
            n      = len(fnames)
            n_test = max(1, int(n * test_frac))
            n_val  = max(1, int(n * val_frac))
            n_train = n - n_val - n_test

            if split == "train":
                chosen = fnames[:n_train]
            elif split == "val":
                chosen = fnames[n_train:n_train + n_val]
            else:   # test
                chosen = fnames[n_train + n_val:]

            tidx = TERRAIN2IDX[terrain]
            for fname in chosen:
                s1_path = s1_dir / fname
                # Try to find matching s2 file (same stem, any extension)
                stem = Path(fname).stem
                s2_path = None
                for ext in exts:
                    candidate = s2_dir / (stem + ext)
                    if candidate.exists():
                        s2_path = candidate
                        break
                if s2_path is None:
                    print(f"[WARNING] No s2 match for {s1_path}, skipping.")
                    continue
                self.samples.append((s1_path, s2_path, tidx))

        print(f"[{split.upper()}] {len(self.samples)} pairs across {terrains}")

        # ── Transforms ──────────────────────────────────────
        self.shared_resize = transforms.Resize((image_size, image_size),
                                                interpolation=transforms.InterpolationMode.BICUBIC)
        self.to_tensor = transforms.ToTensor()

        self.sar_norm = transforms.Normalize(mean=[0.5] * sar_channels,
                                              std=[0.5]  * sar_channels)
        self.opt_norm = transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                              std=[0.5, 0.5, 0.5])

    def __len__(self):
        return len(self.samples)

    def _load_sar(self, path: Path) -> torch.Tensor:
        img = Image.open(path)
        if self.sar_channels == 1:
            img = img.convert("L")
            t = self.to_tensor(self.shared_resize(img))   # (1, H, W)
        else:
            img = img.convert("RGB")
            t = self.to_tensor(self.shared_resize(img))   # (3, H, W)
        return self.sar_norm(t)

    def _load_optical(self, path: Path) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        t = self.to_tensor(self.shared_resize(img))        # (3, H, W)
        return self.opt_norm(t)

    def _augment(self, sar: torch.Tensor, opt: torch.Tensor):
        """Apply identical random flip/rotate to both images."""
        if random.random() > 0.5:
            sar = torch.flip(sar, dims=[-1])
            opt = torch.flip(opt, dims=[-1])
        if random.random() > 0.5:
            sar = torch.flip(sar, dims=[-2])
            opt = torch.flip(opt, dims=[-2])
        k = random.randint(0, 3)
        sar = torch.rot90(sar, k, dims=[-2, -1])
        opt = torch.rot90(opt, k, dims=[-2, -1])
        return sar, opt

    def __getitem__(self, idx):
        s1_path, s2_path, terrain_idx = self.samples[idx]
        sar = self._load_sar(s1_path)
        opt = self._load_optical(s2_path)
        if self.augment:
            sar, opt = self._augment(sar, opt)
        return {
            "sar":         sar,                             # (1 or 3, 256, 256)
            "optical":     opt,                             # (3, 256, 256)
            "terrain_idx": torch.tensor(terrain_idx),
            "terrain":     TERRAIN_CLASSES[terrain_idx],
            "s1_path":     str(s1_path),
            "s2_path":     str(s2_path),
        }


def build_dataloaders(root, image_size=256, batch_size=8,
                      num_workers=4, sar_channels=1,
                      val_frac=0.10, test_frac=0.10, seed=42):
    """Convenience factory — returns (train_dl, val_dl, test_dl)."""
    common = dict(root=root, image_size=image_size,
                  sar_channels=sar_channels,
                  val_frac=val_frac, test_frac=test_frac, seed=seed)

    train_ds = SAROpticalDataset(split="train", augment=True,  **common)
    val_ds   = SAROpticalDataset(split="val",   augment=False, **common)
    test_ds  = SAROpticalDataset(split="test",  augment=False, **common)

    train_dl = DataLoader(train_ds, batch_size=batch_size,
                          shuffle=True,  num_workers=num_workers, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size,
                          shuffle=False, num_workers=num_workers, pin_memory=True)
    test_dl  = DataLoader(test_ds,  batch_size=1,
                          shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_dl, val_dl, test_dl


if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else "./data"
    train_dl, val_dl, test_dl = build_dataloaders(root, batch_size=4)
    batch = next(iter(train_dl))
    print("SAR shape    :", batch["sar"].shape)
    print("Optical shape:", batch["optical"].shape)
    print("Terrains     :", batch["terrain"])
