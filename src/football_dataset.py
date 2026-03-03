"""
football_dataset.py
===================
PyTorch Dataset for the custom football triplet dataset.

Expects the layout produced by scripts/build_triplets.py:
    data/football_clips/triplets/<clip>/<idx>/{t0.png, t_mid.png, t1.png}
    data/football_clips/manifest.json
    data/football_clips/train.txt
    data/football_clips/val.txt

Also supports loading directly from frames/ directory without
pre-built triplets (on-the-fly triplet sampling).
"""
from __future__ import annotations
import json
import random
from pathlib import Path
from typing import Literal, Optional, Callable

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _load_png(path: str | Path) -> np.ndarray:
    """Load PNG → float32 RGB [0, 1] HWC."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0


def _to_tensor(img: np.ndarray) -> Tensor:
    """HWC float32 → CHW float32 Tensor."""
    return torch.from_numpy(img.transpose(2, 0, 1))


# ─────────────────────────────────────────────────────────────
# Augmentation helpers
# ─────────────────────────────────────────────────────────────

def _random_crop(imgs: list[Tensor], size: tuple[int, int]) -> list[Tensor]:
    """Apply identical random crop to all tensors in list."""
    _, h, w = imgs[0].shape
    ch, cw = size
    if h < ch or w < cw:
        imgs = [TF.resize(img, [max(h, ch), max(w, cw)]) for img in imgs]
        _, h, w = imgs[0].shape
    top  = random.randint(0, h - ch)
    left = random.randint(0, w - cw)
    return [img[:, top:top+ch, left:left+cw] for img in imgs]


def _random_hflip(imgs: list[Tensor]) -> list[Tensor]:
    if random.random() < 0.5:
        return [TF.hflip(img) for img in imgs]
    return imgs


def _time_reverse(t0: Tensor, mid: Tensor, t1: Tensor
                  ) -> tuple[Tensor, Tensor, Tensor]:
    """Randomly swap t0 and t1 (temporal direction augmentation)."""
    if random.random() < 0.5:
        return t1, mid, t0
    return t0, mid, t1


def _color_jitter(imgs: list[Tensor],
                  brightness: float = 0.1,
                  contrast:   float = 0.1,
                  saturation: float = 0.05) -> list[Tensor]:
    """Apply same colour jitter to all frames (temporal consistency)."""
    b = 1.0 + random.uniform(-brightness, brightness)
    c = 1.0 + random.uniform(-contrast,   contrast)
    s = 1.0 + random.uniform(-saturation, saturation)
    out = []
    for img in imgs:
        img = TF.adjust_brightness(img, b)
        img = TF.adjust_contrast(img, c)
        img = TF.adjust_saturation(img, s)
        out.append(img)
    return out


# ─────────────────────────────────────────────────────────────
# Main Dataset class
# ─────────────────────────────────────────────────────────────

class FootballTripletDataset(Dataset):
    """
    Football frame-interpolation dataset.

    Parameters
    ----------
    data_root : str | Path
        Path to data/football_clips/.
    split : 'train' | 'val' | 'all'
        Which split to load (from train.txt / val.txt).
    crop_size : (int, int)
        (height, width) of random crop. None = no crop.
    flip : bool
        Random horizontal flip augmentation.
    time_reverse : bool
        Randomly swap t0 and t1.
    color_jitter : bool
        Apply subtle colour jitter.
    transform : callable, optional
        Extra transform applied to each tensor after all augments.
    max_samples : int, optional
        Cap dataset size (useful for quick tests).
    on_the_fly : bool
        If True, build triplets on-the-fly from frames/ dir
        instead of using pre-built triplets/ dir.
    stride : int
        On-the-fly mode: frames apart for t0 → t_mid → t1.
    """

    def __init__(
        self,
        data_root:    str | Path,
        split:        Literal["train", "val", "all"] = "train",
        crop_size:    Optional[tuple[int, int]] = (256, 256),
        flip:         bool = True,
        time_reverse: bool = True,
        color_jitter: bool = True,
        transform:    Optional[Callable] = None,
        max_samples:  Optional[int] = None,
        on_the_fly:   bool = False,
        stride:       int = 2,
    ):
        super().__init__()
        self.data_root    = Path(data_root)
        self.split        = split
        self.crop_size    = crop_size
        self.do_flip      = flip
        self.do_reverse   = time_reverse and (split == "train")
        self.do_jitter    = color_jitter and (split == "train")
        self.transform    = transform
        self.on_the_fly   = on_the_fly
        self.stride       = stride

        self.triplets: list[dict] = []
        self._build_index(max_samples)

    # ── Index construction ────────────────────────────────────

    def _build_index(self, max_samples: Optional[int]) -> None:
        if self.on_the_fly:
            self._build_on_the_fly_index()
        else:
            self._build_manifest_index()

        if max_samples and len(self.triplets) > max_samples:
            random.shuffle(self.triplets)
            self.triplets = self.triplets[:max_samples]

        if not self.triplets:
            raise RuntimeError(
                f"No triplets found for split='{self.split}' in {self.data_root}.\n"
                "Run: python scripts/build_triplets.py"
            )

    def _build_manifest_index(self) -> None:
        """Load from manifest.json / train.txt / val.txt."""
        manifest_path = self.data_root / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"manifest.json not found: {manifest_path}\n"
                "Run: python scripts/build_triplets.py"
            )
        with open(manifest_path) as f:
            manifest = json.load(f)

        splits_to_load = ["train", "val"] if self.split == "all" else [self.split]
        for s in splits_to_load:
            self.triplets.extend(manifest.get(s, []))

    def _build_on_the_fly_index(self) -> None:
        """Enumerate triplets directly from frames/ directory."""
        frames_dir = self.data_root / "frames"
        if not frames_dir.exists():
            raise FileNotFoundError(
                f"frames/ directory not found: {frames_dir}\n"
                "Run: scripts/extract_frames.sh"
            )

        all_clips  = sorted([d for d in frames_dir.iterdir() if d.is_dir()])
        n_val      = max(1, int(len(all_clips) * 0.15))
        val_clips  = {c.name for c in all_clips[:n_val]}
        trn_clips  = {c.name for c in all_clips[n_val:]}

        wanted = {"train": trn_clips, "val": val_clips,
                  "all": trn_clips | val_clips}[self.split]

        for clip_dir in all_clips:
            if clip_dir.name not in wanted:
                continue
            frames = sorted(clip_dir.glob("*.png"))
            for i in range(0, len(frames) - 2*self.stride):
                self.triplets.append({
                    "t0":    str(frames[i]),
                    "t_mid": str(frames[i + self.stride]),
                    "t1":    str(frames[i + 2*self.stride]),
                    "clip":  clip_dir.name,
                    "split": "train" if clip_dir.name in trn_clips else "val",
                })

    # ── Dataset protocol ──────────────────────────────────────

    def __len__(self) -> int:
        return len(self.triplets)

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        entry = self.triplets[idx]

        t0  = _to_tensor(_load_png(entry["t0"]))
        mid = _to_tensor(_load_png(entry["t_mid"]))
        t1  = _to_tensor(_load_png(entry["t1"]))

        # ── Augmentations ──────────────────────────────────────
        if self.do_jitter:
            t0, mid, t1 = _color_jitter([t0, mid, t1])

        if self.crop_size:
            t0, mid, t1 = _random_crop([t0, mid, t1], self.crop_size)

        if self.do_flip:
            t0, mid, t1 = _random_hflip([t0, mid, t1])

        if self.do_reverse:
            t0, mid, t1 = _time_reverse(t0, mid, t1)

        if self.transform:
            t0  = self.transform(t0)
            mid = self.transform(mid)
            t1  = self.transform(t1)

        return {
            "t0":   t0.clamp(0.0, 1.0),
            "gt":   mid.clamp(0.0, 1.0),
            "t1":   t1.clamp(0.0, 1.0),
            "clip": entry.get("clip", ""),
        }

    # ── Utilities ─────────────────────────────────────────────

    def clip_names(self) -> list[str]:
        """Unique clip names in this split."""
        return sorted({t["clip"] for t in self.triplets})

    def stats(self) -> dict:
        """Quick statistics about the dataset."""
        clips = self.clip_names()
        return {
            "split":       self.split,
            "n_triplets":  len(self.triplets),
            "n_clips":     len(clips),
            "crop_size":   self.crop_size,
            "augment":     {
                "flip":         self.do_flip,
                "time_reverse": self.do_reverse,
                "color_jitter": self.do_jitter,
            },
        }

    def __repr__(self) -> str:
        s = self.stats()
        return (
            f"FootballTripletDataset("
            f"split={s['split']}, "
            f"triplets={s['n_triplets']:,}, "
            f"clips={s['n_clips']}, "
            f"crop={s['crop_size']})"
        )
