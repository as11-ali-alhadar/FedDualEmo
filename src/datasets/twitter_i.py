# src/datasets/twitter_i.py
"""Twitter-I dataset loader (binary emotion)."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from PIL import Image
from torch.utils.data import Dataset


class TwitterIDataset(Dataset):
    """Twitter-I binary emotion dataset.

    Expects:
        data_dir/
            positive/
            negative/
    """

    CLASSES = ["positive", "negative"]

    def __init__(self, data_dir: str | Path, transform: Callable | None = None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []
        for idx, cls_name in enumerate(self.CLASSES):
            cls_dir = self.data_dir / cls_name
            if not cls_dir.exists():
                continue
            for img_path in cls_dir.iterdir():
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    self.samples.append((img_path, idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Image.Image, int]:
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label
