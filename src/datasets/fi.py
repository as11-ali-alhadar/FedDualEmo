# src/datasets/fi.py
"""FI dataset loader for 8-class emotion classification."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from PIL import Image
from torch.utils.data import Dataset


class FIDataset(Dataset):
    """Flickr Images (FI) 8-class emotion dataset.

    Expects directory layout:
        data_dir/
            amusement/
            anger/
            awe/
            contentment/
            disgust/
            excitement/
            fear/
            sadness/

    Args:
        data_dir: root directory containing class subfolders.
        transform: torchvision transform callable.
    """

    CLASSES = ["amusement", "anger", "awe", "contentment", "disgust", "excitement", "fear", "sadness"]

    def __init__(self, data_dir: str | Path, transform: Callable | None = None):
        super().__init__()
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
