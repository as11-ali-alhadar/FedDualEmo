# scripts/run_inversion_attack.py
"""Run gradient inversion attack experiment."""
from __future__ import annotations

import argparse

import torch
import torchvision.transforms as T
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from src.attacks.gradient_inversion import gradient_inversion_attack
from src.datasets.fi import FIDataset
from src.models.feddualemo import FedDualEmoTeacher
from src.utils.logging import setup_logger
from src.utils.seeds import set_seed


def get_transforms() -> T.Compose:
    return T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/feddualemo.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpus", type=str, default="0")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    set_seed(args.seed)
    setup_logger(level=cfg.logging.level)

    device = torch.device(f"cuda:{args.gpus}" if torch.cuda.is_available() else "cpu")
    dataset = FIDataset(cfg.data.data_dir, transform=get_transforms())
    num_total = len(dataset)
    indices = torch.randperm(num_total, generator=torch.Generator().manual_seed(args.seed)).tolist()
    test_dataset = Subset(dataset, indices[int(0.85 * num_total):])
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True)

    model = FedDualEmoTeacher(num_classes=cfg.model.teacher.num_classes, embedding_dim=cfg.model.teacher.embedding_dim)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device)

    images, labels = next(iter(test_loader))
    images = images.to(device)
    labels = labels.to(device)

    model.zero_grad()
    logits, _ = model(images)
    loss = torch.nn.functional.cross_entropy(logits, labels)
    loss.backward()

    original_gradient = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    reconstructed, pred_label = gradient_inversion_attack(
        model, original_gradient, images.shape, device, steps=1000, lr=0.1
    )

    print(f"True label: {labels.item()}, Predicted label: {pred_label.item()}")


if __name__ == "__main__":
    main()
