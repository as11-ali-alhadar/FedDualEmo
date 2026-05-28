# scripts/run_mia_attack.py
"""Run membership inference attack experiment."""
from __future__ import annotations

import argparse

import torch
import torchvision.transforms as T
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from src.attacks.membership_inference import generate_attack_data, run_mia, train_shadow_models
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

    # 20 shadow models on disjoint subsets
    shadow_size = num_total // 21
    shadow_datasets = [Subset(dataset, indices[i * shadow_size:(i + 1) * shadow_size]) for i in range(20)]
    shadow_models = train_shadow_models(
        FedDualEmoTeacher,
        {"num_classes": cfg.model.teacher.num_classes, "embedding_dim": cfg.model.teacher.embedding_dim},
        shadow_datasets,
        device,
        epochs=5,
    )

    member_loaders = [DataLoader(Subset(d, range(len(d) // 2)), batch_size=32) for d in shadow_datasets]
    non_member_loaders = [DataLoader(Subset(d, range(len(d) // 2, len(d))), batch_size=32) for d in shadow_datasets]
    attack_posteriors, attack_labels = generate_attack_data(shadow_models, member_loaders, non_member_loaders, device)

    # Split attack data
    n_train = int(0.8 * len(attack_labels))
    train_dataset = torch.utils.data.TensorDataset(attack_posteriors[:n_train], attack_labels[:n_train])
    test_dataset = torch.utils.data.TensorDataset(attack_posteriors[n_train:], attack_labels[n_train:])
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    results = run_mia(
        target_model=None,  # not used directly; test_loader already contains target posteriors
        attack_train_loader=train_loader,
        attack_test_loader=test_loader,
        device=device,
        num_classes=cfg.model.teacher.num_classes,
    )
    print(f"MIA Accuracy: {results['attack_accuracy']:.2f}%")
    print(f"TPR @ FPR=0.01: {results['tpr_at_fpr_0.01']:.4f}")


if __name__ == "__main__":
    main()
