# scripts/train_baseline.py
"""Train any FL baseline from a config file."""
from __future__ import annotations

import argparse

import torch
import torchvision.transforms as T
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from src.datasets.federated_partition import dirichlet_partition, iid_partition
from src.datasets.fi import FIDataset
from src.evaluation.classification import evaluate_classification
from src.federated.client import FederatedClient
from src.federated.fedavg import FedAvgServer
from src.federated.fedprox import FedProxServer
from src.losses.joint import JointLoss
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
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpus", type=str, default="0")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    set_seed(args.seed)
    setup_logger(level=cfg.logging.level)

    device = torch.device(f"cuda:{args.gpus}" if torch.cuda.is_available() else "cpu")

    dataset = FIDataset(cfg.data.data_dir, transform=get_transforms())
    labels = torch.tensor([lbl for _, lbl in dataset]).numpy()
    num_total = len(dataset)
    indices = torch.randperm(num_total, generator=torch.Generator().manual_seed(args.seed)).tolist()
    train_end = int(0.80 * num_total)
    val_end = int(0.85 * num_total)
    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]

    train_labels = labels[train_indices]
    if cfg.training.partition == "dirichlet":
        partitions = dirichlet_partition(train_labels, cfg.training.num_clients, alpha=cfg.training.dirichlet_alpha, seed=args.seed)
    else:
        partitions = iid_partition(len(train_indices), cfg.training.num_clients, seed=args.seed)

    client_datasets = [Subset(dataset, [train_indices[i] for i in part]) for part in partitions]
    val_dataset = Subset(dataset, val_indices)
    test_dataset = Subset(dataset, test_indices)

    val_loader = DataLoader(val_dataset, batch_size=cfg.training.batch_size, shuffle=False, num_workers=cfg.data.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=cfg.training.batch_size, shuffle=False, num_workers=cfg.data.num_workers)

    model = FedDualEmoTeacher(num_classes=cfg.model.num_classes, embedding_dim=cfg.model.embedding_dim)

    if cfg.name == "fedprox":
        server = FedProxServer(model, mu=cfg.get("mu", 0.01))
    else:
        server = FedAvgServer(model)

    loss_fn = JointLoss(
        num_classes=cfg.model.num_classes,
        embedding_dim=cfg.model.embedding_dim,
        lambda_cls=cfg.loss.lambda_cls,
        lambda_prox=cfg.loss.lambda_prox,
        lambda_trip=cfg.loss.lambda_trip,
        proxy_temperature=cfg.loss.proxy_temperature,
        triplet_margin=cfg.loss.triplet_margin,
    )

    clients = [FederatedClient(cid, device) for cid in range(cfg.training.num_clients)]

    for round_idx in range(1, cfg.training.num_rounds + 1):
        global_state = server.get_global_state()
        updates = []
        for cid, client in enumerate(clients):
            delta, n = client.local_train(
                global_state, model, client_datasets[cid],
                cfg.training.local_epochs, cfg.training.batch_size,
                cfg.training.lr, cfg.training.weight_decay, loss_fn,
            )
            updates.append((delta, n))
        server.run_round(updates)

        if round_idx % 5 == 0:
            model.load_state_dict(server.get_global_state())
            model.eval()
            all_logits, all_labels = [], []
            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(device)
                    logits, _ = model(images)
                    all_logits.append(logits.cpu())
                    all_labels.append(labels)
            metrics = evaluate_classification(torch.cat(all_logits), torch.cat(all_labels), cfg.model.num_classes)
            print(f"Round {round_idx:03d} | Acc: {metrics['accuracy']:.2f}% | F1: {metrics['f1']:.2f}%")

    model.load_state_dict(server.get_global_state())
    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits, _ = model(images)
            all_logits.append(logits.cpu())
            all_labels.append(labels)
    metrics = evaluate_classification(torch.cat(all_logits), torch.cat(all_labels), cfg.model.num_classes)
    print(f"Baseline {cfg.name} final results (seed={args.seed}):")
    print(f"  Accuracy: {metrics['accuracy']:.1f}%")
    print(f"  F1:       {metrics['f1']:.1f}%")


if __name__ == "__main__":
    main()
