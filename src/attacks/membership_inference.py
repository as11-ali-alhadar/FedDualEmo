# src/attacks/membership_inference.py
"""Shokri-style membership inference attack via shadow models."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, TensorDataset


class AttackMLP(nn.Module):
    """Binary classifier on output probability vectors."""

    def __init__(self, num_classes: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_classes, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def train_shadow_models(
    model_cls: type[nn.Module],
    model_kwargs: dict,
    datasets: list[Dataset],
    device: torch.device,
    epochs: int = 10,
    lr: float = 1e-3,
) -> list[nn.Module]:
    """Train a list of shadow models on disjoint subsets.

    Returns:
        List of trained shadow models.
    """
    shadows = []
    for dataset in datasets:
        shadow = model_cls(**model_kwargs)
        shadow.to(device)
        shadow.train()
        loader = DataLoader(dataset, batch_size=32, shuffle=True)
        optimizer = torch.optim.Adam(shadow.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        for _ in range(epochs):
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                logits, _ = shadow(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
        shadows.append(shadow)
    return shadows


def generate_attack_data(
    models: list[nn.Module],
    member_loaders: list[DataLoader],
    non_member_loaders: list[DataLoader],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate (posteriors, labels) for attack model training.

    Returns:
        posteriors of shape (N, C) and binary labels (1=member, 0=non-member).
    """
    all_posteriors = []
    all_labels = []

    for model, member_loader, non_member_loader in zip(models, member_loaders, non_member_loaders):
        model.eval()
        with torch.no_grad():
            for images, _ in member_loader:
                images = images.to(device)
                logits, _ = model(images)
                probs = torch.softmax(logits, dim=1)
                all_posteriors.append(probs.cpu())
                all_labels.append(torch.ones(probs.size(0)))

            for images, _ in non_member_loader:
                images = images.to(device)
                logits, _ = model(images)
                probs = torch.softmax(logits, dim=1)
                all_posteriors.append(probs.cpu())
                all_labels.append(torch.zeros(probs.size(0)))

    return torch.cat(all_posteriors), torch.cat(all_labels)


def run_mia(
    target_model: nn.Module,
    attack_train_loader: DataLoader,
    attack_test_loader: DataLoader,
    device: torch.device,
    num_classes: int,
    epochs: int = 20,
    lr: float = 1e-3,
) -> dict[str, float]:
    """Train attack model and evaluate against target.

    Returns:
        Dictionary with attack_accuracy and tpr_at_fpr_0.01.
    """
    attack_model = AttackMLP(num_classes).to(device)
    optimizer = torch.optim.Adam(attack_model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    attack_model.train()
    for _ in range(epochs):
        for posteriors, labels in attack_train_loader:
            posteriors, labels = posteriors.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = attack_model(posteriors)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

    attack_model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for posteriors, labels in attack_test_loader:
            posteriors = posteriors.to(device)
            logits = attack_model(posteriors)
            preds = torch.sigmoid(logits).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labels.numpy())

    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)

    acc = float((preds > 0.5).astype(np.float32).mean())

    # TPR @ FPR = 0.01
    thresholds = np.sort(preds)[::-1]
    tpr_at_fpr = 0.0
    for t in thresholds:
        tp = ((preds >= t) & (labels == 1)).sum()
        fp = ((preds >= t) & (labels == 0)).sum()
        tn = ((preds < t) & (labels == 0)).sum()
        fpr = fp / (fp + tn + 1e-12)
        if fpr <= 0.01:
            tpr = tp / (labels.sum() + 1e-12)
            tpr_at_fpr = float(tpr)
            break

    return {"attack_accuracy": acc * 100.0, "tpr_at_fpr_0.01": tpr_at_fpr}
