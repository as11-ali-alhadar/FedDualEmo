# src/evaluation/classification.py
"""Classification evaluation metrics."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def evaluate_classification(
    logits: torch.Tensor, labels: torch.Tensor, num_classes: int | None = None
) -> dict[str, float]:
    """Compute classification metrics.

    Args:
        logits: model output of shape (N, num_classes).
        labels: ground-truth integers of shape (N,).
        num_classes: optional number of classes for confusion matrix.

    Returns:
        Dictionary with accuracy, precision, recall, f1, and confusion_matrix.
    """
    preds = torch.argmax(logits, dim=1).cpu().numpy()
    labels_np = labels.cpu().numpy()

    acc = float(accuracy_score(labels_np, preds))
    prec = float(precision_score(labels_np, preds, average="macro", zero_division=0))
    rec = float(recall_score(labels_np, preds, average="macro", zero_division=0))
    f1 = float(f1_score(labels_np, preds, average="macro", zero_division=0))
    cm = confusion_matrix(labels_np, preds, labels=list(range(num_classes)) if num_classes else None)

    return {
        "accuracy": acc * 100.0,
        "precision": prec * 100.0,
        "recall": rec * 100.0,
        "f1": f1 * 100.0,
        "confusion_matrix": cm.tolist(),
    }
