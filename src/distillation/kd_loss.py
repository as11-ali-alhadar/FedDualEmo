# src/distillation/kd_loss.py
"""Dual knowledge-distillation loss: logit KL + embedding cosine."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualKDLoss(nn.Module):
    """Distillation from teacher to student.

    Args:
        temperature: softmax temperature for logit matching.
        alpha: weight for hard CE loss on student.
        beta: weight for embedding cosine loss.
    """

    def __init__(self, temperature: float = 4.0, alpha: float = 0.3, beta: float = 0.5):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.beta = beta

    def forward(
        self,
        student_logits: torch.Tensor,
        student_embeddings: torch.Tensor,
        teacher_logits: torch.Tensor,
        teacher_embeddings: torch.Tensor,
        labels: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute distillation loss.

        Args:
            student_logits: (B, C).
            student_embeddings: (B, D), L2-normalised.
            teacher_logits: (B, C).
            teacher_embeddings: (B, D), L2-normalised.
            labels: (B,) ground-truth classes.

        Returns:
            Dictionary with 'loss', 'loss_hard', 'loss_kl', 'loss_emb'.
        """
        loss_hard = F.cross_entropy(student_logits, labels)

        loss_kl = F.kl_div(
            F.log_softmax(student_logits / self.temperature, dim=1),
            F.softmax(teacher_logits / self.temperature, dim=1),
            reduction="batchmean",
        ) * (self.temperature ** 2)

        loss_emb = 1.0 - F.cosine_similarity(student_embeddings, teacher_embeddings, dim=1).mean()

        total = self.alpha * loss_hard + (1.0 - self.alpha) * loss_kl + self.beta * loss_emb
        return {
            "loss": total,
            "loss_hard": loss_hard,
            "loss_kl": loss_kl,
            "loss_emb": loss_emb,
        }
