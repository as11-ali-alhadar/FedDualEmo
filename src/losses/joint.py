# src/losses/joint.py
"""Combined joint loss for FedDualEmo."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses.proxy_nca import ProxyNCALoss
from src.losses.triplet import HardTripletLoss
from src.models.proxies import EmotionProxies


class JointLoss(nn.Module):
    """Cross-entropy + Proxy-NCA + hard-mined triplet.

    Args:
        num_classes: number of emotion classes.
        embedding_dim: dimension of joint embedding.
        lambda_cls: weight for cross-entropy.
        lambda_prox: weight for Proxy-NCA.
        lambda_trip: weight for triplet loss.
        proxy_temperature: temperature for Proxy-NCA.
        triplet_margin: margin for triplet loss.
    """

    def __init__(
        self,
        num_classes: int,
        embedding_dim: int,
        lambda_cls: float = 1.0,
        lambda_prox: float = 1.0,
        lambda_trip: float = 0.5,
        proxy_temperature: float = 0.1,
        triplet_margin: float = 0.3,
    ):
        super().__init__()
        self.lambda_cls = lambda_cls
        self.lambda_prox = lambda_prox
        self.lambda_trip = lambda_trip

        self.proxies = EmotionProxies(num_classes, embedding_dim, init="orthogonal")
        self.proxy_nca = ProxyNCALoss(self.proxies, temperature=proxy_temperature)
        self.triplet = HardTripletLoss(margin=triplet_margin)

    def forward(
        self,
        logits: torch.Tensor,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute joint loss.

        Args:
            logits: classifier output of shape (B, num_classes).
            embeddings: L2-normalised embeddings of shape (B, D).
            labels: integer class indices of shape (B,).

        Returns:
            Dictionary with keys 'loss', 'loss_cls', 'loss_prox', 'loss_trip'.
        """
        loss_cls = F.cross_entropy(logits, labels)
        loss_prox = self.proxy_nca(embeddings, labels)
        loss_trip = self.triplet(embeddings, labels)

        total = self.lambda_cls * loss_cls + self.lambda_prox * loss_prox + self.lambda_trip * loss_trip
        return {
            "loss": total,
            "loss_cls": loss_cls,
            "loss_prox": loss_prox,
            "loss_trip": loss_trip,
        }
