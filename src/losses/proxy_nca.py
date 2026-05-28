# src/losses/proxy_nca.py
"""Proxy-NCA loss (Movshovitz-Attias et al. 2017)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.proxies import EmotionProxies


class ProxyNCALoss(nn.Module):
    """Proxy-NCA loss with learnable emotion proxies.

    Args:
        proxies: EmotionProxies module.
        temperature: softmax temperature (tau).
    """

    def __init__(self, proxies: EmotionProxies, temperature: float = 0.1):
        super().__init__()
        self.proxies = proxies
        self.temperature = temperature

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute Proxy-NCA loss averaged over batch.

        Args:
            embeddings: L2-normalised embeddings of shape (B, D).
            labels: integer class indices of shape (B,).

        Returns:
            Scalar loss.
        """
        proxies = self.proxies()  # (C, D), L2-normalised
        dists = torch.cdist(embeddings, proxies, p=2)  # (B, C)
        logits = -dists.pow(2) / self.temperature
        return F.cross_entropy(logits, labels)
