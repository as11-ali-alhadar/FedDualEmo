# src/models/dual_head.py
"""Dual-head wrapper: classification + embedding on a shared feature vector."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualHead(nn.Module):
    """Maps a pooled feature vector to logits and an L2-normalised embedding.

    Args:
        in_features (int): dimension of incoming pooled feature.
        num_classes (int): number of emotion classes.
        embedding_dim (int): target embedding dimension D.
        dropout (float): dropout probability before heads.
    """

    def __init__(self, in_features: int, num_classes: int, embedding_dim: int, dropout: float = 0.3):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim

        self.dropout = nn.Dropout(p=dropout)
        self.cls_head = nn.Linear(in_features, num_classes)
        self.emb_head = nn.Linear(in_features, embedding_dim)

        nn.init.xavier_uniform_(self.cls_head.weight)
        nn.init.zeros_(self.cls_head.bias)
        nn.init.xavier_uniform_(self.emb_head.weight)
        nn.init.zeros_(self.emb_head.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits, embeddings).

        Args:
            x: pooled feature vector of shape (B, in_features).

        Returns:
            logits of shape (B, num_classes).
            embeddings of shape (B, embedding_dim), L2-normalised.
        """
        x = self.dropout(x)
        logits = self.cls_head(x)
        embedding = F.normalize(self.emb_head(x), dim=1, eps=1e-12)
        return logits, embedding

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, num_classes={self.num_classes}, "
            f"embedding_dim={self.embedding_dim}"
        )
