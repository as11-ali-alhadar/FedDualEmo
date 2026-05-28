# src/losses/triplet.py
"""Online hard-mined triplet loss."""
from __future__ import annotations

import torch
import torch.nn as nn


class HardTripletLoss(nn.Module):
    """Online hardest-positive / hardest-negative triplet mining within batch.

    Args:
        margin: triplet margin.
    """

    def __init__(self, margin: float = 0.3):
        super().__init__()
        self.margin = margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute hard-mined triplet loss.

        Args:
            embeddings: L2-normalised embeddings of shape (B, D).
            labels: integer class indices of shape (B,).

        Returns:
            Scalar loss, or zero tensor if no valid triplets exist.
        """
        if embeddings.size(0) < 2:
            return torch.tensor(0.0, device=embeddings.device)

        pairwise_dist = torch.cdist(embeddings, embeddings, p=2).pow(2)  # (B, B)

        labels_eq = labels.unsqueeze(0) == labels.unsqueeze(1)  # (B, B)
        labels_ne = ~labels_eq

        # Mask self-distances
        eye = torch.eye(embeddings.size(0), device=embeddings.device, dtype=torch.bool)
        labels_eq = labels_eq & ~eye

        loss = torch.tensor(0.0, device=embeddings.device)
        count = 0

        for i in range(embeddings.size(0)):
            pos_mask = labels_eq[i]
            neg_mask = labels_ne[i]

            if pos_mask.any() and neg_mask.any():
                hardest_pos = pairwise_dist[i][pos_mask].max()
                hardest_neg = pairwise_dist[i][neg_mask].min()
                loss = loss + torch.relu(hardest_pos - hardest_neg + self.margin)
                count += 1

        if count == 0:
            return torch.tensor(0.0, device=embeddings.device)
        return loss / count
