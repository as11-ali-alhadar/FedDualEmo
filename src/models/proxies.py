# src/models/proxies.py
"""Learnable emotion proxies — the novel mechanism in FedDualEmo.

Each emotion class is represented by a learnable D-dimensional unit vector that
serves as the class anchor in the joint visual-emotion embedding space. Proxies
are treated as ordinary model parameters and are aggregated across federated
clients via standard FedAvg in `feddualemo_server.py`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class EmotionProxies(nn.Module):
    """C learnable D-dimensional unit-norm vectors, one per emotion class.

    Args:
        num_classes (int): number of emotion classes (e.g., 8 for FI).
        embedding_dim (int): dimension D of the joint embedding space.
        init (str): 'orthogonal' (recommended) or 'random'.

    Notes:
        Proxies are L2-normalised before use; this is enforced in forward()
        rather than as a constraint on the parameter itself, so the parameter
        remains unconstrained for the optimiser.
    """

    def __init__(self, num_classes: int, embedding_dim: int = 256, init: str = "orthogonal"):
        super().__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim

        if init == "orthogonal":
            weight = torch.empty(num_classes, embedding_dim)
            nn.init.orthogonal_(weight)
        elif init == "random":
            weight = torch.randn(num_classes, embedding_dim)
        else:
            raise ValueError(f"Unknown init: {init!r}")

        self.weight = nn.Parameter(weight)

    def forward(self) -> torch.Tensor:
        """Return the L2-normalised proxies of shape (C, D)."""
        return F.normalize(self.weight, dim=1, eps=1e-12)

    def get_proxy(self, class_idx: int) -> torch.Tensor:
        return F.normalize(self.weight[class_idx], dim=0, eps=1e-12)

    def extra_repr(self) -> str:
        return f"num_classes={self.num_classes}, embedding_dim={self.embedding_dim}"
