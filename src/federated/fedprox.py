# src/federated/fedprox.py
"""FedProx baseline server with proximal term."""
from __future__ import annotations

import torch

from src.federated.server import BaseServer


class FedProxServer(BaseServer):
    """FedProx server — identical aggregation to FedAvg; proximal term lives on client."""

    def __init__(self, model: torch.nn.Module, mu: float = 0.01):
        super().__init__(model)
        self.mu = mu
