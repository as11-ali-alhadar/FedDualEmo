# src/federated/moon.py
"""MOON baseline server (contrastive-based)."""
from __future__ import annotations

import torch

from src.federated.server import BaseServer


class MOONServer(BaseServer):
    """MOON server — aggregation is standard FedAvg; contrastive loss lives on client."""

    def __init__(self, model: torch.nn.Module, temperature: float = 0.5):
        super().__init__(model)
        self.temperature = temperature
