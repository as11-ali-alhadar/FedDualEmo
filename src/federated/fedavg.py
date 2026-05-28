# src/federated/fedavg.py
"""FedAvg baseline server."""
from __future__ import annotations

import torch

from src.federated.server import BaseServer


class FedAvgServer(BaseServer):
    """Standard FedAvg without DP."""

    def __init__(self, model: torch.nn.Module):
        super().__init__(model)
