# src/federated/scaffold.py
"""SCAFFOLD baseline server."""
from __future__ import annotations

import torch

from src.federated.server import BaseServer


class SCAFFOLDServer(BaseServer):
    """SCAFFOLD server maintaining global control variates.

    Args:
        model: global model.
        num_clients: number of clients.
        lr: server learning rate (often 1.0).
    """

    def __init__(self, model: torch.nn.Module, num_clients: int, lr: float = 1.0):
        super().__init__(model)
        self.num_clients = num_clients
        self.lr = lr
        self.global_c = {k: torch.zeros_like(v) for k, v in self.global_state.items()}

    def run_round(self, client_updates: list[tuple[dict[str, torch.Tensor], int, dict[str, torch.Tensor]]]) -> None:
        """Aggregate SCAFFOLD updates including control variate deltas.

        Args:
            client_updates: list of (delta_state, n_samples, delta_c).
        """
        total_samples = sum(n for _, n, _ in client_updates)
        aggregated: dict[str, torch.Tensor] = {}
        aggregated_c: dict[str, torch.Tensor] = {}

        for key in self.global_state.keys():
            weighted_sum = sum(delta[key] * n for delta, n, _ in client_updates)
            aggregated[key] = weighted_sum / total_samples

            c_sum = sum(dc[key] * n for _, n, dc in client_updates)
            aggregated_c[key] = c_sum / total_samples

        for key in self.global_state.keys():
            self.global_state[key] = self.global_state[key] + self.lr * aggregated[key]
            self.global_c[key] = self.global_c[key] + aggregated_c[key]
