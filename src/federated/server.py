# src/federated/server.py
"""Base federated server implementing weighted FedAvg."""
from __future__ import annotations

from copy import deepcopy

import torch
from loguru import logger


class BaseServer:
    """Generic FL server that maintains global state and performs aggregation.

    Args:
        model: PyTorch model used to derive global architecture.
    """

    def __init__(self, model: torch.nn.Module):
        self.global_state = deepcopy(model.state_dict())

    def get_global_state(self) -> dict[str, torch.Tensor]:
        """Return a copy of the current global model state."""
        return {k: v.cpu().clone() for k, v in self.global_state.items()}

    def aggregate(self, client_updates: list[tuple[dict[str, torch.Tensor], int]]) -> dict[str, torch.Tensor]:
        """Weighted average of client deltas by sample count.

        Args:
            client_updates: list of (state_dict_delta, num_samples).

        Returns:
            Aggregated delta state dict.
        """
        total_samples = sum(n for _, n in client_updates)
        aggregated: dict[str, torch.Tensor] = {}

        for key in self.global_state.keys():
            weighted_sum = sum(delta[key] * n for delta, n in client_updates)
            aggregated[key] = weighted_sum / total_samples

        return aggregated

    def apply_update(self, aggregated_delta: dict[str, torch.Tensor]) -> None:
        """Add aggregated delta to global state."""
        for key in self.global_state.keys():
            self.global_state[key] = self.global_state[key] + aggregated_delta[key].to(
                self.global_state[key].device
            )

    def run_round(self, client_updates: list[tuple[dict[str, torch.Tensor], int]]) -> None:
        """Execute one aggregation round."""
        aggregated = self.aggregate(client_updates)
        self.apply_update(aggregated)
        logger.debug("Server round complete")
