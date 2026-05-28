# src/federated/feddualemo_server.py
"""FedDualEmo server with DP-aware aggregation."""
from __future__ import annotations

from copy import deepcopy

import torch
from loguru import logger

from src.federated.dp_mechanism import add_gaussian_noise, clip_delta
from src.federated.server import BaseServer


class FedDualEmoServer(BaseServer):
    """Server that aggregates client deltas with per-client clipping + Gaussian noise.

    Proxies are part of the model state_dict and aggregate naturally via FedAvg.

    Args:
        model: global model architecture.
        num_clients: total number of clients (for logging).
        clip_bound: DP clipping bound C.
        noise_multiplier: DP noise multiplier sigma.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        num_clients: int,
        clip_bound: float,
        noise_multiplier: float,
    ):
        super().__init__(model)
        self.num_clients = num_clients
        self.clip_bound = clip_bound
        self.noise_multiplier = noise_multiplier

    def aggregate(self, client_updates: list[tuple[dict[str, torch.Tensor], int]]) -> dict[str, torch.Tensor]:
        """Weighted average of clipped client deltas, then add Gaussian noise.

        Args:
            client_updates: list of (state_dict_delta, num_samples).

        Returns:
            Noisy aggregated delta.
        """
        total_samples = sum(n for _, n in client_updates)

        # Clip each client delta
        clipped = [clip_delta(delta, self.clip_bound) for delta, _ in client_updates]

        # Weighted average
        aggregated: dict[str, torch.Tensor] = {}
        for key in self.global_state.keys():
            weighted_sum = sum(
                clipped[i][key] * n for i, (_, n) in enumerate(client_updates)
            )
            aggregated[key] = weighted_sum / total_samples

        # Add Gaussian noise once to the entire aggregated delta
        aggregated = add_gaussian_noise(aggregated, self.clip_bound, self.noise_multiplier)

        logger.info(
            f"Aggregated {len(client_updates)} clients | clip={self.clip_bound} "
            f"sigma={self.noise_multiplier}"
        )
        return aggregated
