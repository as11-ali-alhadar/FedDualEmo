# src/federated/client.py
"""Federated client with local training and delta computation."""
from __future__ import annotations

from copy import deepcopy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.losses.joint import JointLoss
from src.utils.logging import logger


class FederatedClient:
    """Client that trains locally and returns delta = local - global.

    Args:
        client_id: identifier for this client.
        device: torch device.
    """

    def __init__(self, client_id: int, device: torch.device):
        self.client_id = client_id
        self.device = device

    def local_train(
        self,
        global_state: dict[str, torch.Tensor],
        model: nn.Module,
        dataset: Dataset,
        num_epochs: int,
        batch_size: int,
        lr: float,
        weight_decay: float,
        loss_fn: JointLoss,
    ) -> tuple[dict[str, torch.Tensor], int]:
        """Train model locally starting from global_state.

        Args:
            global_state: global model state dict.
            model: model architecture (re-initialised each round).
            dataset: local client dataset.
            num_epochs: local epochs E.
            batch_size: batch size.
            lr: AdamW learning rate.
            weight_decay: AdamW weight decay.
            loss_fn: joint loss module (must contain proxies).

        Returns:
            Tuple of (state_dict_delta, num_samples).
        """
        model.load_state_dict(deepcopy(global_state))
        model.to(self.device)
        model.train()

        # Include proxies in optimisation
        optimizer = torch.optim.AdamW(
            list(model.parameters()) + list(loss_fn.parameters()),
            lr=lr,
            weight_decay=weight_decay,
        )

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=False,
        )

        for epoch in range(num_epochs):
            for images, labels in loader:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                optimizer.zero_grad()
                logits, embeddings = model(images)
                loss_dict = loss_fn(logits, embeddings, labels)
                loss_dict["loss"].backward()
                optimizer.step()

        # Compute delta = local - global
        local_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        delta = {}
        for key in global_state.keys():
            delta[key] = local_state[key] - global_state[key].cpu()

        num_samples = len(dataset)
        logger.info(f"Client {self.client_id} trained on {num_samples} samples")
        return delta, num_samples
