# src/attacks/gradient_inversion.py
"""Gradient inversion attack (Geiping et al. 2020)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def gradient_inversion_attack(
    model: nn.Module,
    original_gradient: list[torch.Tensor],
    input_shape: tuple[int, ...],
    device: torch.device,
    steps: int = 3000,
    lr: float = 0.1,
    alpha_tv: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct image and label from shared gradients.

    Args:
        model: target model.
        original_gradient: list of parameter gradients.
        input_shape: shape of input tensor to reconstruct.
        device: torch device.
        steps: optimisation steps.
        lr: reconstruction learning rate.
        alpha_tv: total-variation regularisation weight.

    Returns:
        Reconstructed image and predicted label.
    """
    dummy_data = torch.randn(input_shape, requires_grad=True, device=device)
    dummy_label = torch.zeros(input_shape[0], device=device, dtype=torch.long)
    dummy_label.requires_grad = True

    optimizer = torch.optim.LBFGS([dummy_data, dummy_label], lr=lr, max_iter=1)

    model.eval()
    for _ in range(steps):
        def closure():
            optimizer.zero_grad()
            logits, _ = model(dummy_data)
            loss = F.cross_entropy(logits, dummy_label.long())
            dummy_grad = torch.autograd.grad(loss, model.parameters(), create_graph=True)

            grad_loss = sum(
                ((dg - og) ** 2).sum() for dg, og in zip(dummy_grad, original_gradient)
            )

            # Total variation
            tv_loss = torch.abs(dummy_data[:, :, :, :-1] - dummy_data[:, :, :, 1:]).mean()
            tv_loss += torch.abs(dummy_data[:, :, :-1, :] - dummy_data[:, :, 1:, :]).mean()

            total = grad_loss + alpha_tv * tv_loss
            total.backward()
            return total

        optimizer.step(closure)

    with torch.no_grad():
        logits, _ = model(dummy_data)
        pred_label = logits.argmax(dim=1)

    return dummy_data.detach(), pred_label
