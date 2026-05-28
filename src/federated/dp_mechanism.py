# src/federated/dp_mechanism.py
"""Differential privacy: per-client delta clipping + Gaussian noise + RDP accounting."""
from __future__ import annotations

import math

import torch
from opacus.accountants import RDPAccountant


def clip_delta(delta: dict[str, torch.Tensor], clip_bound: float) -> dict[str, torch.Tensor]:
    """Clip a state-dict delta by its L2 norm.

    Args:
        delta: flat parameter delta dict.
        clip_bound: maximum L2 norm.

    Returns:
        Clipped delta dict.
    """
    flat = torch.cat([v.flatten() for v in delta.values()])
    norm = flat.norm(p=2)
    scale = min(1.0, clip_bound / (norm + 1e-12))
    return {k: v * scale for k, v in delta.items()}


def add_gaussian_noise(
    delta: dict[str, torch.Tensor], clip_bound: float, noise_multiplier: float
) -> dict[str, torch.Tensor]:
    """Add isotropic Gaussian noise to a delta dict.

    Args:
        delta: clipped delta dict.
        clip_bound: clipping bound C.
        noise_multiplier: sigma.

    Returns:
        Noisy delta dict.
    """
    noise_std = noise_multiplier * clip_bound
    return {k: v + torch.randn_like(v) * noise_std for k, v in delta.items()}


def compute_epsilon(
    num_rounds: int,
    noise_multiplier: float,
    sample_rate: float,
    delta: float,
    alphas: list[float] | None = None,
) -> float:
    """Compute (epsilon, delta)-DP via Opacus RDP accountant.

    Args:
        num_rounds: number of FL rounds T.
        noise_multiplier: sigma.
        sample_rate: fraction of clients selected per round (e.g. 1.0 for full).
        delta: target delta.
        alphas: list of RDP orders; defaults to standard range.

    Returns:
        epsilon value.
    """
    if alphas is None:
        alphas = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64))

    accountant = RDPAccountant()
    for _ in range(num_rounds):
        accountant.step(noise_multiplier=noise_multiplier, sample_rate=sample_rate)
    return accountant.get_epsilon(delta=delta, alphas=alphas)
