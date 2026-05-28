# tests/test_dp_mechanism.py
"""Unit tests for DP mechanism."""
from __future__ import annotations

import pytest
import torch

from src.federated.dp_mechanism import add_gaussian_noise, clip_delta, compute_epsilon


def test_clip_delta():
    delta = {"w": torch.ones(10)}
    clipped = clip_delta(delta, clip_bound=1.0)
    norm = clipped["w"].norm()
    assert norm <= 1.0 + 1e-6


def test_add_noise():
    delta = {"w": torch.zeros(1000)}
    noisy = add_gaussian_noise(delta, clip_bound=1.0, noise_multiplier=1.1)
    assert noisy["w"].abs().mean() > 0.0


def test_compute_epsilon():
    eps = compute_epsilon(num_rounds=50, noise_multiplier=1.1, sample_rate=1.0, delta=1e-5)
    assert eps > 0.0
    assert eps < 10.0
