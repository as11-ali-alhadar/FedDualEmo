# tests/test_proxies.py
"""Unit tests for EmotionProxies."""
from __future__ import annotations

import pytest
import torch

from src.models.proxies import EmotionProxies


def test_proxy_shape():
    proxies = EmotionProxies(num_classes=8, embedding_dim=256)
    out = proxies()
    assert out.shape == (8, 256)


def test_proxy_unit_norm():
    proxies = EmotionProxies(num_classes=8, embedding_dim=256)
    out = proxies()
    norms = out.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)


def test_get_proxy():
    proxies = EmotionProxies(num_classes=8, embedding_dim=256)
    p = proxies.get_proxy(3)
    assert p.shape == (256,)
    assert torch.isclose(p.norm(), torch.tensor(1.0), atol=1e-6)
