# tests/test_proxy_nca_loss.py
"""Unit tests for Proxy-NCA loss."""
from __future__ import annotations

import pytest
import torch

from src.losses.proxy_nca import ProxyNCALoss
from src.models.proxies import EmotionProxies


def test_proxy_nca_loss_shape():
    proxies = EmotionProxies(num_classes=8, embedding_dim=256)
    loss_fn = ProxyNCALoss(proxies, temperature=0.1)
    embeddings = torch.randn(16, 256)
    embeddings = embeddings / embeddings.norm(dim=1, keepdim=True)
    labels = torch.randint(0, 8, (16,))
    loss = loss_fn(embeddings, labels)
    assert loss.ndim == 0


def test_proxy_nca_loss_grad():
    proxies = EmotionProxies(num_classes=8, embedding_dim=256)
    loss_fn = ProxyNCALoss(proxies, temperature=0.1)
    embeddings = torch.randn(16, 256, requires_grad=True)
    embeddings = embeddings / embeddings.norm(dim=1, keepdim=True)
    labels = torch.randint(0, 8, (16,))
    loss = loss_fn(embeddings, labels)
    loss.backward()
    assert embeddings.grad is not None
