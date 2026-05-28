# tests/test_federated_aggregation.py
"""Unit tests for federated aggregation."""
from __future__ import annotations

import pytest
import torch

from src.federated.fedavg import FedAvgServer
from src.models.feddualemo import FedDualEmoTeacher


def test_fedavg_aggregate():
    model = FedDualEmoTeacher(num_classes=8, embedding_dim=256)
    server = FedAvgServer(model)
    global_before = server.get_global_state()

    # Two client updates with equal samples
    delta1 = {k: torch.ones_like(v) for k, v in global_before.items()}
    delta2 = {k: torch.ones_like(v) * 2 for k, v in global_before.items()}
    server.run_round([(delta1, 10), (delta2, 10)])

    global_after = server.get_global_state()
    for k in global_before.keys():
        expected = global_before[k] + 1.5
        assert torch.allclose(global_after[k], expected, atol=1e-6)
