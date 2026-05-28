# src/datasets/federated_partition.py
"""IID and Non-IID partitioning strategies for federated datasets."""
from __future__ import annotations

import numpy as np


def iid_partition(num_samples: int, num_clients: int, seed: int = 42) -> list[np.ndarray]:
    """Randomly shuffle and equally partition indices across clients.

    Args:
        num_samples: total number of samples.
        num_clients: number of federated clients.
        seed: random seed.

    Returns:
        List of index arrays, one per client.
    """
    rng = np.random.default_rng(seed)
    indices = np.arange(num_samples)
    rng.shuffle(indices)
    splits = np.array_split(indices, num_clients)
    return [split.copy() for split in splits]


def dirichlet_partition(
    labels: np.ndarray, num_clients: int, alpha: float = 0.3, seed: int = 42
) -> list[np.ndarray]:
    """Partition indices according to a Dirichlet distribution over class labels.

    Args:
        labels: array of integer labels of shape (N,).
        num_clients: number of federated clients.
        alpha: Dirichlet concentration parameter; lower values increase heterogeneity.
        seed: random seed.

    Returns:
        List of index arrays, one per client.
    """
    rng = np.random.default_rng(seed)
    num_classes = int(labels.max() + 1)
    client_indices: list[list[int]] = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        class_indices = np.where(labels == c)[0]
        rng.shuffle(class_indices)
        proportions = rng.dirichlet(np.repeat(alpha, num_clients))
        proportions = np.array(proportions * len(class_indices), dtype=np.int64)
        proportions[-1] = len(class_indices) - proportions[:-1].sum()

        idx = 0
        for client_id, prop in enumerate(proportions):
            if prop > 0:
                client_indices[client_id].extend(class_indices[idx : idx + prop].tolist())
                idx += prop

    return [np.array(ci) for ci in client_indices]
