# src/evaluation/retrieval.py
"""Retrieval metrics: mAP, Precision@K, nDCG@K."""
from __future__ import annotations

import numpy as np
import torch


def _cosine_similarity_matrix(
    query_embeddings: np.ndarray, gallery_embeddings: np.ndarray
) -> np.ndarray:
    """Compute cosine similarity between queries and gallery."""
    query_norm = query_embeddings / (np.linalg.norm(query_embeddings, axis=1, keepdims=True) + 1e-12)
    gallery_norm = gallery_embeddings / (np.linalg.norm(gallery_embeddings, axis=1, keepdims=True) + 1e-12)
    return np.dot(query_norm, gallery_norm.T)


def compute_map(
    query_embeddings: torch.Tensor,
    gallery_embeddings: torch.Tensor,
    query_labels: torch.Tensor,
    gallery_labels: torch.Tensor,
) -> float:
    """Mean Average Precision over queries.

    Args:
        query_embeddings: (Q, D).
        gallery_embeddings: (G, D).
        query_labels: (Q,) integer labels.
        gallery_labels: (G,) integer labels.

    Returns:
        mAP as float in [0, 1].
    """
    q_emb = query_embeddings.cpu().numpy()
    g_emb = gallery_embeddings.cpu().numpy()
    q_lbl = query_labels.cpu().numpy()
    g_lbl = gallery_labels.cpu().numpy()

    sims = _cosine_similarity_matrix(q_emb, g_emb)
    aps = []

    for i in range(len(q_emb)):
        order = np.argsort(-sims[i])
        relevant = (g_lbl[order] == q_lbl[i]).astype(np.float32)
        if relevant.sum() == 0:
            continue
        precisions = np.cumsum(relevant) / np.arange(1, len(relevant) + 1)
        aps.append(np.sum(precisions * relevant) / relevant.sum())

    return float(np.mean(aps)) if aps else 0.0


def compute_precision_at_k(
    query_embeddings: torch.Tensor,
    gallery_embeddings: torch.Tensor,
    query_labels: torch.Tensor,
    gallery_labels: torch.Tensor,
    ks: list[int] | None = None,
) -> dict[int, float]:
    """Precision@K for each K.

    Returns:
        Dictionary mapping K to precision value.
    """
    if ks is None:
        ks = [1, 5, 10]

    q_emb = query_embeddings.cpu().numpy()
    g_emb = gallery_embeddings.cpu().numpy()
    q_lbl = query_labels.cpu().numpy()
    g_lbl = gallery_labels.cpu().numpy()

    sims = _cosine_similarity_matrix(q_emb, g_emb)
    results = {}

    for k in ks:
        precisions = []
        for i in range(len(q_emb)):
            order = np.argsort(-sims[i])[:k]
            relevant = (g_lbl[order] == q_lbl[i]).astype(np.float32)
            precisions.append(relevant.mean())
        results[k] = float(np.mean(precisions))

    return results


def compute_ndcg_at_k(
    query_embeddings: torch.Tensor,
    gallery_embeddings: torch.Tensor,
    query_labels: torch.Tensor,
    gallery_labels: torch.Tensor,
    ks: list[int] | None = None,
) -> dict[int, float]:
    """Normalised Discounted Cumulative Gain@K.

    Relevance is binary: 1 if same class, else 0.

    Returns:
        Dictionary mapping K to nDCG value.
    """
    if ks is None:
        ks = [1, 5, 10]

    q_emb = query_embeddings.cpu().numpy()
    g_emb = gallery_embeddings.cpu().numpy()
    q_lbl = query_labels.cpu().numpy()
    g_lbl = gallery_labels.cpu().numpy()

    sims = _cosine_similarity_matrix(q_emb, g_emb)
    results = {}

    for k in ks:
        ndcgs = []
        for i in range(len(q_emb)):
            order = np.argsort(-sims[i])[:k]
            relevant = (g_lbl[order] == q_lbl[i]).astype(np.float32)
            dcg = np.sum(relevant / np.log2(np.arange(2, k + 2)))
            ideal_relevant = np.sort(relevant)[::-1]
            idcg = np.sum(ideal_relevant / np.log2(np.arange(2, k + 2)))
            ndcgs.append(dcg / (idcg + 1e-12))
        results[k] = float(np.mean(ndcgs))

    return results
