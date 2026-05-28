# src/evaluation/__init__.py
"""Evaluation metrics."""
from src.evaluation.classification import evaluate_classification
from src.evaluation.retrieval import compute_map, compute_ndcg_at_k, compute_precision_at_k
from src.evaluation.statistical_tests import nemenyi_critical_difference, run_friedman, run_wilcoxon

__all__ = [
    "evaluate_classification",
    "compute_map",
    "compute_precision_at_k",
    "compute_ndcg_at_k",
    "run_wilcoxon",
    "run_friedman",
    "nemenyi_critical_difference",
]
