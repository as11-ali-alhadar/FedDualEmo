# src/evaluation/statistical_tests.py
"""Non-parametric statistical tests for comparing methods."""
from __future__ import annotations

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.metrics import pairwise_distances


def run_wilcoxon(a: list[float], b: list[float]) -> tuple[float, float]:
    """Paired Wilcoxon signed-rank test.

    Returns:
        statistic, p-value.
    """
    return wilcoxon(a, b)  # type: ignore[return-value]


def run_friedman(*groups: list[float]) -> tuple[float, float]:
    """Friedman test across multiple related samples.

    Returns:
        statistic, p-value.
    """
    return friedmanchisquare(*groups)  # type: ignore[return-value]


def nemenyi_critical_difference(
    ranks: np.ndarray, num_datasets: int, alpha: float = 0.05
) -> float:
    """Critical difference for Nemenyi post-hoc test.

    Args:
        ranks: array of average ranks per method.
        num_datasets: number of datasets / folds.
        alpha: significance level.

    Returns:
        Critical difference value.
    """
    num_methods = len(ranks)
    q_alpha = 2.728 if alpha == 0.05 else 3.102  # approximate for 0.01
    return q_alpha * np.sqrt(num_methods * (num_methods + 1) / (6.0 * num_datasets))
