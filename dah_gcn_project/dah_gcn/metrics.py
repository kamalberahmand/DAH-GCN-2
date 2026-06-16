"""Clustering evaluation metrics: NMI, ARI and Hungarian-aligned accuracy.

These implement Eqs. (19)-(21) of the paper. NMI and ARI reuse the
well-tested scikit-learn estimators; ACC is computed with optimal label
alignment via the Hungarian algorithm (``scipy.optimize.linear_sum_assignment``).
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Unsupervised clustering accuracy with optimal cluster-to-class matching.

    Implements Eq. (21): ``ACC = (1/n) * sum_i 1{y_i == map(yhat_i)}`` where
    ``map`` is the optimal bijection between predicted clusters and ground-truth
    classes found by the Hungarian algorithm.

    Parameters
    ----------
    y_true, y_pred:
        Integer label arrays of identical shape ``(n,)``.

    Returns
    -------
    float
        Accuracy in ``[0, 1]``.
    """
    y_true = np.asarray(y_true).astype(np.int64).ravel()
    y_pred = np.asarray(y_pred).astype(np.int64).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}"
        )
    dim = int(max(y_pred.max(), y_true.max())) + 1
    cost = np.zeros((dim, dim), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cost[p, t] += 1
    # Hungarian maximises agreement => minimise (max - cost).
    row_ind, col_ind = linear_sum_assignment(cost.max() - cost)
    return float(cost[row_ind, col_ind].sum()) / float(y_pred.size)


def cluster_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Return NMI, ARI and ACC as a dict (Eqs. 19-21)."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    return {
        "nmi": float(normalized_mutual_info_score(y_true, y_pred)),
        "ari": float(adjusted_rand_score(y_true, y_pred)),
        "acc": clustering_accuracy(y_true, y_pred),
    }
