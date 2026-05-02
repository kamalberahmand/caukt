"""ABROCA (Absolute Between-ROC Area) fairness metric.

Reference: Gardner, Brooks, Baker. LAK 2019.
ABROCA(s_a, s_b) = integral over FPR in [0,1] of | TPR_a - TPR_b | d(FPR)
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_curve


def _interp_roc(scores: np.ndarray, labels: np.ndarray,
                grid: np.ndarray) -> np.ndarray:
    """Return TPR linearly interpolated onto a fixed FPR grid."""
    if len(np.unique(labels)) < 2:
        return np.zeros_like(grid)
    fpr, tpr, _ = roc_curve(labels, scores)
    # Ensure monotone increasing
    order = np.argsort(fpr)
    return np.interp(grid, fpr[order], tpr[order], left=0.0, right=1.0)


def abroca_score(scores: np.ndarray, labels: np.ndarray, group: np.ndarray,
                 n_grid: int = 200) -> float:
    """Compute ABROCA between the two groups present in `group`."""
    groups = np.unique(group)
    if len(groups) != 2:
        raise ValueError("ABROCA requires exactly two groups")
    grid = np.linspace(0, 1, n_grid)
    tprs = []
    for g in groups:
        m = group == g
        tprs.append(_interp_roc(scores[m], labels[m], grid))
    return float(np.trapz(np.abs(tprs[0] - tprs[1]), grid))
