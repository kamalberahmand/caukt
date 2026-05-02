"""Standard prediction metrics: AUC, NDCG@K, accuracy."""
from __future__ import annotations
import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def auc_from_logits(logits, targets) -> float:
    """ROC AUC over a flat tensor of logits and binary targets."""
    if isinstance(logits, torch.Tensor):
        logits = logits.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()
    try:
        return float(roc_auc_score(targets, logits))
    except ValueError:
        return 0.5  # only one class present


def accuracy(logits, targets) -> float:
    if isinstance(logits, torch.Tensor):
        logits = logits.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()
    pred = (logits > 0.0).astype(np.float32)
    return float((pred == targets).mean())


def ndcg_at_k(scores: np.ndarray, relevance: np.ndarray, k: int = 10) -> float:
    """NDCG@K over a single ranking. `scores` and `relevance` are 1-D arrays."""
    order = np.argsort(-scores)[:k]
    rels = relevance[order]
    discounts = 1.0 / np.log2(np.arange(2, len(rels) + 2))
    dcg = float((rels * discounts).sum())
    ideal = np.sort(relevance)[::-1][:k]
    idcg = float((ideal * discounts[:len(ideal)]).sum())
    return dcg / idcg if idcg > 0 else 0.0
