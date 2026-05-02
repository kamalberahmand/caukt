"""ATE recovery diagnostic (RQ2 / Fig. 3 of the paper).

Given a controlled SCM with known tau(q), we estimate tau_hat(q) using the
trained CauKT model's backdoor adjustment over z^c, and report R^2 between
estimate and ground truth.
"""
from __future__ import annotations
import numpy as np
import torch


@torch.no_grad()
def estimate_tau(model, zc_pool: torch.Tensor, eval_qs: np.ndarray,
                 device: str = "cpu") -> np.ndarray:
    """Return tau_hat(q) for each q in eval_qs."""
    model.eval()
    zc_pool = zc_pool.to(device)
    q_tensor = torch.from_numpy(eval_qs).long().to(device)

    p_q = model.scm.backdoor_adjusted(zc_pool, q_tensor)  # [Q]
    # tau as deviation from marginal
    return (p_q - p_q.mean()).cpu().numpy()


def ate_recovery_r2(tau_hat: np.ndarray, tau_true: np.ndarray) -> float:
    """R^2 of tau_hat vs tau_true."""
    tau_true = tau_true - tau_true.mean()
    tau_hat = tau_hat - tau_hat.mean()
    if np.var(tau_true) < 1e-9:
        return 0.0
    ss_res = float(np.sum((tau_true - tau_hat) ** 2))
    ss_tot = float(np.sum(tau_true ** 2))
    return 1.0 - ss_res / ss_tot
