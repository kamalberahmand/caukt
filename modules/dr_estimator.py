"""Doubly-robust counterfactual reward estimator (Eq. 8 of the paper).

    r_DR(z^c, a) = r_hat(z^c, a) + I[a_t = a] / pi_b(a | z^c) * (r_t - r_hat(z^c, a))

We additionally apply self-normalized importance weighting and clip the IW
ratio at a configurable percentile (Sec. 5.1.7 of the paper).
"""
from __future__ import annotations
import torch


def doubly_robust_reward(r_hat_taken: torch.Tensor,
                         r_observed: torch.Tensor,
                         behavior_prob_taken: torch.Tensor,
                         clip_pct: float = 99.0) -> torch.Tensor:
    """Compute DR reward for the observed action only.

    Args:
        r_hat_taken: [N] direct-method estimate r_hat(z^c, a_taken)
        r_observed:  [N] observed responses (0/1)
        behavior_prob_taken: [N] estimated pi_b(a_taken | z^c)
        clip_pct: percentile at which to clip the importance ratio
    Returns:
        [N] DR reward.
    """
    eps = 1e-6
    iw = 1.0 / (behavior_prob_taken + eps)
    if clip_pct < 100.0:
        cap = torch.quantile(iw.detach(), clip_pct / 100.0)
        iw = iw.clamp(max=cap.item())
    # Self-normalize across the batch
    iw = iw / (iw.mean() + eps)

    return r_hat_taken + iw * (r_observed.float() - r_hat_taken)
