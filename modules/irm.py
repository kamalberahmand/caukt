"""IRMv1 penalty (Eq. 3 of the paper).

    P_e(phi) = || grad_w  L_e(w * Phi(z^c)) ||^2  evaluated at w=1.

The standard trick: introduce a dummy scale w with requires_grad=True, treat
the response head as `w * raw_logit`, take grad of L_e w.r.t. w, and square.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F


def irm_penalty(logits_per_env, targets_per_env) -> torch.Tensor:
    """Sum of IRMv1 penalties across the provided environments.

    Args:
        logits_per_env: list of [N_e] tensors of raw response logits in env e
        targets_per_env: list of [N_e] tensors of binary targets in env e
    Returns:
        Scalar penalty.
    """
    if len(logits_per_env) == 0:
        return torch.tensor(0.0)
    device = logits_per_env[0].device
    penalty = torch.tensor(0.0, device=device)
    for logits, y in zip(logits_per_env, targets_per_env):
        if logits.numel() == 0:
            continue
        scale = torch.tensor(1.0, requires_grad=True, device=device)
        loss = F.binary_cross_entropy_with_logits(logits * scale, y.float())
        grad = torch.autograd.grad(loss, [scale], create_graph=True)[0]
        penalty = penalty + (grad ** 2)
    return penalty
