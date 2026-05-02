"""Auxiliary models used by the doubly-robust counterfactual estimator.

    BehaviorPolicy: estimates pi_b(q | z^c_t)  (Sec. 5.1.7)
    RewardModel:    estimates E[r | z^c_t, a]  (used as the direct part of DR)
"""
from __future__ import annotations
import torch
import torch.nn as nn


class BehaviorPolicy(nn.Module):
    """Estimator of the logging policy pi_b(q | z^c).

    Trained by cross-entropy on observed (z^c_t, q_t) pairs from logged data.
    Inputs strictly exclude r_t to prevent leakage (the encoder consumes r_t,
    but the gradient is detached when training the behavior estimator).
    """

    def __init__(self, d_proj: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_proj, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, zc: torch.Tensor) -> torch.Tensor:
        return self.net(zc)

    def prob(self, zc: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        log_p = torch.log_softmax(self.forward(zc), dim=-1)
        return log_p.gather(-1, action.unsqueeze(-1)).squeeze(-1).exp()


class RewardModel(nn.Module):
    """Direct method estimator E[r | z^c, a]."""

    def __init__(self, d_proj: int, n_actions: int, d_qemb: int = 32, hidden: int = 128):
        super().__init__()
        self.q_emb = nn.Embedding(n_actions + 1, d_qemb, padding_idx=n_actions)
        self.net = nn.Sequential(
            nn.Linear(d_proj + d_qemb, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, zc: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        x = torch.cat([zc, self.q_emb(a)], dim=-1)
        return torch.sigmoid(self.net(x).squeeze(-1))
