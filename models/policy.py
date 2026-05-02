"""Policy network pi_theta(a | z^c) used by the counterfactual RL module.

Conditions on the causal component of the latent state, NOT the full state.
"""
from __future__ import annotations
import torch
import torch.nn as nn


class PolicyNetwork(nn.Module):
    def __init__(self, d_proj: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_proj, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, zc: torch.Tensor) -> torch.Tensor:
        """Return action logits."""
        return self.net(zc)

    def log_prob(self, zc: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        logits = self.forward(zc)
        log_pi = torch.log_softmax(logits, dim=-1)
        return log_pi.gather(-1, action.unsqueeze(-1)).squeeze(-1)

    def entropy(self, zc: torch.Tensor) -> torch.Tensor:
        logits = self.forward(zc)
        log_pi = torch.log_softmax(logits, dim=-1)
        return -(log_pi.exp() * log_pi).sum(dim=-1)
