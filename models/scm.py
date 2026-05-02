"""Structural functions of the SCM (Section 4.3).

    z^c_t = f_Z(z^c_{t-1}, q_t, U^Z_t)
    r_t   = f_R(z^c_t, q_t, U^R_t)

Both are parameterized as small MLPs that take z^c (the causal component of the
latent state) plus a question embedding. The same f_R is also used to perform
backdoor adjustment in `dr_estimator.py` -- it estimates
    P(R | do(Q=q)) = E_{z^c} [ f_R(z^c, q) ].
"""
from __future__ import annotations
import torch
import torch.nn as nn


class StructuralFunctions(nn.Module):
    def __init__(self, n_questions: int, d_proj: int, d_qemb: int = 32,
                 hidden: int = 128):
        super().__init__()
        self.q_emb = nn.Embedding(n_questions + 1, d_qemb, padding_idx=n_questions)

        # f_Z: predicts next causal state given current causal state and action q
        self.f_z = nn.Sequential(
            nn.Linear(d_proj + d_qemb, hidden), nn.GELU(),
            nn.Linear(hidden, d_proj),
        )
        # f_R: predicts response logit given (z^c, q)
        self.f_r = nn.Sequential(
            nn.Linear(d_proj + d_qemb, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def predict_response(self, zc: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Return logit P(r=1 | z^c, q)."""
        eq = self.q_emb(q)
        return self.f_r(torch.cat([zc, eq], dim=-1)).squeeze(-1)

    def predict_next_state(self, zc: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Return predicted z^c_{t+1}."""
        eq = self.q_emb(q)
        return self.f_z(torch.cat([zc, eq], dim=-1))

    def backdoor_adjusted(self, zc_pool: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Approximate E_{z^c}[f_R(z^c, q)] by averaging over a sample pool.

        zc_pool: [N, d_proj] sample of z^c drawn from the marginal
        q: [Q] candidate question ids
        Returns: [Q] estimated P(R=1 | do(Q=q)).
        """
        N = zc_pool.size(0)
        Q = q.size(0)
        zc_rep = zc_pool.unsqueeze(0).expand(Q, N, -1).reshape(Q * N, -1)
        q_rep = q.unsqueeze(1).expand(Q, N).reshape(-1)
        logits = self.predict_response(zc_rep, q_rep).reshape(Q, N)
        return torch.sigmoid(logits).mean(dim=1)
