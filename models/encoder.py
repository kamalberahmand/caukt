"""Causal encoder f_phi (Section 4.2 of the paper).

Implements:
    - Transformer encoder over (q, r) embeddings with causal mask
    - Two parallel projection heads psi_c, psi_s  -> (z^c_t, z^s_t)
    - Gaussian variational head q_phi(z_t | S_<=t) used by L_rep (Eq. 5)
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn


class _CausalTransformer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_layers: int, dropout: float):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)

    @staticmethod
    def _causal_mask(L: int, device) -> torch.Tensor:
        return torch.triu(torch.full((L, L), float("-inf"), device=device), diagonal=1)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        L = x.size(1)
        attn_mask = self._causal_mask(L, x.device)
        return self.encoder(x, mask=attn_mask, src_key_padding_mask=pad_mask)


class CausalEncoder(nn.Module):
    """Encode (q, r) -> z_t, z^c_t, z^s_t with a variational head."""

    def __init__(self, n_questions: int, d_model: int = 128, d_proj: int = 64,
                 n_heads: int = 4, n_layers: int = 2, dropout: float = 0.1,
                 max_len: int = 512):
        super().__init__()
        # +1 for pad token at index n_questions
        self.q_emb = nn.Embedding(n_questions + 1, d_model // 2, padding_idx=n_questions)
        self.r_emb = nn.Embedding(2, d_model // 2)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.input_norm = nn.LayerNorm(d_model)

        self.backbone = _CausalTransformer(d_model, n_heads, n_layers, dropout)

        self.psi_c = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_proj))
        self.psi_s = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_proj))

        # Variational head q_phi(z_t | S_<=t)
        self.var_mu = nn.Linear(d_model, d_model)
        self.var_logvar = nn.Linear(d_model, d_model)

        # Learned Gaussian transition prior p(z_t | z_{t-1})
        self.prior = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, 2 * d_model),
        )

        self.d_model = d_model
        self.d_proj = d_proj
        self.max_len = max_len
        self.pad_q = n_questions

    def forward(self, q: torch.Tensor, r: torch.Tensor,
                pad_mask: torch.Tensor | None = None) -> dict:
        B, L = q.shape
        x = torch.cat([self.q_emb(q), self.r_emb(r)], dim=-1)
        x = x + self.pos_emb[:, :L]
        x = self.input_norm(x)

        h = self.backbone(x, pad_mask=pad_mask)  # [B, L, d_model]

        zc = self.psi_c(h)  # [B, L, d_proj]
        zs = self.psi_s(h)  # [B, L, d_proj]

        mu = self.var_mu(h)
        logvar = self.var_logvar(h).clamp(-8, 8)
        # Reparameterized z (used for L_rep KL term)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu

        # Prior parameters: shift one step (prior(z_t) depends on h_{t-1})
        h_prev = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)
        prior_params = self.prior(h_prev)
        prior_mu, prior_logvar = prior_params.chunk(2, dim=-1)
        prior_logvar = prior_logvar.clamp(-8, 8)

        return {
            "h": h, "z": z, "zc": zc, "zs": zs,
            "mu": mu, "logvar": logvar,
            "prior_mu": prior_mu, "prior_logvar": prior_logvar,
        }
