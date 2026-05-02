"""Intervention-aware simulator (Section 5.1.6 of the paper).

A small (independent) GRU + MLP that emulates student dynamics under
counterfactual question selection. Trained on a held-out student split with
parameters strictly NOT shared with CauKT or any baseline.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class InterventionAwareSimulator(nn.Module):
    def __init__(self, n_questions: int, d_h: int = 128):
        super().__init__()
        self.q_emb = nn.Embedding(n_questions + 1, d_h, padding_idx=n_questions)
        self.r_emb = nn.Embedding(2, d_h)
        self.gru = nn.GRU(2 * d_h, d_h, num_layers=2, batch_first=True)
        self.reward_head = nn.Sequential(
            nn.Linear(d_h + d_h, d_h), nn.GELU(),
            nn.Linear(d_h, 1),
        )
        self.d_h = d_h
        self.n_questions = n_questions

    def step(self, h: torch.Tensor, q: torch.Tensor, r: torch.Tensor):
        """Advance one time step. Returns (new h, predicted next-step reward)."""
        x = torch.cat([self.q_emb(q), self.r_emb(r)], dim=-1).unsqueeze(1)
        _, h_new = self.gru(x, h)
        return h_new

    def predict_reward(self, h: torch.Tensor, q_next: torch.Tensor) -> torch.Tensor:
        """Predict P(r_next = 1 | h, q_next)."""
        h_top = h[-1] if h.dim() == 3 else h  # take last layer
        eq = self.q_emb(q_next)
        return torch.sigmoid(self.reward_head(torch.cat([h_top, eq], dim=-1)).squeeze(-1))

    def fit(self, loader, epochs: int = 20, lr: float = 1e-3, device: str = "cpu"):
        """Train the simulator from logged sequences."""
        self.to(device)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        for ep in range(epochs):
            total = 0.0
            n = 0
            for batch in loader:
                q = batch["q"].to(device)
                r = batch["r"].to(device)
                pad = batch["pad_mask"].to(device)
                # Run sequence
                B, L = q.shape
                h = torch.zeros(2, B, self.d_h, device=device)
                losses = []
                for t in range(L - 1):
                    if pad[:, t + 1].all():
                        break
                    h = self.step(h, q[:, t], r[:, t])
                    p = self.predict_reward(h, q[:, t + 1])
                    valid = (~pad[:, t + 1]).float()
                    if valid.sum() > 0:
                        bce = F.binary_cross_entropy(p, r[:, t + 1].float(), reduction="none")
                        losses.append((bce * valid).sum() / valid.sum())
                if not losses:
                    continue
                loss = torch.stack(losses).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                total += loss.item(); n += 1
            print(f"  [simulator] epoch {ep+1}/{epochs}  loss={total/max(n,1):.4f}")

    @torch.no_grad()
    def rollout_reward(self, policy, encoder, init_seq, max_steps: int = 20,
                       device: str = "cpu") -> float:
        """Roll out a policy under this simulator and return mean per-step reward.

        init_seq: dict with 'q', 'r', 'pad_mask' for the priming context
        """
        self.eval(); policy.eval(); encoder.eval()
        q = init_seq["q"].to(device)
        r = init_seq["r"].to(device)
        pad = init_seq["pad_mask"].to(device)
        B, L0 = q.shape

        # Initialize simulator hidden state from priming context
        h = torch.zeros(2, B, self.d_h, device=device)
        for t in range(L0):
            valid = (~pad[:, t]).float().view(-1, 1, 1)
            h_new = self.step(h, q[:, t], r[:, t])
            h = valid.permute(1, 0, 2) * h_new + (1 - valid.permute(1, 0, 2)) * h

        rewards = []
        # Use last encoder state to seed policy zc
        enc = encoder(q, r, pad_mask=pad)
        zc = enc["zc"][:, -1]
        cur_q = q.clone()
        cur_r = r.clone()
        for step in range(max_steps):
            # Sample action from policy
            logits = policy(zc)
            a = torch.distributions.Categorical(logits=logits).sample()
            p = self.predict_reward(h, a)
            rew = (p > 0.5).float()  # discrete reward = predicted correct
            rewards.append(rew.mean().item())
            # Advance simulator
            h = self.step(h, a, rew.long())
            # Update encoder zc by passing the new (a, rew) through encoder
            cur_q = torch.cat([cur_q, a.unsqueeze(1)], dim=1)
            cur_r = torch.cat([cur_r, rew.long().unsqueeze(1)], dim=1)
            new_pad = torch.cat([pad, torch.zeros(B, 1, dtype=torch.bool, device=device)], dim=1)
            enc = encoder(cur_q[:, -encoder.max_len:],
                          cur_r[:, -encoder.max_len:],
                          pad_mask=new_pad[:, -encoder.max_len:])
            zc = enc["zc"][:, -1]
            pad = new_pad
        return float(sum(rewards) / max(len(rewards), 1))
