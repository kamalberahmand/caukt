"""Top-level CauKT module that wires the four components from Section 4 together.

    encoder  -> z, z^c, z^s, prior, q_phi
    scm      -> f_Z, f_R (parametric structural functions)
    policy   -> pi_theta(a | z^c)
    aux      -> behavior policy estimator, reward model (for DR)

All sub-modules live here so optimizers can be configured by parameter group.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from .encoder import CausalEncoder
from .scm import StructuralFunctions
from .policy import PolicyNetwork
from .value import BehaviorPolicy, RewardModel


class CauKT(nn.Module):
    def __init__(self, n_questions: int, cfg: dict):
        super().__init__()
        m = cfg["model"]

        self.encoder = CausalEncoder(
            n_questions=n_questions,
            d_model=m["d_model"], d_proj=m["d_proj"],
            n_heads=m["n_heads"], n_layers=m["n_layers"], dropout=m["dropout"],
            max_len=cfg["dataset"]["max_len"] + 8,
        )
        self.scm = StructuralFunctions(
            n_questions=n_questions, d_proj=m["d_proj"], hidden=m["reward_hidden"],
        )
        self.policy = PolicyNetwork(
            d_proj=m["d_proj"], n_actions=n_questions, hidden=m["policy_hidden"],
        )
        self.behavior = BehaviorPolicy(
            d_proj=m["d_proj"], n_actions=n_questions, hidden=m["policy_hidden"],
        )
        self.reward = RewardModel(
            d_proj=m["d_proj"], n_actions=n_questions, hidden=m["reward_hidden"],
        )
        self.n_questions = n_questions

    def encode(self, q, r, pad_mask=None):
        return self.encoder(q, r, pad_mask=pad_mask)

    @torch.no_grad()
    def collect_zc_pool(self, loader, device, max_samples: int = 4096) -> torch.Tensor:
        """Collect a representative pool of z^c samples from the training set
        for backdoor-adjusted ATE estimation."""
        self.eval()
        pool = []
        n = 0
        for batch in loader:
            q = batch["q"].to(device)
            r = batch["r"].to(device)
            pm = batch["pad_mask"].to(device)
            out = self.encode(q, r, pad_mask=pm)
            zc = out["zc"]
            valid = (~pm).unsqueeze(-1)
            zc = zc[valid.expand_as(zc)].reshape(-1, zc.size(-1))
            pool.append(zc.cpu())
            n += zc.size(0)
            if n >= max_samples:
                break
        return torch.cat(pool, dim=0)[:max_samples]
