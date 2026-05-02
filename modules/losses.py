"""Loss assembly for CauKT.

Implements (with cross-references to paper equation numbers):
    L_rep   (Eq. 5)  = response NLL on r_{t+1} + KL[q_phi || prior]
    L_irm   (Eq. 3)  = IRMv1 penalty on causal-component response head
    L_inv   (Eq. 10) = mean-invariance of z^c across environments
    L_sp    (Eq. 11) = squared sensitivity of r_hat to z^s
    L_RL              = -E[ r_DR ]  (policy gradient surrogate)

Total: Eq. 12  L = L_rep + alpha L_RL + lambda1 L_inv + lambda2 L_sp + lambda_irm L_irm
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import torch
import torch.nn.functional as F

from .irm import irm_penalty
from .dr_estimator import doubly_robust_reward


@dataclass
class LossOutput:
    total: torch.Tensor
    L_rep: torch.Tensor
    L_irm: torch.Tensor
    L_inv: torch.Tensor
    L_sp: torch.Tensor
    L_RL: torch.Tensor
    L_behavior: torch.Tensor
    L_reward: torch.Tensor
    aux: dict  # bookkeeping (acc, n_valid, etc.)


def kl_gaussian(mu_q, logvar_q, mu_p, logvar_p) -> torch.Tensor:
    """KL(N(mu_q, sigma_q^2) || N(mu_p, sigma_p^2)) elementwise."""
    return 0.5 * (
        logvar_p - logvar_q
        + (logvar_q.exp() + (mu_q - mu_p) ** 2) / logvar_p.exp()
        - 1.0
    )


def compute_losses(model,
                   batch,
                   cfg,
                   include_rl: bool = True) -> LossOutput:
    """Assemble all losses for a single training batch.

    The encoder produces z^c_t for t in [0, T-1]; we predict r_{t+1} from
    (z^c_t, q_{t+1}). Last position has no next response and is masked out.
    """
    device = next(model.parameters()).device
    q = batch["q"].to(device)        # [B, L]
    r = batch["r"].to(device)        # [B, L]
    pad = batch["pad_mask"].to(device)
    env = batch["env"].to(device)    # [B]
    B, L = q.shape

    # ----- encode -----
    out = model.encode(q, r, pad_mask=pad)
    zc, zs = out["zc"], out["zs"]    # [B, L, d_proj]
    mu, logvar = out["mu"], out["logvar"]
    prior_mu, prior_logvar = out["prior_mu"], out["prior_logvar"]

    # ----- align (z^c_t, q_{t+1}, r_{t+1}) -----
    zc_t = zc[:, :-1]                # state at t
    zs_t = zs[:, :-1]
    q_next = q[:, 1:]                # action a_t = q_{t+1}
    r_next = r[:, 1:].float()
    valid = (~pad[:, 1:]) & (~pad[:, :-1])   # both positions valid

    # ----- L_rep: response NLL + KL -----
    logits = model.scm.predict_response(zc_t, q_next)     # [B, L-1]
    nll = F.binary_cross_entropy_with_logits(logits, r_next, reduction="none")
    nll = (nll * valid).sum() / valid.sum().clamp(min=1)

    kl = kl_gaussian(mu[:, :-1], logvar[:, :-1],
                     prior_mu[:, :-1], prior_logvar[:, :-1]).sum(-1)
    kl = (kl * valid).sum() / valid.sum().clamp(min=1)
    L_rep = nll + cfg["loss"]["beta_kl"] * kl

    # ----- L_irm: per-environment penalty on causal head -----
    n_envs = int(env.max().item()) + 1
    logits_flat = logits.flatten()
    target_flat = r_next.flatten()
    valid_flat = valid.flatten()
    env_flat = env.unsqueeze(1).expand(B, L - 1).flatten()

    logits_per_env, targets_per_env = [], []
    for e in range(n_envs):
        m = valid_flat & (env_flat == e)
        if m.any():
            logits_per_env.append(logits_flat[m])
            targets_per_env.append(target_flat[m])
    L_irm = irm_penalty(logits_per_env, targets_per_env)

    # ----- L_inv: mean-invariance of z^c across environments -----
    # E_e[z^c] should equal global E[z^c]. We compute pooled means.
    flat_zc = zc[:, :-1].reshape(-1, zc.size(-1))
    flat_v = (~pad[:, :-1]).reshape(-1)
    if flat_v.any():
        global_mean = flat_zc[flat_v].mean(dim=0)
        L_inv = torch.tensor(0.0, device=device)
        for e in range(n_envs):
            m = flat_v & (env.unsqueeze(1).expand(B, L).reshape(-1)[:flat_v.numel()] == e)
            if m.any():
                em = flat_zc[m].mean(dim=0)
                L_inv = L_inv + ((em - global_mean) ** 2).sum()
    else:
        L_inv = torch.tensor(0.0, device=device)

    # ----- L_sp: penalize sensitivity of r_hat to z^s -----
    # We estimate this by adding a small noise to z^s and measuring change.
    # Cheaper than full Jacobian; consistent with the squared-grad spirit.
    zs_perturbed = zs_t + 0.1 * torch.randn_like(zs_t)
    # Note: response head uses z^c only; here we pass z^s through a *symmetric*
    # head to test residual sensitivity. We re-use scm.f_r path with zs.
    logits_sp = model.scm.predict_response(zs_perturbed, q_next)
    logits_sp_orig = model.scm.predict_response(zs_t, q_next)
    L_sp = ((logits_sp - logits_sp_orig) ** 2 * valid).sum() / valid.sum().clamp(min=1)

    # ----- behavior policy NLL (used for DR estimator) -----
    bp_logits = model.behavior(zc_t.detach())
    bp_log_p = torch.log_softmax(bp_logits, dim=-1)
    bp_nll = -bp_log_p.gather(-1, q_next.unsqueeze(-1)).squeeze(-1)
    L_behavior = (bp_nll * valid).sum() / valid.sum().clamp(min=1)

    # ----- reward model NLL (direct method for DR) -----
    r_hat_taken = model.reward(zc_t.detach(), q_next)
    L_reward = F.binary_cross_entropy(r_hat_taken, r_next, reduction="none")
    L_reward = (L_reward * valid).sum() / valid.sum().clamp(min=1)

    # ----- L_RL: policy gradient on DR-estimated counterfactual reward -----
    L_RL = torch.tensor(0.0, device=device)
    if include_rl:
        with torch.no_grad():
            bp_taken = model.behavior(zc_t).softmax(dim=-1)
            bp_taken = bp_taken.gather(-1, q_next.unsqueeze(-1)).squeeze(-1)
            r_hat_d = model.reward(zc_t, q_next)
        flat_valid = valid.flatten()
        if flat_valid.any():
            r_dr = doubly_robust_reward(
                r_hat_d.flatten()[flat_valid],
                r_next.flatten()[flat_valid],
                bp_taken.flatten()[flat_valid],
                clip_pct=float(cfg["rl"]["importance_clip_pct"]),
            )
            # advantage = r_dr - mean
            advantage = r_dr - r_dr.mean()
            log_pi = model.policy.log_prob(zc_t.flatten(0, 1)[flat_valid],
                                           q_next.flatten()[flat_valid])
            entropy = model.policy.entropy(zc_t.flatten(0, 1)[flat_valid]).mean()
            L_RL = -(advantage.detach() * log_pi).mean() - cfg["rl"]["entropy_coeff"] * entropy

    # ----- assemble total -----
    lc = cfg["loss"]
    total = (L_rep
             + lc["lambda_irm"] * L_irm
             + lc["lambda_inv"] * L_inv
             + lc["lambda_sp"] * L_sp
             + (lc["alpha_rl"] * L_RL if include_rl else 0.0)
             + L_behavior
             + L_reward)

    with torch.no_grad():
        pred = (logits > 0).float()
        acc = ((pred == r_next).float() * valid).sum() / valid.sum().clamp(min=1)

    return LossOutput(
        total=total, L_rep=L_rep, L_irm=L_irm, L_inv=L_inv, L_sp=L_sp,
        L_RL=L_RL, L_behavior=L_behavior, L_reward=L_reward,
        aux={"acc": acc.item(), "n_valid": int(valid.sum().item())},
    )
