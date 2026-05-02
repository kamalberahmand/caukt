"""End-to-end CauKT training & evaluation entry point.

Usage:
    python main.py --config configs/default.yaml
    python main.py --config configs/default.yaml --eval-only --ckpt checkpoints/best.pt
"""
from __future__ import annotations
import argparse
import os
import random
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, random_split

# Local imports
sys.path.insert(0, str(Path(__file__).parent))

from caukt_data import (SyntheticKTDataset, generate_scm_eval_set,
                        KTDataset, collate_kt, assign_environments)
from models import CauKT
from trainers import CauKTTrainer
from evaluation import (auc_from_logits, accuracy, abroca_score,
                        estimate_tau, ate_recovery_r2)
from modules import InterventionAwareSimulator


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_dataset(cfg: dict):
    """Construct train / val / test splits + simulator-training split."""
    ds_cfg = cfg["dataset"]
    if ds_cfg["name"] != "synthetic":
        raise NotImplementedError(
            "Only 'synthetic' dataset is provided self-contained. "
            "For ASSISTments/EdNet/Junyi: see README -> 'Real datasets'."
        )

    full = SyntheticKTDataset(
        n_students=ds_cfg["n_students"],
        n_questions=ds_cfg["n_questions"],
        n_concepts=ds_cfg["n_concepts"],
        max_len=ds_cfg["max_len"],
        min_len=ds_cfg["min_len"],
        n_envs=cfg["env"]["n_envs"],
        seed=cfg["seed"],
    )
    # Materialize records (sequence-by-sequence)
    records = [full[i] for i in range(len(full))]

    # Use preset env labels (synthetic generator already assigned)
    if cfg["env"]["partition"] == "preset":
        pass
    else:
        # Override using one of the response-independent schemes
        assign_environments(records, scheme=cfg["env"]["partition"],
                            n_envs=cfg["env"]["n_envs"], rng_seed=cfg["seed"])

    n = len(records)
    n_test = int(n * ds_cfg["test_ratio"])
    n_val = int(n * ds_cfg["val_ratio"])
    n_sim = int(n * 0.10)  # held-out for simulator training
    n_train = n - n_test - n_val - n_sim

    rng = np.random.default_rng(cfg["seed"])
    perm = rng.permutation(n)
    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val:n_train + n_val + n_test]
    sim_idx = perm[n_train + n_val + n_test:]

    train_ds = KTDataset([records[i] for i in train_idx])
    val_ds = KTDataset([records[i] for i in val_idx])
    test_ds = KTDataset([records[i] for i in test_idx])
    sim_ds = KTDataset([records[i] for i in sim_idx])

    return full, train_ds, val_ds, test_ds, sim_ds


def make_loader(ds, cfg: dict, shuffle: bool):
    pad_q = cfg["dataset"]["n_questions"]   # pad index
    return DataLoader(
        ds, batch_size=cfg["train"]["batch_size"], shuffle=shuffle,
        num_workers=0,
        collate_fn=partial(collate_kt, pad_q=pad_q, max_len=cfg["dataset"]["max_len"]),
    )


def evaluate_test(model, test_loader, device: str) -> dict:
    """Compute prediction metrics on the test set."""
    from modules.losses import compute_losses
    model.eval()
    all_logits, all_targets = [], []
    with torch.no_grad():
        for batch in test_loader:
            q = batch["q"].to(device)
            r = batch["r"].to(device)
            pad = batch["pad_mask"].to(device)
            enc = model.encode(q, r, pad_mask=pad)
            zc_t = enc["zc"][:, :-1]
            q_next = q[:, 1:]
            r_next = r[:, 1:].float()
            valid = (~pad[:, 1:]) & (~pad[:, :-1])
            logits = model.scm.predict_response(zc_t, q_next)
            all_logits.append(logits[valid].cpu())
            all_targets.append(r_next[valid].cpu())
    all_logits = torch.cat(all_logits)
    all_targets = torch.cat(all_targets)
    return {
        "auc": auc_from_logits(all_logits, all_targets),
        "acc": accuracy(all_logits, all_targets),
        "n_test_predictions": int(all_logits.numel()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--quick", action="store_true",
                        help="Tiny run for smoke test (overrides epochs=2, batch=64)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.quick:
        cfg["train"]["epochs"] = 2
        cfg["train"]["rep_warmup_epochs"] = 1
        cfg["train"]["batch_size"] = 64
        cfg["dataset"]["n_students"] = 600

    set_seed(cfg["seed"])

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[main] device = {device}")
    print(f"[main] config = {args.config}")

    full, train_ds, val_ds, test_ds, sim_ds = build_dataset(cfg)
    print(f"[main] data: train={len(train_ds)} val={len(val_ds)} "
          f"test={len(test_ds)} sim={len(sim_ds)}")

    train_loader = make_loader(train_ds, cfg, shuffle=True)
    val_loader = make_loader(val_ds, cfg, shuffle=False)
    test_loader = make_loader(test_ds, cfg, shuffle=False)
    sim_loader = make_loader(sim_ds, cfg, shuffle=True)

    model = CauKT(n_questions=cfg["dataset"]["n_questions"], cfg=cfg)
    print(f"[main] model params: "
          f"{sum(p.numel() for p in model.parameters()):,}")

    if args.ckpt:
        model.load_state_dict(torch.load(args.ckpt, map_location=device))

    if not args.eval_only:
        trainer = CauKTTrainer(model, cfg, train_loader, val_loader, device=device)
        result = trainer.train()
        print(f"[main] best val AUC = {result['best_val_auc']:.4f}")
        # Reload best
        model.load_state_dict(torch.load(Path(cfg["logging"]["ckpt_dir"]) / "best.pt",
                                         map_location=device))

    # ----- Test prediction metrics -----
    test_metrics = evaluate_test(model, test_loader, device=device)
    print(f"[main] TEST  auc={test_metrics['auc']:.4f}  acc={test_metrics['acc']:.4f}  "
          f"n={test_metrics['n_test_predictions']}")

    # ----- ATE recovery on synthetic SCM -----
    eval_qs, tau_true = generate_scm_eval_set(full, n_eval_questions=80,
                                              rng_seed=cfg["seed"] + 1)
    zc_pool = model.collect_zc_pool(train_loader, device=device, max_samples=4096).to(device)
    tau_hat = estimate_tau(model, zc_pool, eval_qs, device=device)
    r2 = ate_recovery_r2(tau_hat, tau_true)
    print(f"[main] ATE recovery  R^2 = {r2:.4f}  (n_questions={len(eval_qs)})")

    # ----- Simulator (only for full runs) -----
    if not args.quick:
        sim = InterventionAwareSimulator(n_questions=cfg["dataset"]["n_questions"],
                                         d_h=cfg["model"]["reward_hidden"]).to(device)
        print("[main] training intervention-aware simulator (held-out 10%)...")
        sim.fit(sim_loader, epochs=5, lr=1e-3, device=device)
        # Single-batch policy rollout for cumulative reward estimate
        for batch in test_loader:
            init = {k: v for k, v in batch.items() if k != "env"}
            reward = sim.rollout_reward(model.policy, model.encoder, init,
                                        max_steps=10, device=device)
            print(f"[main] policy rollout reward (10 steps) = {reward:.4f}")
            break

    print("[main] done.")


if __name__ == "__main__":
    main()
