"""End-to-end trainer for CauKT."""
from __future__ import annotations
import os
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional
    def tqdm(it, **kw):
        return it

from modules.losses import compute_losses


class CauKTTrainer:
    def __init__(self, model, cfg: dict, train_loader: DataLoader,
                 val_loader: DataLoader, device: str = "cpu"):
        self.model = model.to(device)
        self.cfg = cfg
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        self.opt = AdamW(self.model.parameters(),
                         lr=cfg["train"]["lr"],
                         weight_decay=cfg["train"]["weight_decay"])

        self.ckpt_dir = Path(cfg["logging"]["ckpt_dir"])
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = Path(cfg["logging"]["log_dir"])
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.history = []

        self.best_val_auc = 0.0
        self.patience = 0

    def train(self) -> dict:
        epochs = self.cfg["train"]["epochs"]
        warmup = self.cfg["train"]["rep_warmup_epochs"]
        for epoch in range(1, epochs + 1):
            include_rl = (epoch > warmup)
            tr = self._run_epoch(self.train_loader, training=True, include_rl=include_rl)
            with torch.no_grad():
                va = self._run_epoch(self.val_loader, training=False, include_rl=include_rl)
            log = {"epoch": epoch, "train": tr, "val": va,
                   "rl_active": include_rl}
            self.history.append(log)
            print(f"[ep {epoch:03d}] train_loss={tr['total']:.4f} train_acc={tr['acc']:.4f} "
                  f"| val_loss={va['total']:.4f} val_acc={va['acc']:.4f} val_auc={va['auc']:.4f} "
                  f"| RL={'on' if include_rl else 'off'}")

            self._maybe_save(epoch, va["auc"])
            if self._early_stop():
                print(f"  early stopping at epoch {epoch}")
                break
        # Persist history
        with open(self.log_dir / "history.json", "w") as f:
            json.dump(self.history, f, indent=2)
        return {"best_val_auc": self.best_val_auc, "history": self.history}

    def _run_epoch(self, loader: DataLoader, training: bool, include_rl: bool) -> dict:
        self.model.train(training)
        total_loss = 0.0
        total_acc = 0.0
        all_logits, all_targets = [], []
        n_batches = 0

        iterator = tqdm(loader, leave=False, desc="train" if training else "val")
        for batch in iterator:
            if training:
                self.opt.zero_grad()
            out = compute_losses(self.model, batch, self.cfg, include_rl=include_rl)
            if training:
                out.total.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                               self.cfg["train"]["grad_clip"])
                self.opt.step()
            total_loss += out.total.item()
            total_acc += out.aux["acc"]
            n_batches += 1

            # collect for AUC
            with torch.no_grad():
                q = batch["q"].to(self.device)
                r = batch["r"].to(self.device)
                pad = batch["pad_mask"].to(self.device)
                enc = self.model.encode(q, r, pad_mask=pad)
                zc_t = enc["zc"][:, :-1]
                q_next = q[:, 1:]
                r_next = r[:, 1:].float()
                valid = (~pad[:, 1:]) & (~pad[:, :-1])
                logits = self.model.scm.predict_response(zc_t, q_next)
                all_logits.append(logits[valid].cpu())
                all_targets.append(r_next[valid].cpu())

        all_logits = torch.cat(all_logits) if all_logits else torch.tensor([])
        all_targets = torch.cat(all_targets) if all_targets else torch.tensor([])
        from evaluation.metrics import auc_from_logits
        auc = auc_from_logits(all_logits, all_targets) if all_logits.numel() else 0.5

        return {
            "total": total_loss / max(n_batches, 1),
            "acc": total_acc / max(n_batches, 1),
            "auc": float(auc),
        }

    def _maybe_save(self, epoch: int, val_auc: float):
        torch.save(self.model.state_dict(), self.ckpt_dir / "last.pt")
        if val_auc > self.best_val_auc:
            self.best_val_auc = val_auc
            self.patience = 0
            torch.save(self.model.state_dict(), self.ckpt_dir / "best.pt")
        else:
            self.patience += 1

    def _early_stop(self) -> bool:
        return self.patience >= self.cfg["train"]["early_stop_patience"]
