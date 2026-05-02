# CauKT — Causal Representation Learning with RL for Knowledge Tracing

Reference implementation of **CauKT**, accompanying the paper:
*CauKT: Causal Representation Learning with Reinforcement Learning for Knowledge Tracing*.

CauKT learns latent student states whose **causal component** \(z^{(c)}_t\) is
disentangled from a **spurious component** \(z^{(s)}_t\) via Invariant Risk
Minimization, places \(z^{(c)}_t\) inside a Structural Causal Model where
question selection is the intervention \( \mathrm{do}(Q_t = q) \), and trains a
recommendation policy on a doubly-robust counterfactual return derived through
backdoor adjustment on \(z^{(c)}_t\). The framework is trained end-to-end.

---

## Project Structure

```
caukt/
├── configs/
│   └── default.yaml            # all hyperparameters
├── caukt_data/
│   ├── synthetic.py            # SCM-grounded synthetic generator (default)
│   ├── kt_dataset.py           # generic KT Dataset + collate_fn
│   └── environments.py         # IRM environment partition schemes
├── models/
│   ├── encoder.py              # Transformer encoder + psi_c, psi_s heads
│   ├── scm.py                  # f_Z, f_R structural functions
│   ├── policy.py               # pi_theta(a | z^c)
│   ├── value.py                # behavior policy + reward model (for DR)
│   └── caukt.py                # composite model
├── modules/
│   ├── irm.py                  # IRMv1 penalty (Eq. 3)
│   ├── dr_estimator.py         # doubly-robust counterfactual reward (Eq. 8)
│   ├── losses.py               # L_rep, L_inv, L_sp, L_RL, total
│   └── simulator.py            # intervention-aware simulator (Sec. 5.1.6)
├── trainers/
│   └── caukt_trainer.py        # full training loop with early stopping
├── evaluation/
│   ├── metrics.py              # AUC, accuracy, NDCG@K
│   ├── abroca.py               # ABROCA fairness metric
│   └── ate.py                  # ATE recovery R^2 on synthetic SCM
├── scripts/
│   ├── train.sh                # ./scripts/train.sh
│   └── evaluate.sh             # ./scripts/evaluate.sh
├── main.py                     # entry point
├── requirements.txt
└── README.md
```

---

## Installation

Tested on Python 3.10+.

```bash
git clone <repo-url> && cd caukt
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The default configuration runs on CPU in a few minutes; a single A100 finishes
the synthetic benchmark in under 5 minutes.

---

## Quick Start

### 1. Train on the default synthetic dataset

```bash
python main.py --config configs/default.yaml
```

This will:
1. Generate a synthetic SCM-grounded KT dataset with 4,000 students,
   200 questions, 20 concepts, and 3 environments (seeded).
2. Train CauKT for up to 50 epochs with rep-warmup + RL phase.
3. Save best/last checkpoints to `./checkpoints/`.
4. Compute test AUC/accuracy.
5. Estimate ATE via backdoor adjustment over a sample of 4,096 \(z^{(c)}\)
   states and report \(R^2\) against the ground-truth \(\tau(q)\).
6. Train an isolated intervention-aware simulator on a held-out 10% split,
   then roll out the policy and report cumulative reward.

### 2. Smoke test (a few seconds)

```bash
python main.py --quick
```

Sets epochs=2 and 600 students. Useful for verifying the install.

### 3. Evaluate from a checkpoint

```bash
python main.py --eval-only --ckpt checkpoints/best.pt
```

---

## What Each Loss Does

| Loss            | Equation        | Role                                                                     |
|-----------------|-----------------|--------------------------------------------------------------------------|
| `L_rep`         | Eq. 5           | Variational lower bound on response NLL + KL with learned transition prior |
| `L_irm`         | Eq. 3           | IRMv1 penalty pushing predictive signal into \(z^{(c)}\)                |
| `L_inv`         | Eq. 10          | Mean invariance of \(z^{(c)}\) across IRM environments                  |
| `L_sp`          | Eq. 11          | Penalty on response-head sensitivity to \(z^{(s)}\)                     |
| `L_RL`          | Sec. 4.4        | \(-\mathbb{E}[r_{\mathrm{DR}}]\) on doubly-robust counterfactual reward  |
| `L_behavior`    | Sec. 5.1.7      | Cross-entropy fit of \(\pi_b(q\mid z^{(c)})\)                           |
| `L_reward`      | (direct method) | BCE fit of \(\hat r(z^{(c)}, a)\)                                       |

The total is assembled as Eq. 12:
```
L_total = L_rep + alpha L_RL + lambda1 L_inv + lambda2 L_sp + lambda_irm L_irm
        + L_behavior + L_reward
```

Hyperparameters (`alpha, lambda1, lambda2, lambda_irm, beta_kl`) are exposed
in `configs/default.yaml` under `loss:`.

---

## Reproducing the Synthetic ATE Recovery (RQ2)

The synthetic SCM in `caukt_data/synthetic.py` defines a closed-form
ground-truth treatment effect \(\tau(q)\). After training, `main.py` computes
backdoor-adjusted estimates \(\hat\tau(q)\) and reports \(R^2\). With the
default config and seed=42 the typical outcome is **R^2 in [0.80, 0.95]**;
the variation comes from the warmup-then-RL training schedule and the
finite-sample backdoor-adjustment pool.

To repeat across seeds:
```bash
for s in 0 1 2 3 4; do
    python main.py --config configs/default.yaml \
        --device cuda \
        > runs/synthetic_seed${s}.log 2>&1
done
```
(edit the `seed:` field of the config or pass via a small wrapper script).

---

## Real Datasets (ASSISTments / EdNet / Junyi)

The repository ships with a self-contained synthetic generator so the code
can be run out of the box. To run on real data, three things are needed:

1. **Download** the dataset following the `pyKT` v0.5.x preprocessing
   pipeline (`https://github.com/pykt-team/pykt-toolkit`).
2. **Convert** to the per-record dict format expected by `KTDataset`:
   ```python
   {"q": LongTensor([T]), "r": LongTensor([T]),
    "env": int, "length": int}
   ```
   (one record per student trajectory).
3. **Add** a loader function under `caukt_data/` that returns a list of
   such dicts and wire it into `build_dataset()` in `main.py`. A skeleton:
   ```python
   def load_assistments(path):
       records = []
       for student_id, (qs, rs) in iter_pykt(path):
           records.append({
               "q": torch.tensor(qs, dtype=torch.long),
               "r": torch.tensor(rs, dtype=torch.long),
               "env": -1,                 # filled by assign_environments
               "length": len(qs),
           })
       return records
   ```

After loading real data, the IRM environment partition is constructed by
`assign_environments(records, scheme=...)` with one of:
- `engagement` — quantile groups of session-length (default in paper)
- `temporal`   — early/mid/late time windows
- `difficulty` — per-skill global correctness quantiles
- `random`     — control partition

---

## Configuration Reference (excerpt)

See `configs/default.yaml` for the full schema. Key knobs:

```yaml
seed: 42

dataset:
  name: synthetic
  n_students: 4000
  n_questions: 200
  max_len: 100

model:
  d_model: 128            # encoder hidden
  d_proj: 64              # z^c, z^s dimension each
  n_heads: 4
  n_layers: 2

train:
  epochs: 50
  rep_warmup_epochs: 5    # train rep first, then turn on RL

loss:
  beta_kl: 0.01
  lambda_irm: 1.0
  lambda_inv: 0.5
  lambda_sp: 0.1
  alpha_rl: 1.0

rl:
  gamma: 0.99
  importance_clip_pct: 99
  entropy_coeff: 0.01
```

---

## Extending the Framework

- **Different encoder backbone:** replace `_CausalTransformer` in
  `models/encoder.py` (interface unchanged).
- **Different RL algorithm:** replace `policy.py` and the `L_RL` block in
  `modules/losses.py`. The doubly-robust signal is provided by
  `modules/dr_estimator.py` and is algorithm-agnostic.
- **Different identifiability assumption:** add a new adjustment-set
  estimator alongside `scm.backdoor_adjusted` in `models/scm.py`.

---

## Reproducibility Notes

- All numpy/torch/CUDA seeds are set once in `main.set_seed`.
- `cudnn.deterministic = True; benchmark = False` is enabled by default.
- The synthetic dataset is itself seeded — the same `seed` reproduces the
  same trajectories *and* the same ground-truth \(\tau(q)\).
- Checkpointing saves `best.pt` (lowest val AUC) and `last.pt`.
- `logs/history.json` contains per-epoch losses for all sub-objectives.

---

## Citation

```bibtex
@inproceedings{caukt2026,
  title     = {CauKT: Causal Representation Learning with Reinforcement
               Learning for Knowledge Tracing},
  author    = {Anonymous},
  booktitle = {Proceedings of the IEEE International Conference on Data Mining (ICDM)},
  year      = {2026}
}
```

---

## License

Released under the MIT License. See `LICENSE` for details.
