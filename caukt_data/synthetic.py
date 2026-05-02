"""Synthetic data generator with a known SCM for KT.

The synthetic generator is the only data source guaranteed to ground-truth
treatment effects \tau(q) (used in RQ2/Fig. 3 ATE recovery). It produces:

    - student trajectories (q_t, r_t)
    - per-student environment label (cohort)
    - per-question ground-truth treatment effect tau(q)

The SCM is:
    z_0 ~ N(0, I)                                  initial knowledge
    z_t = tanh(W_z z_{t-1} + U_q[q_t] + eps_z)     latent dynamics
    p(r_t = 1 | z_t, q_t) = sigmoid(<z_t, V_q[q_t]> + b_q[q_t] + e_q)
where e_q is a cohort-specific shortcut:
    e_q ~ N(c_e * shortcut(q), 0.1)                shortcut bias per env
"""
from __future__ import annotations
import math
import numpy as np
import torch
from torch.utils.data import Dataset


class _SCMParams:
    """Frozen ground-truth SCM parameters (numpy)."""

    def __init__(self, n_questions: int, n_concepts: int, d_z: int, n_envs: int, rng: np.random.Generator):
        self.n_questions = n_questions
        self.n_concepts = n_concepts
        self.d_z = d_z
        self.n_envs = n_envs

        self.W_z = rng.normal(0, 0.3 / math.sqrt(d_z), size=(d_z, d_z))
        self.U_q = rng.normal(0, 0.5, size=(n_questions, d_z))
        self.V_q = rng.normal(0, 0.5, size=(n_questions, d_z))
        self.b_q = rng.normal(0, 0.3, size=(n_questions,))

        # Difficulty per question (used to define ground-truth tau(q))
        self.difficulty = rng.uniform(-1.5, 1.5, size=(n_questions,))

        # Per-environment shortcut bias on the response. Shortcut depends on
        # question difficulty -> spurious correlation with response.
        self.env_shortcut = rng.normal(0, 0.6, size=(n_envs,))

    def true_tau(self) -> np.ndarray:
        """Ground-truth average causal effect tau(q) of selecting q.

        Defined as the average response improvement under do(Q=q) relative to
        the marginal response. Computed analytically from the linear
        approximation of the SCM around z=0 (small-effect regime that the
        ATE-recovery experiment in the paper operates in).
        """
        # E[r | do(q)] - E[r | do(q')] reduces to <V_q, U_q'> + b_q - b_{q'}
        # over a uniform reference q'. Using small-noise linearization.
        linear = (self.V_q * self.U_q).sum(axis=-1) + self.b_q
        return linear - linear.mean()


class SyntheticKTDataset(Dataset):
    """Synthetic KT dataset with a known underlying SCM."""

    def __init__(self,
                 n_students: int = 4000,
                 n_questions: int = 200,
                 n_concepts: int = 20,
                 max_len: int = 100,
                 min_len: int = 10,
                 n_envs: int = 3,
                 d_z: int = 16,
                 seed: int = 0):
        rng = np.random.default_rng(seed)
        self.params = _SCMParams(n_questions, n_concepts, d_z, n_envs, rng)
        self.n_questions = n_questions
        self.n_concepts = n_concepts
        self.max_len = max_len
        self.n_envs = n_envs

        sequences = []
        env_ids = []
        # Per-question concept mapping (random; concepts are observed metadata)
        self.q2c = rng.integers(0, n_concepts, size=n_questions)

        for sid in range(n_students):
            T = int(rng.integers(min_len, max_len + 1))
            env = int(rng.integers(0, n_envs))
            shortcut = self.params.env_shortcut[env]

            z = rng.normal(0, 0.3, size=d_z)
            qs = np.empty(T, dtype=np.int64)
            rs = np.empty(T, dtype=np.int64)

            for t in range(T):
                # Behavior policy: noisy difficulty matching to current ability
                ability = float(np.dot(z, np.ones(d_z) / math.sqrt(d_z)))
                logit_q = -np.abs(self.params.difficulty - ability)  # easy match
                logit_q += rng.normal(0, 0.4, size=n_questions)
                q = int(np.argmax(logit_q))

                # Latent dynamics
                z = np.tanh(self.params.W_z @ z + self.params.U_q[q] +
                            rng.normal(0, 0.2, size=d_z))

                # Response with cohort shortcut
                logit_r = float(np.dot(z, self.params.V_q[q]) +
                                self.params.b_q[q] +
                                shortcut * self.params.difficulty[q])
                p = 1.0 / (1.0 + math.exp(-logit_r))
                r = int(rng.random() < p)

                qs[t] = q
                rs[t] = r

            sequences.append((qs, rs))
            env_ids.append(env)

        self.sequences = sequences
        self.env_ids = np.array(env_ids, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        qs, rs = self.sequences[idx]
        return {
            "q": torch.from_numpy(qs).long(),
            "r": torch.from_numpy(rs).long(),
            "env": int(self.env_ids[idx]),
            "length": int(len(qs)),
        }


def generate_scm_eval_set(dataset: SyntheticKTDataset, n_eval_questions: int = 60,
                          rng_seed: int = 1) -> tuple:
    """Pick a fixed subset of questions and return their ground-truth tau(q).

    Used by `evaluation/ate.py` to compute R^2 between estimated and true tau.
    """
    rng = np.random.default_rng(rng_seed)
    qs = rng.choice(dataset.n_questions, size=n_eval_questions, replace=False)
    tau_true = dataset.params.true_tau()[qs]
    return qs.astype(np.int64), tau_true.astype(np.float32)
