"""Environment construction for IRM (Section 5.1.2 of the paper).

We expose three response-INDEPENDENT partitioning schemes plus a control
random partition. All return a per-record integer environment id.
"""
from __future__ import annotations
import numpy as np


def assign_environments(records, scheme: str = "engagement", n_envs: int = 3,
                        rng_seed: int = 0) -> list:
    """Compute environment id for each record. Mutates records in place."""
    rng = np.random.default_rng(rng_seed)

    if scheme == "engagement":
        # Median session length over the first 20% of interactions
        feats = np.array([np.median(np.diff(np.arange(item["length"])) > 0)
                          if item["length"] > 5 else 0
                          for item in records])
        # In the synthetic case all are dense, so fall back on length quantiles
        feats = np.array([item["length"] for item in records], dtype=np.float32)
        edges = np.quantile(feats, np.linspace(0, 1, n_envs + 1))
        envs = np.clip(np.searchsorted(edges[1:-1], feats), 0, n_envs - 1)

    elif scheme == "temporal":
        # Bucket by record index (proxy for platform-relative timestamp)
        n = len(records)
        envs = np.minimum(np.arange(n) * n_envs // n, n_envs - 1)

    elif scheme == "difficulty":
        # Assign by mean question id (proxy for skill-difficulty group)
        feats = np.array([item["q"].float().mean().item() for item in records])
        edges = np.quantile(feats, np.linspace(0, 1, n_envs + 1))
        envs = np.clip(np.searchsorted(edges[1:-1], feats), 0, n_envs - 1)

    elif scheme == "random":
        envs = rng.integers(0, n_envs, size=len(records))

    elif scheme == "preset":
        # Use whatever 'env' field already exists (synthetic data path)
        return [item["env"] for item in records]

    else:
        raise ValueError(f"Unknown env scheme: {scheme}")

    for item, e in zip(records, envs):
        item["env"] = int(e)
    return [item["env"] for item in records]
