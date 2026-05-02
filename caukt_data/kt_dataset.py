"""Generic KT dataset wrapper and padded collate for variable-length sequences."""
from __future__ import annotations
import torch
from torch.utils.data import Dataset


class KTDataset(Dataset):
    """Wraps a list of (q, r, env) records into a torch Dataset.

    Expects each record to be a dict with keys: 'q' (Long[T]), 'r' (Long[T]),
    'env' (int), 'length' (int).
    """

    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        return self.records[idx]


def collate_kt(batch, pad_q: int, max_len: int):
    """Right-pad a batch of variable-length KT sequences."""
    B = len(batch)
    L = min(max_len, max(item["length"] for item in batch))
    q = torch.full((B, L), pad_q, dtype=torch.long)
    r = torch.zeros((B, L), dtype=torch.long)
    mask = torch.ones((B, L), dtype=torch.bool)  # True = pad
    env = torch.zeros((B,), dtype=torch.long)
    length = torch.zeros((B,), dtype=torch.long)

    for i, item in enumerate(batch):
        T = min(L, item["length"])
        q[i, :T] = item["q"][:T]
        r[i, :T] = item["r"][:T]
        mask[i, :T] = False
        env[i] = item["env"]
        length[i] = T

    return {"q": q, "r": r, "pad_mask": mask, "env": env, "length": length}
