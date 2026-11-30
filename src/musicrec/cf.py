"""Collaborative filtering on a many-users x albums rating matrix.

Ratings are z-scored per user, so the model learns relative preference rather than how
generous each rater is. A new listener is "folded in" without retraining: their vector is
a ridge regression of their ratings onto the frozen item factors, which takes milliseconds
and is how the system keeps learning from every new rating.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


def zscore_by_user(r: pd.DataFrame, min_sd: float = 5.0) -> pd.DataFrame:
    g = r.groupby("user")["rating"]
    return r.assign(z=((r["rating"] - g.transform("mean")) / g.transform("std").fillna(min_sd).clip(lower=min_sd)).astype(np.float32))


class MF(nn.Module):
    def __init__(self, n_users: int, n_items: int, d: int = 64):
        super().__init__()
        self.p = nn.Embedding(n_users, d)
        self.q = nn.Embedding(n_items, d)
        self.b = nn.Embedding(n_items, 1)
        nn.init.normal_(self.p.weight, std=0.05)
        nn.init.normal_(self.q.weight, std=0.05)
        nn.init.zeros_(self.b.weight)

    def forward(self, u, i):
        return (self.p(u) * self.q(i)).sum(-1) + self.b(i).squeeze(-1)


def train_mf(r: pd.DataFrame, n_users: int, n_items: int, d: int = 64, epochs: int = 30, lr: float = 5e-3,
             l2: float = 0.03, batch: int = 16384, val_frac: float = 0.03, seed: int = 0, verbose: bool = True):
    """Fit MF on rows with columns user, item, z. Returns (item factors, item bias, model)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    u = torch.from_numpy(r["user"].to_numpy(np.int64))
    i = torch.from_numpy(r["item"].to_numpy(np.int64))
    z = torch.from_numpy(r["z"].to_numpy(np.float32))
    perm = rng.permutation(len(r))
    n_val = int(len(r) * val_frac)
    va, tr = torch.from_numpy(perm[:n_val]), torch.from_numpy(perm[n_val:])
    model = MF(n_users, n_items, d)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state = 1e9, None
    for ep in range(epochs):
        model.train()
        order = tr[torch.randperm(len(tr))]
        for k in range(0, len(order), batch):
            b = order[k : k + batch]
            pred = model(u[b], i[b])
            reg = model.p(u[b]).pow(2).sum(-1).mean() + model.q(i[b]).pow(2).sum(-1).mean() + model.b(i[b]).pow(2).mean()
            loss = nn.functional.mse_loss(pred, z[b]) + l2 * reg
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = nn.functional.mse_loss(model(u[va], i[va]), z[va]).sqrt().item()
        if verbose and (ep % 5 == 0 or ep == epochs - 1):
            print(f"epoch {ep:2d}  val rmse {val:.4f}", flush=True)
        if val < best - 1e-4:
            best, best_state = val, {k: v.clone() for k, v in model.state_dict().items()}
        elif ep > 8 and val > best + 0.01:
            break
    model.load_state_dict(best_state)
    return model.q.weight.detach().numpy().copy(), model.b.weight.detach().numpy()[:, 0].copy(), model


def fold_in(Q: np.ndarray, y: np.ndarray, alpha: float = 3.0) -> tuple[np.ndarray, float]:
    """A new listener's vector and offset from their ratings y of the items whose factors are the rows of Q."""
    mu = float(y.mean())
    A = Q.T @ Q + alpha * np.eye(Q.shape[1], dtype=np.float32)
    return np.linalg.solve(A, Q.T @ (y - mu)), mu
