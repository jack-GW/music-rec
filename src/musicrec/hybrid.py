"""Hybrid collaborative model: a content tower over LLM knowledge embeddings plus a per-item residual.

    item vector  q_i = tower(e_i) + delta_i          e_i: frozen text embedding of "Artist - Title (year kind)"
    prediction   z_ui = <p_u, q_i> + b_i             z: rating z-scored per user

`delta_i` is a free vector learned from that item's ratings and pulled towards zero, so heavily
rated albums get a precise collaborative vector while an album nobody has rated still gets a
sensible one from the tower alone. During training the residual is randomly dropped, which
forces the tower to stand on its own. That is what lets the model score any release in any
catalogue, not just the ones in the rating data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Hybrid(nn.Module):
    def __init__(self, n_users: int, n_items: int, d_in: int, d: int = 64, h: int = 1024, p: float = 0.2):
        super().__init__()
        self.d = d
        self.users = nn.Embedding(n_users, d)
        self.tower = nn.Sequential(
            nn.Dropout(0.1), nn.Linear(d_in, h), nn.GELU(), nn.Dropout(p),
            nn.Linear(h, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, d + 1),
        )
        self.delta = nn.Embedding(n_items, d + 1)
        nn.init.normal_(self.users.weight, std=0.05)
        nn.init.zeros_(self.delta.weight)

    def content(self, e: torch.Tensor) -> torch.Tensor:
        """(q, b) stacked as d+1 columns, from text embeddings alone."""
        return self.tower(e)

    def forward(self, u, i, e, drop: float = 0.0):
        out = self.tower(e)
        dl = self.delta(i)
        if self.training and drop > 0:
            dl = dl * (torch.rand(len(i), 1, device=dl.device) > drop)
        out = out + dl
        return (self.users(u) * out[:, :-1]).sum(-1) + out[:, -1], dl


def train(r: pd.DataFrame, E: np.ndarray, n_users: int, cold_items: np.ndarray | None = None, d: int = 64,
          epochs: int = 12, lr: float = 2e-3, l2_user: float = 0.03, l2_delta: float = 0.3, drop: float = 0.5,
          batch: int = 8192, seed: int = 0, dev: str | None = None, verbose: bool = True,
          blocks: list[tuple[int, int]] | None = None, block_drop: float | list[float] = 0.0) -> Hybrid:
    """r: user, item, z.  E: (n_items, d_in) tower inputs, row = item id.

    Items in `cold_items` are removed from training and used to measure cold-start error
    (prediction from the tower alone on albums the model has never seen a rating for).

    `blocks` are column ranges of E holding different kinds of evidence about an item (its name, who listens
    to it). With `block_drop` (one probability, or one per block) each is zeroed at random during training,
    never all at once, so one tower can place an item from whichever kinds it has.
    """
    dev = dev or device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Et = torch.from_numpy(E).to(dev)
    cold = np.zeros(len(E), bool)
    if cold_items is not None:
        cold[cold_items] = True
    is_cold = cold[r["item"].to_numpy()]
    rc, rw = r[is_cold], r[~is_cold]
    perm = rng.permutation(len(rw))
    n_val = int(len(rw) * 0.02)
    t = lambda a, dt: torch.from_numpy(a.astype(dt)).to(dev)
    U, I, Z = t(rw["user"].to_numpy(), np.int64), t(rw["item"].to_numpy(), np.int64), t(rw["z"].to_numpy(), np.float32)
    va, tr = torch.from_numpy(perm[:n_val]).to(dev), torch.from_numpy(perm[n_val:]).to(dev)
    Uc, Ic, Zc = t(rc["user"].to_numpy(), np.int64), t(rc["item"].to_numpy(), np.int64), t(rc["z"].to_numpy(), np.float32)

    model = Hybrid(n_users, len(E), E.shape[1], d).to(dev)
    opt = torch.optim.AdamW([
        {"params": model.tower.parameters(), "weight_decay": 0.05},
        {"params": list(model.users.parameters()) + list(model.delta.parameters()), "weight_decay": 0.0},
    ], lr=lr)
    steps = epochs * (len(tr) // batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)

    def rmse(u, i, z, content_only: bool) -> float:
        model.eval()
        se, n = 0.0, 0
        with torch.no_grad():
            for k in range(0, len(z), 32768):
                uu, ii = u[k : k + 32768], i[k : k + 32768]
                out = model.tower(Et[ii].float())
                if not content_only:
                    out = out + model.delta(ii)
                pred = (model.users(uu) * out[:, :-1]).sum(-1) + out[:, -1]
                se += (pred - z[k : k + 32768]).pow(2).sum().item()
                n += len(uu)
        return (se / max(n, 1)) ** 0.5

    for ep in range(epochs):
        model.train()
        order = tr[torch.randperm(len(tr), device=dev)]
        for k in range(0, len(order), batch):
            b = order[k : k + batch]
            e = Et[I[b]].float()
            if blocks and np.max(block_drop) > 0:
                keep = torch.rand(len(b), len(blocks), device=dev) > torch.as_tensor(block_drop, device=dev)
                keep[keep.sum(1) == 0] = True
                for k, (c0, c1) in enumerate(blocks):
                    e[:, c0:c1] *= keep[:, k : k + 1]
            pred, dl = model(U[b], I[b], e, drop)
            loss = nn.functional.mse_loss(pred, Z[b]) + l2_user * model.users(U[b]).pow(2).sum(-1).mean() \
                + l2_delta * dl.pow(2).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if verbose:
            msg = f"epoch {ep:2d}  warm rmse {rmse(U[va], I[va], Z[va], False):.4f}  warm content-only {rmse(U[va], I[va], Z[va], True):.4f}"
            if len(Zc):
                msg += f"  cold rmse {rmse(Uc, Ic, Zc, True):.4f}"
            print(msg, flush=True)
    return model.eval()


@torch.no_grad()
def item_vectors(model: Hybrid, E: np.ndarray, items: np.ndarray | None = None, batch: int = 8192) -> np.ndarray:
    """(n, d+1) item vectors [q | b]. With `items` (ids known to the model) the learned residual is
    added; without, the vectors come from the tower alone, for releases outside the rating data."""
    dev = next(model.parameters()).device
    out = []
    for k in range(0, len(E), batch):
        v = model.tower(torch.from_numpy(E[k : k + batch]).to(dev).float())
        if items is not None:
            v = v + model.delta(torch.from_numpy(items[k : k + batch].astype(np.int64)).to(dev))
        out.append(v.cpu().numpy())
    return np.concatenate(out)
