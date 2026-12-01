"""Collaborative model learned from listening behaviour (who played what, how much).

Albums and tracks are items in one shared space, trained against the same listener embeddings:
a listener who plays an album and a listener who plays one of its tracks pull both towards
themselves. That shared space is what lets a taste vector fitted on album ratings score
individual songs.

Objective: logistic loss on observed (listener, item) pairs, weighted by how much they listened,
against randomly sampled items of the same kind as negatives.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class ImplicitMF(nn.Module):
    def __init__(self, n_users: int, n_items: int, d: int = 64, sparse: bool = False):
        super().__init__()
        self.users = nn.Embedding(n_users, d, sparse=sparse)
        self.items = nn.Embedding(n_items, d, sparse=sparse)
        self.bias = nn.Embedding(n_items, 1, sparse=sparse)
        nn.init.normal_(self.users.weight, std=0.1)
        nn.init.normal_(self.items.weight, std=0.1)
        nn.init.zeros_(self.bias.weight)

    def forward(self, u, i):
        return (self.users(u) * self.items(i)).sum(-1) + self.bias(i).squeeze(-1)


def train(u: np.ndarray, i: np.ndarray, plays: np.ndarray, n_users: int, n_items: int, segments: list[tuple[int, int]],
          d: int = 64, epochs: int = 6, batch: int = 1 << 18, negatives: int = 4, lr: float = 0.01, l2: float = 1e-6,
          dev: str = "cpu", seed: int = 0, verbose: bool = True, sparse: bool = False, on_epoch=None,
          neg_power: float = 0.0, neg_mix: float = 0.5, user_group: np.ndarray | None = None,
          group_items: list[np.ndarray] | None = None) -> ImplicitMF:
    """u, i, plays: one row per (listener, item) pair. `segments` are the [start, end) item-id ranges
    of each item kind (albums, tracks); negatives for a pair are drawn from the pair's own segment.

    `user_group` (a small integer per listener) with `group_items` (for each group, the items its listeners could
    have played) narrows that further: a listening history that ends in 2013 says nothing about music released
    later, so later music must not be offered to it as something the listener passed over."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(u)
    n_val = min(n // 100, 500_000)
    val_idx = rng.choice(n, n_val, replace=False)
    # int32 ids and half-precision weights on the device, no stored permutation: billions of pairs must fit next
    # to the embeddings
    U = torch.from_numpy(np.asarray(u, dtype=np.int32)).to(dev)
    I = torch.from_numpy(np.asarray(i, dtype=np.int32)).to(dev)
    W = torch.empty(n, dtype=torch.float16, device=dev)
    for a in range(0, n, 1 << 27):
        W[a : a + (1 << 27)] = torch.from_numpy((1.0 + np.log1p(plays[a : a + (1 << 27)].astype(np.float32))).astype(np.float16)).to(dev)
    W[torch.from_numpy(val_idx).to(dev)] = 0.0  # held-out pairs carry no weight in training
    lo = torch.zeros(n_items, dtype=torch.int64)
    hi = torch.zeros(n_items, dtype=torch.int64)
    for a, b in segments:
        lo[a:b], hi[a:b] = a, b
    lo, hi = lo.to(dev), hi.to(dev)
    va = torch.from_numpy(val_idx).to(dev)
    steps = max(1, (n - n_val) // batch)

    # with millions of items only the rows a batch touches should be updated
    model = ImplicitMF(n_users, n_items, d, sparse=sparse).to(dev)
    opt = (torch.optim.SparseAdam if sparse else torch.optim.Adam)(list(model.parameters()), lr=lr)

    # Uniformly random negatives are almost all obscure once there are millions of items, which teaches popularity
    # and little else. With neg_power > 0 a share (neg_mix) of each pair's negatives is drawn in proportion to
    # listeners ** neg_power instead, so the model has to tell well-known items apart from one another.
    pools, seg_of, POOL = None, None, 1 << 24
    if neg_power > 0:
        counts = torch.bincount(I.long(), minlength=n_items).float()
        seg_of = torch.zeros(n_items, dtype=torch.int64, device=dev)
        for k, (a, b) in enumerate(segments):
            seg_of[a:b] = k

        def refresh_pools():
            return torch.stack([a + torch.multinomial(counts[a:b].pow(neg_power) + 1e-9, POOL, replacement=True) for a, b in segments])

        pools = refresh_pools()

    cand = None
    if user_group is not None:  # one flat table of candidates, a slice of it per (group, segment)
        seg_id = torch.zeros(n_items, dtype=torch.int64, device=dev)
        for k, (a, b) in enumerate(segments):
            seg_id[a:b] = k
        G = torch.from_numpy(np.asarray(user_group, dtype=np.int64)).to(dev)
        parts = [np.asarray(it, dtype=np.int64)[(it >= a) & (it < b)] for it in group_items for a, b in segments]
        sizes = np.array([len(x) for x in parts])
        cand = torch.from_numpy(np.concatenate(parts)).to(dev)
        c_off, c_len = torch.from_numpy(np.cumsum(sizes) - sizes).to(dev), torch.from_numpy(sizes).to(dev)

    def sample_neg(pos: torch.Tensor, k: int, who: torch.Tensor | None = None) -> torch.Tensor:
        if cand is not None:
            part = G[who] * len(segments) + seg_id[pos]
            size = c_len[part].unsqueeze(1)
            return cand[c_off[part].unsqueeze(1) + (torch.rand(len(pos), k, device=dev) * size).long().clamp_max(size - 1)]
        span = (hi[pos] - lo[pos]).unsqueeze(1)
        uni = lo[pos].unsqueeze(1) + (torch.rand(len(pos), k, device=dev) * span).long().clamp_max(n_items - 1)
        k_pop = round(k * neg_mix) if pools is not None else 0
        if not k_pop:
            return uni
        pop = pools[seg_of[pos].unsqueeze(1), torch.randint(0, POOL, (len(pos), k_pop), device=dev)]
        return torch.cat([pop, uni[:, : k - k_pop]], 1)

    def auc() -> float:
        model.eval()
        with torch.no_grad():
            uv, iv = U[va].long(), I[va].long()
            pos = model(uv, iv)
            neg = model(uv, sample_neg(iv, 1, uv).squeeze(1))
        model.train()
        return float((pos > neg).float().mean())

    for ep in range(epochs):
        total = 0.0
        for _ in range(steps):
            b = torch.randint(0, n, (batch,), device=dev)
            ub, ib, wb = U[b].long(), I[b].long(), W[b].float()
            neg = sample_neg(ib, negatives, ub)
            pu = model.users(ub)
            pos = (pu * model.items(ib)).sum(-1) + model.bias(ib).squeeze(-1)
            ns = (pu.unsqueeze(1) * model.items(neg)).sum(-1) + model.bias(neg).squeeze(-1)
            live = (wb > 0).float()
            loss = (wb * nn.functional.softplus(-pos)).sum() / live.sum() + (nn.functional.softplus(ns).sum(1) * live).sum() / live.sum() \
                + l2 * (pu.pow(2).sum() + model.items(ib).pow(2).sum()) / len(b)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        if verbose:
            print(f"epoch {ep}  loss {total / steps:.4f}  held-out pairs ranked above a random item: {auc():.4f}", flush=True)
        if pools is not None:
            pools = refresh_pools()
        if on_epoch is not None:  # e.g. save a checkpoint, so a long run that is interrupted still leaves a model
            on_epoch(model, ep)
    return model.eval()
