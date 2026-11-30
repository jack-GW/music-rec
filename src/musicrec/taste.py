"""Per-listener taste models on top of frozen track embeddings.

An album is a set of track vectors. Every model exposes fit(albums, y) / predict(albums)
where `albums` is a list of (n_tracks, d) arrays, so models are swappable in evaluation.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import RidgeCV


def mean_pool(albums: list[np.ndarray]) -> np.ndarray:
    return np.stack([a.astype(np.float32).mean(0) for a in albums])


class MeanBaseline:
    def fit(self, albums, y, side=None):
        self.mu = float(np.mean(y))
        return self

    def predict(self, albums, side=None):
        return np.full(len(albums), self.mu)


class Ridge:
    """Ridge regression on mean-pooled embeddings (+ optional side features)."""

    def _x(self, albums, side):
        x = mean_pool(albums)
        return x if side is None else np.hstack([x, side])

    def fit(self, albums, y, side=None):
        self.m = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(self._x(albums, side), y)
        return self

    def predict(self, albums, side=None):
        return self.m.predict(self._x(albums, side))


class KNN:
    """Similarity-weighted average rating of the k nearest rated albums."""

    def __init__(self, k: int = 15):
        self.k = k

    def fit(self, albums, y, side=None):
        x = mean_pool(albums)
        self.x = x / np.linalg.norm(x, axis=1, keepdims=True)
        self.y = np.asarray(y, dtype=np.float32)
        return self

    def predict(self, albums, side=None):
        q = mean_pool(albums)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        s = q @ self.x.T
        idx = np.argsort(-s, axis=1)[:, : self.k]
        w = np.take_along_axis(s, idx, 1)
        w = np.exp((w - w.max(1, keepdims=True)) * 20)
        return (w * self.y[idx]).sum(1) / w.sum(1)


class _Net(nn.Module):
    """Scores each track, then attention-pools track scores into an album score.

    Track-level scores are a first-class output, so song thumbs can supervise the same network.
    """

    def __init__(self, d: int, side: int, h: int = 256, p: float = 0.3):
        super().__init__()
        self.inp = nn.Dropout(0.1)
        self.body = nn.Sequential(nn.Linear(d + side, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h), nn.GELU(), nn.Dropout(p))
        self.score = nn.Linear(h, 1)
        self.attn = nn.Linear(h, 1)
        self.skip = nn.Linear(d + side, 1)

    def track_scores(self, x, side):
        if side is not None:
            x = torch.cat([x, side[:, None, :].expand(-1, x.shape[1], -1)], -1)
        x = self.inp(x)
        h = self.body(x)
        return (self.score(h) + self.skip(x)).squeeze(-1), self.attn(h).squeeze(-1)

    def forward(self, x, mask, side=None):
        s, a = self.track_scores(x, side)
        a = a.masked_fill(~mask, -1e9).softmax(-1)
        return (s * a).sum(-1)


def _pad(albums: list[np.ndarray], n_max: int = 5):
    d = albums[0].shape[1]
    x = np.zeros((len(albums), n_max, d), dtype=np.float32)
    m = np.zeros((len(albums), n_max), dtype=bool)
    for i, a in enumerate(albums):
        k = min(len(a), n_max)
        x[i, :k], m[i, :k] = a[:k], True
    return torch.from_numpy(x), torch.from_numpy(m)


class TasteNet:
    """Small ensemble of track-set networks trained with regression + pairwise ranking loss."""

    def __init__(self, n_models: int = 5, epochs: int = 100, lr: float = 1e-3, wd: float = 0.05, h: int = 256,
                 p: float = 0.3, rank_weight: float = 0.5, seed: int = 0):
        self.__dict__.update(n_models=n_models, epochs=epochs, lr=lr, wd=wd, h=h, p=p, rank_weight=rank_weight, seed=seed)
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"  # nets this small train slower on MPS than CPU

    def fit(self, albums, y, side=None, weight=None):
        x, m = (t.to(self.dev) for t in _pad(albums))
        wt = torch.ones(len(y)) if weight is None else torch.as_tensor(np.asarray(weight, dtype=np.float32))
        wt = (wt / wt.mean()).to(self.dev)
        y = np.asarray(y, dtype=np.float32)
        self.mu, self.sd = float(y.mean()), float(y.std() + 1e-6)
        yt = torch.from_numpy((y - self.mu) / self.sd).to(self.dev)
        st = None if side is None else torch.from_numpy(side.astype(np.float32)).to(self.dev)
        self.nets = []
        for k in range(self.n_models):
            torch.manual_seed(self.seed * 100 + k)
            net = _Net(x.shape[-1], 0 if st is None else st.shape[1], self.h, self.p).to(self.dev)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr * 3, total_steps=self.epochs)
            net.train()
            for _ in range(self.epochs):
                # track dropout: randomly hide tracks so the net cannot lean on one preview
                keep = m & ((torch.rand(m.shape, device=self.dev) > 0.3) | (m.sum(1, keepdim=True) <= 1))
                keep = torch.where(keep.any(1, keepdim=True), keep, m)
                pred = net(x, keep, st)
                loss = (nn.functional.smooth_l1_loss(pred, yt, reduction="none") * wt).mean()
                if self.rank_weight:
                    i = torch.randint(0, len(yt), (4096,), device=self.dev)
                    j = torch.randint(0, len(yt), (4096,), device=self.dev)
                    sign = torch.sign(yt[i] - yt[j])
                    ok = sign != 0
                    pw = (wt[i] * wt[j])[ok]
                    loss = loss + self.rank_weight * (nn.functional.softplus(-(pred[i] - pred[j]) * sign)[ok] * pw).sum() / pw.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
            self.nets.append(net.eval())
        return self

    @torch.no_grad()
    def predict(self, albums, side=None, return_std: bool = False):
        x, m = (t.to(self.dev) for t in _pad(albums))
        st = None if side is None else torch.from_numpy(side.astype(np.float32)).to(self.dev)
        p = torch.stack([n(x, m, st) for n in self.nets]).cpu().numpy() * self.sd + self.mu
        return (p.mean(0), p.std(0)) if return_std else p.mean(0)

    @torch.no_grad()
    def predict_tracks(self, album: np.ndarray, side=None) -> np.ndarray:
        """Per-track scores on the rating scale, for song-level recommendations."""
        x = _pad([album], n_max=len(album))[0].to(self.dev)
        st = None if side is None else torch.from_numpy(side.astype(np.float32))[None].to(self.dev)
        return np.mean([n.track_scores(x, st)[0][0].cpu().numpy() for n in self.nets], 0) * self.sd + self.mu
