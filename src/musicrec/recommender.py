"""Per-listener scoring on top of the shared item vectors.

The shared model knows albums; a listener is just a small weight vector over the album-vector
space, refit from their feedback log in a few milliseconds. That refit is the whole of
"continuous learning": append an event, call fit(), every album in the catalogue is rescored.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from . import feedback
from .load import ROOT

MODELS = ROOT / "data" / "models"
TRACK_ITEMS = ROOT / "data" / "processed" / "track_items.csv"  # dz_track -> catalogue item, written by queue builders
EXTRA_ITEMS = MODELS / "extra_items.parquet"  # item id, Deezer album, artist, title, year, kind for rows past the core
EXTRA_VECTORS = MODELS / "extra_vectors.npy"


def available(tag: str = "prod") -> bool:
    return (MODELS / f"hybrid_{tag}.npz").exists()


class Recommender:
    def __init__(self, user: str = "default", tag: str = "prod"):
        V = np.load(MODELS / f"hybrid_{tag}.npz")["full"].astype(np.float32)
        self.n_core = len(V)  # albums that have ratings in the training data
        self.mu, self.sd = V.mean(0), V.std(0) + 1e-6
        if EXTRA_VECTORS.exists():  # releases outside the rating data, placed by the text tower alone
            V = np.concatenate([V, np.load(EXTRA_VECTORS).astype(np.float32)])
        self.V = (V - self.mu) / self.sd
        self.user = user
        self.n_signals = 0
        self.w = np.zeros(self.V.shape[1], np.float32)
        self.b = 6.5
        self.fit()

    def labels(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(items, targets on the 1-10 scale, weights) from everything the listener has told us."""
        track_item = {}
        if TRACK_ITEMS.exists():
            t = pd.read_csv(TRACK_ITEMS).dropna()
            track_item = dict(zip(t.dz_track.astype(int), t["item"].astype(int)))
        acc: dict[int, list[tuple[float, float]]] = {}
        for key, (target, weight) in feedback.labels(self.user).items():
            kind, _, ident = key.partition(":")
            item = int(ident) if kind == "aoty" else track_item.get(int(ident)) if kind == "track" else None
            if item is not None and 0 <= item < len(self.V):
                acc.setdefault(item, []).append((target, weight))
        items = np.fromiter(acc, dtype=np.int64, count=len(acc))
        w = np.array([sum(x[1] for x in v) for v in acc.values()], np.float32)
        y = np.array([sum(x[0] * x[1] for x in v) for v in acc.values()], np.float32) / np.maximum(w, 1e-6)
        return items, y, np.minimum(w, 1.0)

    def fit(self) -> "Recommender":
        items, y, w = self.labels()
        self.n_signals = len(items)
        if len(items) >= 20:
            m = RidgeCV(alphas=np.logspace(-1, 4, 21)).fit(self.V[items], y, sample_weight=w)
            self.w, self.b = m.coef_.astype(np.float32), float(m.intercept_)
        self.rated = set(items.tolist())
        fav = y >= 8
        self.fav_items, self.fav_y = items[fav], y[fav]
        return self

    def nearest_favourites(self, items, k: int = 2) -> list[list[int]]:
        """For each item, the listener's highly rated albums whose vectors point the same way.
        The model's own answer to 'why this?': no text generation involved."""
        if not len(self.fav_items):
            return [[] for _ in items]
        unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
        q, f = unit(self.V[np.asarray(items, dtype=np.int64)][:, :-1]), unit(self.V[self.fav_items][:, :-1])
        sims = q @ f.T
        top = np.argsort(-sims, axis=1)[:, :k]
        return [[int(self.fav_items[j]) for j in row] for row in top]

    def predict(self, items=None) -> np.ndarray:
        V = self.V if items is None else self.V[np.asarray(items, dtype=np.int64)]
        return V @ self.w + self.b


def shrink(pred, n, centre: float, k: float = 15.0, unknown: float = 0.7):
    """Pull a prediction towards the listener's average when few people have rated the album.

    A vector learned from 19 enthusiastic raters is much less certain than one learned from 900.
    `n` is the number of community ratings (NaN when the album has none and was placed by the
    text tower, in which case a fixed factor applies).
    """
    n = np.asarray(n, dtype=np.float64)
    f = np.where(np.isnan(n), unknown, n / (n + k))
    return centre + (np.asarray(pred) - centre) * f
