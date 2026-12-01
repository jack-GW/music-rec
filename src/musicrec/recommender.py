"""Per-listener scoring on top of the shared item vectors.

The shared model knows albums; a listener is just a small weight vector over the album-vector
space, refit from their feedback log in a few milliseconds. That refit is the whole of
"continuous learning": append an event, call fit(), every album in the catalogue is rescored.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold

from . import feedback
from .load import ROOT

MODELS = ROOT / "data" / "models"
TRACK_ITEMS = ROOT / "data" / "processed" / "track_items.csv"  # dz_track -> catalogue item, written by queue builders
EXTRA_ITEMS = MODELS / "extra_items.parquet"  # item id, Deezer album, artist, title, year, kind for rows past the core
EXTRA_VECTORS = MODELS / "extra_vectors.npy"


LINKS = ROOT / "data" / "processed" / "links.csv"  # feedback key -> the same release in each item space


def read_links() -> dict[str, dict]:
    """Feedback keys ("rym:123", "track:456") resolved to rows of each item space. Identity resolution lives
    here, outside the feedback log, so the log never has to change when a model or catalogue does."""
    if not LINKS.exists():
        return {}
    d = pd.read_csv(LINKS, dtype=str, keep_default_na=False)
    num = lambda v: int(v) if v else None
    return {k: {"aoty": num(a), "lb_album": num(b), "lb_track": num(c)} for k, a, b, c in zip(d.key, d.aoty, d.lb_album, d.lb_track)}


def write_links(rows: list[dict]) -> None:
    """Add or replace links. rows: {"key": ..., "aoty": int|None, "lb_album": int|None, "lb_track": int|None}."""
    cur = read_links()
    for r in rows:
        cur[r["key"]] = {k: r.get(k) for k in ("aoty", "lb_album", "lb_track")}
    s = lambda v: "" if v is None or (isinstance(v, float) and v != v) else str(int(v))
    LINKS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"key": k, "aoty": s(v["aoty"]), "lb_album": s(v["lb_album"]), "lb_track": s(v["lb_track"])} for k, v in cur.items()]).to_csv(LINKS, index=False)


def available(tag: str = "prod") -> bool:
    return (MODELS / f"hybrid_{tag}.npz").exists()


class TasteModel:
    """A listener's weight vector over one item space. Subclasses say which rows a feedback key points at."""

    def __init__(self, V: np.ndarray, user: str):
        self.V = V
        self.user = user
        self.n_signals = 0
        self.w = np.zeros(self.V.shape[1], np.float32)
        self.b = 6.5
        self.fit()

    def resolve(self, key: str, links: dict) -> int | None:
        raise NotImplementedError

    def labels(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(rows, targets on the 1-10 scale, weights) from everything the listener has told us."""
        links = read_links()
        acc: dict[int, list[tuple[float, float]]] = {}
        for key, (target, weight) in feedback.labels(self.user).items():
            row = self.resolve(key, links)
            if row is not None and 0 <= row < len(self.V):
                acc.setdefault(int(row), []).append((target, weight))
        items = np.fromiter(acc, dtype=np.int64, count=len(acc))
        w = np.array([sum(x[1] for x in v) for v in acc.values()], np.float32)
        y = np.array([sum(x[0] * x[1] for x in v) for v in acc.values()], np.float32) / np.maximum(w, 1e-6)
        return items, y, np.minimum(w, 1.0)

    def fit(self) -> "TasteModel":
        items, y, w = self.labels()
        self.n_signals = len(items)
        d = self.V.shape[1]
        self.x_mean, self.A_inv, self.noise, self.centre, self.cal = np.zeros(d), np.eye(d), 1.5, 6.5, 1.0
        if len(items) >= 20:
            m = RidgeCV(alphas=np.logspace(-1, 4, 21)).fit(self.V[items], y, sample_weight=w)
            self.w, self.b = m.coef_.astype(np.float32), float(m.intercept_)
            # posterior precision of the taste vector: what the ratings so far pin down, and what they do not
            X = self.V[items].astype(np.float64)
            self.x_mean = np.average(X, axis=0, weights=w)
            Xc = (X - self.x_mean) * np.sqrt(w)[:, None]
            self.A_inv = np.linalg.inv(Xc.T @ Xc + m.alpha_ * np.eye(d))
            resid = y - m.predict(self.V[items])
            self.noise = float(np.sqrt(np.average(resid**2, weights=w)))
            # Calibration: a model fitted on a few hundred ratings over-reaches on unfamiliar music. Hold out whole
            # clusters of similar items (a stand-in for "artists never rated"), measure how much of a predicted
            # deviation from the listener's average actually materialises there, and scale predictions by it.
            self.centre = float(np.average(y, weights=w))
            if len(items) >= 100 and abs(len(items) - getattr(self, "_cal_n", -99)) >= 10:
                groups = KMeans(n_clusters=max(20, len(items) // 5), n_init=1, max_iter=25, random_state=0).fit_predict(X)
                oof = np.zeros(len(y))
                for tr, te in GroupKFold(5).split(X, y, groups):
                    oof[te] = Ridge(alpha=m.alpha_).fit(X[tr], y[tr], sample_weight=w[tr]).predict(X[te])
                self.cal = float(np.clip(np.cov(oof, y)[0, 1] / max(np.var(oof), 1e-6), 0.3, 1.0))
                self._cal_n = len(items)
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

    def uncertainty(self, items) -> np.ndarray:
        """Standard deviation of the predicted rating that comes from not knowing the listener well
        enough yet (it shrinks as they rate more music like the item)."""
        X = self.V[np.asarray(items, dtype=np.int64)].astype(np.float64) - self.x_mean
        return self.noise * np.sqrt(np.einsum("ij,jk,ik->i", X, self.A_inv, X))

    def most_informative(self, items, k: int = 12) -> list[int]:
        """The k albums whose ratings would teach the model most, chosen one at a time: each pick
        is the album the model is currently least certain about, assuming the earlier picks get answered."""
        items = np.asarray(items, dtype=np.int64)
        X = self.V[items].astype(np.float64) - self.x_mean
        # uncertainty only matters where it could change a recommendation: weight it by how plausible
        # it is that the listener likes the album, so the questions are about contenders, not sure misses
        relevance = 1 / (1 + np.exp(-(self.predict(items) - 6.8) / 0.5))
        A_inv, chosen = self.A_inv.copy(), []
        for _ in range(min(k, len(items))):
            var = np.einsum("ij,jk,ik->i", X, A_inv, X) * relevance
            var[chosen] = -1
            j = int(var.argmax())
            chosen.append(j)
            Ax = A_inv @ X[j]
            A_inv -= np.outer(Ax, Ax) / (1 + X[j] @ Ax)
        return items[chosen].tolist()

    def predict(self, items=None) -> np.ndarray:
        """Calibrated predicted ratings, for the given rows or for every item."""
        if items is None:  # a memory-mapped space computes this in chunks
            raw = self.V.scores(self.w, self.b) if hasattr(self.V, "scores") else self.V @ self.w + self.b
        else:
            raw = self.V[np.asarray(items, dtype=np.int64)] @ self.w + self.b
        return self.centre + self.cal * (raw - self.centre)


class Recommender(TasteModel):
    """Album space: community ratings plus the text tower (the hybrid model)."""

    def __init__(self, user: str = "default", tag: str = "prod"):
        V = np.load(MODELS / f"hybrid_{tag}.npz")["full"].astype(np.float32)
        self.n_core = len(V)  # albums that have ratings in the training data
        self.mu, self.sd = V.mean(0), V.std(0) + 1e-6
        if EXTRA_VECTORS.exists():  # releases outside the rating data, placed by the text tower alone
            V = np.concatenate([V, np.load(EXTRA_VECTORS).astype(np.float32)])
        self._legacy = {}
        if TRACK_ITEMS.exists():  # song -> album mapping written by older queue builds and by teach mode
            t = pd.read_csv(TRACK_ITEMS).dropna()
            self._legacy = dict(zip(t.dz_track.astype(int), t["item"].astype(int)))
        super().__init__((V - self.mu) / self.sd, user)

    def resolve(self, key: str, links: dict) -> int | None:
        kind, _, ident = key.partition(":")
        if kind == "aoty":
            return int(ident)
        link = links.get(key)
        if link and link["aoty"] is not None:
            return link["aoty"]
        if kind == "track":
            if not self._legacy or int(ident) not in self._legacy:  # teach mode appends while the app runs
                if TRACK_ITEMS.exists():
                    t = pd.read_csv(TRACK_ITEMS).dropna()
                    self._legacy = dict(zip(t.dz_track.astype(int), t["item"].astype(int)))
            return self._legacy.get(int(ident))
        return None


def shrink(pred, n, centre: float, k: float = 15.0, unknown: float = 0.7):
    """Pull a prediction towards the listener's average when few people have rated the album.

    A vector learned from 19 enthusiastic raters is much less certain than one learned from 900.
    `n` is the number of community ratings (NaN when the album has none and was placed by the
    text tower, in which case a fixed factor applies).
    """
    n = np.asarray(n, dtype=np.float64)
    f = np.where(np.isnan(n), unknown, n / (n + k))
    return centre + (np.asarray(pred) - centre) * f
