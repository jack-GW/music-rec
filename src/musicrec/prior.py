"""What taste vectors look like across many listeners, and how to fit one listener given that.

Every listener is modelled as z = x . w + noise: z is their ratings standardised to their own mean and spread,
x is an item's vector with a constant appended, and w is drawn from N(mu, Sigma). mu is the typical listener;
Sigma says along which directions people really differ. Both are learned from a population by EM (`learn`).
One listener's vector is then the posterior given their ratings (`Prior.fit`): nothing is tuned per listener,
and with few ratings the prediction falls back to the typical listener instead of to nothing.

Two more things are measured on listeners left out of that fit, always on artists the fit has not seen them rate:
how much less one rating tells us than the model assumes (`discount`), and how the highest and lowest
predictions really turn out (`cal_x`, `cal_y`), since ratings live on a bounded scale and a linear model's
extremes overshoot it.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold

DISCOUNTS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
TILT = 0.05
QUANTILES = np.r_[0.002, 0.005, 0.01, 0.025, np.linspace(0.05, 0.95, 19), 0.975, 0.99, 0.995, 0.998]


def design(X) -> np.ndarray:
    """Item vectors with the constant column the model expects."""
    X = np.asarray(X, dtype=np.float64)
    return np.hstack([X, np.ones((len(X), 1))])


@dataclass
class Taste:
    """One listener in one item space: predicted rating = centre + scale * calibrated(x . w + b)."""

    w: np.ndarray
    b: float
    S: np.ndarray  # covariance of (w, b): what the ratings so far leave undetermined
    centre: float
    scale: float
    prior: "Prior"

    def rating(self, z) -> np.ndarray:
        """Standardised scores to the listener's rating scale."""
        return self.centre + self.scale * self.prior.calibrate(z)

    def predict(self, X) -> np.ndarray:
        return self.rating(np.asarray(X, dtype=np.float64) @ self.w + self.b)

    def var(self, X) -> np.ndarray:
        """Variance of each item's standardised score that comes from not knowing the listener well enough yet."""
        X1 = design(X)
        return np.einsum("ij,jk,ik->i", X1, self.S, X1)

    def sd(self, X) -> np.ndarray:
        """The same on the rating scale: how much higher the rating would be if the listener's taste turned out
        one standard deviation more favourable to the item."""
        z = np.asarray(X, dtype=np.float64) @ self.w + self.b
        return self.rating(z + np.sqrt(self.var(X))) - self.rating(z)


@dataclass
class Prior:
    mu: np.ndarray  # (d+1,) the typical listener; the last entry multiplies the constant
    P: np.ndarray  # (d+1, d+1) inverse of Sigma, the spread of listeners around mu
    s2: float  # noise in one standardised rating, as the fit should count it (already includes `discount`)
    centre: float = 6.5  # a typical listener's mean rating and spread on the 1-10 scale, used until a
    spread: float = 1.5  # listener has given enough ratings to show their own
    n_users: int = 0
    discount: float = 1.0  # how many of a listener's ratings carry the information of one independent rating
    cal_x: np.ndarray = field(default_factory=lambda: np.array([-1.0, 1.0]))  # predicted standardised rating ...
    cal_y: np.ndarray = field(default_factory=lambda: np.array([-1.0, 1.0]))  # ... and what listeners then gave

    @classmethod
    def flat(cls, d: int) -> "Prior":
        """Stand-in for a space nobody has learned a prior for: every direction equally likely, which is plain
        ridge regression at a fixed strength."""
        P = np.eye(d + 1) * 100.0
        P[-1, -1] = 1.0
        return cls(np.zeros(d + 1), P, 0.7)

    @classmethod
    def load(cls, path: Path) -> "Prior | None":
        if not Path(path).exists():
            return None
        f = np.load(path)
        return cls(f["mu"], f["P"], float(f["s2"]), float(f["centre"]), float(f["spread"]), int(f["n_users"]),
                   float(f["discount"]), f["cal_x"], f["cal_y"])

    def save(self, path: Path) -> None:
        np.savez(path, **{k: getattr(self, k) for k in self.__dataclass_fields__})

    def calibrate(self, z) -> np.ndarray:
        """Predicted standardised rating -> the one listeners turned out to give, continued past the ends of the
        measured range along the slope of its last stretch."""
        x, y = self.cal_x, self.cal_y
        z = np.asarray(z, dtype=np.float64)
        k = min(3, len(x) - 1)
        lo = np.clip((y[k] - y[0]) / (x[k] - x[0]), TILT, 1.0)
        hi = np.clip((y[-1] - y[-1 - k]) / (x[-1] - x[-1 - k]), TILT, 1.0)
        return np.interp(z, x, y) + hi * np.maximum(z - x[-1], 0) + lo * np.minimum(z - x[0], 0)

    def scale(self, y: np.ndarray, w: np.ndarray, k: float = 5.0) -> tuple[float, float]:
        """A listener's mean rating and spread, pulled towards the typical listener's while they have few ratings."""
        n = float(w.sum())
        c = (w @ y + k * self.centre) / (n + k)
        return float(c), float(np.sqrt((w @ (y - c) ** 2 + k * self.spread**2) / (n + k)))

    def fit(self, X, y, w=None) -> Taste:
        """One listener from item vectors X, ratings y and optional signal weights. A weight below 1 marks a
        weaker signal: it counts as a rating with proportionally more noise."""
        y = np.asarray(y, dtype=np.float64)
        w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64)
        c, s = self.scale(y, w)
        X1 = design(X)
        Xw = X1 * w[:, None]
        S = np.linalg.inv(self.P + Xw.T @ X1 / self.s2)
        m = S @ (self.P @ self.mu + Xw.T @ ((y - c) / s) / self.s2)
        return Taste(m[:-1], float(m[-1]), S, c, s, self)


def held_out(p, X: np.ndarray, y: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each item scored by a fit that saw none of the listener's ratings for that artist (g): the predicted
    rating, and the standardised score and standardised actual rating on that fit's own scale."""
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    pred, z, actual = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    for a, b in GroupKFold(5).split(X, y, g):
        t = p.fit(X[a], y[a])
        z[b] = X[b] @ t.w + t.b
        pred[b], actual[b] = t.rating(z[b]), (y[b] - t.centre) / t.scale
    return pred, z, actual


def oof(p, X: np.ndarray, y: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Predicted ratings for each item from a fit that saw none of the listener's ratings for that artist."""
    return held_out(p, X, y, g)[0]


def learn(users: Iterable[tuple], iters: int = 8, holdout: int = 500) -> Prior:
    """Fit the prior from many listeners. `users` yields (item vectors, ratings on the 1-10 scale) or
    (item vectors, ratings, artist ids), one listener at a time; only each listener's sufficient statistics are
    kept, so the population can be large.

    The EM runs in coordinates standardised over everything the population rated, then maps back, so the result
    does not depend on how the caller happened to scale the item vectors.

    When artist ids are given, up to `holdout` listeners (every eighth) are left out of the fit and used for the
    two measurements described at the top of this file. The model treats ratings as independent, but one
    listener's ratings of the same artist move together and say less about them than their number suggests:
    `discount` inflates a rating's noise by the factor that best ranks those listeners' unseen artists."""
    stats, means, sds, val = [], [], [], []
    for i, (X, y, *g) in enumerate(users):
        y = np.asarray(y, dtype=np.float64)
        if len(y) < 2 or y.std() == 0:
            continue
        if g and i % 8 == 0 and len(val) < holdout and len(np.unique(g[0])) >= 5:
            val.append((np.asarray(X, dtype=np.float64), y, np.asarray(g[0])))
            continue
        X1, z = design(X), (y - y.mean()) / y.std()
        stats.append((X1.T @ X1, X1.T @ z, float(z @ z), len(z)))
        means.append(y.mean())
        sds.append(y.std())
    d, n_total = len(stats[0][1]), sum(s[3] for s in stats)
    # T maps a design row to its standardised form: x' = (x - m) / s, constant kept
    tot = sum(s[0] for s in stats)
    m = tot[-1, :-1] / n_total
    s = np.sqrt(np.maximum(np.diag(tot)[:-1] / n_total - m**2, 1e-12))
    T = np.eye(d)
    T[:-1, :-1] = np.diag(1 / s)
    T[:-1, -1] = -m / s
    stats = [(T @ G @ T.T, T @ c, zz, n) for G, c, zz, n in stats]

    mu, Sig, s2, I = np.zeros(d), np.eye(d) * 0.01, 0.7, np.eye(d)
    for _ in range(iters):
        P = np.linalg.inv(Sig)
        M, C, res = np.zeros((len(stats), d)), np.zeros((d, d)), 0.0
        for i, (G, c, zz, _n) in enumerate(stats):
            S = np.linalg.inv(P + G / s2)
            M[i] = v = S @ (P @ mu + c / s2)
            C += S
            res += zz - 2 * v @ c + v @ G @ v + np.sum(G * S)
        mu = M.mean(0)
        Sig = ((M - mu).T @ (M - mu) + C) / len(stats) + 1e-6 * I
        s2 = res / n_total
    Ti = np.linalg.inv(T)  # x'.w' = x.(T^T w'), so w = T^T w' and the precision of w is T^-1 P' T^-T
    p = Prior(T.T @ mu, Ti @ np.linalg.inv(Sig) @ Ti.T, float(s2), float(np.median(means)), float(np.median(sds)), len(stats))
    if val:
        rank = lambda t: np.nanmean([spearmanr(y, oof(replace(p, s2=p.s2 * t), X, y, g)).statistic for X, y, g in val])
        p.discount = max(DISCOUNTS, key=rank)
        p.s2 *= p.discount
        # predicted against realised, pooled over the held-out listeners: bin means, made non-decreasing
        z, actual = (np.concatenate(v) for v in zip(*(held_out(p, X, y, g)[1:] for X, y, g in val)))
        which = np.searchsorted(np.quantile(z, QUANTILES), z)
        n = np.bincount(which)
        x, y = np.bincount(which, z)[n > 0] / n[n > 0], np.bincount(which, actual)[n > 0] / n[n > 0]
        # a trace of the raw score is kept so that the curve never ties two items the model tells apart
        p.cal_x, p.cal_y = x, (1 - TILT) * IsotonicRegression().fit_transform(x, y, sample_weight=n[n > 0]) + TILT * x
    return p
