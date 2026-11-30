"""Held-out evaluation of taste models.

Folds are grouped by artist: every test album is by an artist the model has never
seen a rating for, which is the situation a real recommendation is in.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold


def metrics(y: np.ndarray, p: np.ndarray, love: int = 8) -> dict:
    order = np.argsort(-p)
    k = max(1, len(y) // 10)
    i, j = np.triu_indices(len(y), 1)
    diff = y[i] != y[j]
    gains = 2.0 ** y[order[:k]] / np.log2(np.arange(2, k + 2))
    ideal = 2.0 ** np.sort(y)[::-1][:k] / np.log2(np.arange(2, k + 2))
    return {
        "spearman": spearmanr(y, p).statistic,
        "pair_acc": float(((p[i] > p[j]) == (y[i] > y[j]))[diff].mean()),
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "top10%_mean": float(y[order[:k]].mean()),
        f"top10%_love(>={love})": float((y[order[:k]] >= love).mean()),
        "ndcg@10%": float(gains.sum() / ideal.sum()),
    }


def cross_validate(make_model, albums, y, groups, side=None, folds: int = 5, repeats: int = 2, seed: int = 0) -> dict:
    """Out-of-fold predictions pooled per repeat; returns mean metrics over repeats."""
    y = np.asarray(y, dtype=np.float32)
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    out = []
    for _ in range(repeats):
        remap = dict(zip(uniq, rng.permutation(len(uniq))))
        g = np.array([remap[x] for x in groups])
        oof = np.zeros(len(y), dtype=np.float32)
        for tr, te in GroupKFold(folds).split(albums, y, g):
            m = make_model().fit([albums[i] for i in tr], y[tr], None if side is None else side[tr])
            oof[te] = m.predict([albums[i] for i in te], None if side is None else side[te])
        out.append(metrics(y, oof))
    return {k: float(np.mean([o[k] for o in out])) for k in out[0]}
