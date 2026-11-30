"""Does audio help once it is trained against the collaborative signal at scale?

Earlier, audio embeddings fitted to one listener's ~900 ratings were nearly useless. Here the same
embeddings are trained to predict each album's collaborative vector, using thousands of albums,
and compared with (and added to) the text embedding. Test albums are ones this listener rated,
none of which are used for training, plus a random held-out slice.

Usage: python scripts/audio_experiment.py   (after scripts/audio_collect.py)
"""
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

from musicrec.audio import Store
from musicrec.deezer import norm
from musicrec.evaluate import metrics
from musicrec.load import ROOT

torch.manual_seed(0)
A = pd.read_parquet(ROOT / "data/external/aoty/albums.parquet")
D = pd.read_parquet(ROOT / "data/processed/audio_albums.parquet")
D["track_ids"] = D.track_ids.map(json.loads)
store = Store()
aud = {}
for item, tids in zip(D.aoty_item, D.track_ids):
    v = [store.get(t) for t in tids]
    v = [x for x in v if x is not None]
    if v:
        aud[int(item)] = np.mean(v, 0).astype(np.float32)
items = np.array(sorted(aud))
Xa = np.stack([aud[i] for i in items])
Xt = np.load(ROOT / "data/cache/aoty/qwen3_emb_8b.npy", mmap_mode="r")[items].astype(np.float32)
# The target is the pure matrix-factorisation vector, learned from ratings alone. (The hybrid model's
# vectors would be circular here: they are partly a function of the text embedding.)
mf = np.load(ROOT / "data/external/aoty/mf64.npz")
Y = np.c_[mf["Q"], mf["b"]][items].astype(np.float32)
w = np.minimum(A.n.to_numpy()[items], 50).astype(np.float32)

J = pd.read_parquet(ROOT / "data/processed/john_aoty.parquet")
test_listener = np.isin(items, J["item"])
rng = np.random.default_rng(0)
test_random = ~test_listener & (rng.random(len(items)) < 0.1)
train = ~test_listener & ~test_random
print(f"{len(items):,} albums with audio: {train.sum():,} train, {test_random.sum():,} random test, {test_listener.sum():,} listener test")

ym, ys = Y[train].mean(0), Y[train].std(0) + 1e-6
Yz = (Y - ym) / ys


def fit(X: np.ndarray, epochs: int = 300) -> np.ndarray:
    """Small tower: features -> collaborative vector. Returns predictions for every album."""
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
    Xz = torch.from_numpy((X - mu) / sd)
    net = nn.Sequential(nn.Dropout(0.2), nn.Linear(X.shape[1], 1024), nn.GELU(), nn.Dropout(0.3), nn.Linear(1024, Y.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.1)
    tr = torch.from_numpy(np.flatnonzero(train))
    yt, wt = torch.from_numpy(Yz), torch.from_numpy(w)
    for _ in range(epochs):
        net.train()
        b = tr[torch.randperm(len(tr))[:2048]]
        loss = (((net(Xz[b]) - yt[b]) ** 2).mean(1) * wt[b]).sum() / wt[b].sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        return net(Xz).numpy()


def r2(pred: np.ndarray, mask: np.ndarray) -> float:
    return float(1 - ((pred[mask] - Yz[mask]) ** 2).sum() / ((Yz[mask] - Yz[train].mean(0)) ** 2).sum())


def listener_cv(V: np.ndarray) -> dict:
    """Artist-grouped CV of the listener's ratings on predicted vectors of albums never used in training."""
    j = J.set_index("item").loc[items[test_listener]]
    y, g = j.rating.to_numpy(np.float32), pd.factorize(j.artist.map(norm))[0]
    X, oof = V[test_listener], np.zeros(len(j), np.float32)
    for a, b in GroupKFold(5).split(X, y, g):
        m, s = X[a].mean(0), X[a].std(0) + 1e-6
        oof[b] = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit((X[a] - m) / s, y[a]).predict((X[b] - m) / s)
    return {k: round(v, 3) for k, v in metrics(y, oof).items() if k in ("spearman", "pair_acc")}


rows = {}
for name, X in {"text (8B LLM embedding)": Xt, "audio (CLAP)": Xa, "text + audio": np.hstack([Xt, Xa * 8])}.items():
    P = fit(X)
    rows[name] = {"R2 of collaborative vector, random held-out albums": round(r2(P, test_random), 3),
                  "R2, listener's albums": round(r2(P, test_listener), 3), **listener_cv(P)}
rows["true collaborative vector (ceiling)"] = {**listener_cv(Yz)}
print(pd.DataFrame(rows).T.to_string())
