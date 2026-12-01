"""Test the installed listening-behaviour model on one listener's held-out ratings.

Albums: artist-grouped cross-validation. Songs: a taste vector fitted on album ratings only, applied to
separately rated songs. Both spaces together: stacked out-of-fold predictions where both know the release.
Usage: python scripts/eval_listen.py
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import GroupKFold

from musicrec.deezer import norm
from musicrec.evaluate import metrics
from musicrec.listen import Space
from musicrec.load import load_ratings
from musicrec.recommender import Recommender, read_links

r, L, sp, rec = load_ratings(), read_links(), Space(), Recommender()
link = [L.get(f"rym:{i}", {}) for i in r.rym_id]
r["aoty"] = [l.get("aoty") for l in link]
r["la"] = [sp.album_row(l.get("lb_album")) for l in link]
r["lt"] = [sp.track_row(l.get("lb_track")) for l in link]
show = lambda m: {k: round(v, 3) for k, v in m.items() if k in ("spearman", "pair_acc", "top10%_love(>=8)")}
f32 = lambda a: np.asarray(a, dtype=np.float32)


def oof(X, y, g):
    out = np.zeros(len(y))
    for a, b in GroupKFold(5).split(X, y, g):
        m, s = X[a].mean(0), X[a].std(0) + 1e-6
        out[b] = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit((X[a] - m) / s, y[a]).predict((X[b] - m) / s)
    return out


al = r.dropna(subset=["la"]).astype({"la": int})
Xa, ya, ga = sp.V[al.la.to_numpy()], f32(al.rating), pd.factorize(al.artist_latin.map(norm))[0]
print(f"{len(al)} rated releases found as albums, {r.lt.notna().sum()} as songs, of {len(r)}")
print("albums, held-out artists          ", show(metrics(ya, f32(oof(Xa, ya, ga)))))
so = r[r.la.isna()].dropna(subset=["lt"]).astype({"lt": int})
m, s = Xa.mean(0), Xa.std(0) + 1e-6
fit = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit((Xa - m) / s, ya)
print(f"album-fitted vector on {len(so)} songs   ", show(metrics(f32(so.rating), f32(fit.predict((sp.V[so.lt.to_numpy()] - m) / s)))))
recent = al[al.year >= 2024]
print(f"albums from 2024 on: {len(recent)}")

b = r.dropna(subset=["aoty", "la"]).astype({"aoty": int, "la": int})
y, g = f32(b.rating), pd.factorize(b.artist_latin.map(norm))[0]
pa, pl = oof(rec.V[b.aoty.to_numpy()], y, g), oof(sp.V[b.la.to_numpy()], y, g)
S, st = np.c_[pa, pl], np.zeros(len(y))
for a_, b_ in GroupKFold(5).split(S, y, g):
    st[b_] = LinearRegression().fit(S[a_], y[a_]).predict(S[b_])
w = LinearRegression().fit(S, y).coef_
print(f"--- {len(b)} releases known to both spaces")
print("ratings model                     ", show(metrics(y, f32(pa))))
print("listening model                   ", show(metrics(y, f32(pl))))
print("both, stacked                     ", show(metrics(y, f32(st))), "weights", w.round(2))
