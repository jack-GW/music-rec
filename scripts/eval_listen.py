"""Test the installed models on one listener's held-out ratings, fitted the way the app fits them.

Albums: artist-grouped cross-validation. Songs: a taste vector fitted on album ratings only, applied to
separately rated songs. Both spaces: the app's blend on releases both know. Each line shows the fit with the
learned prior (what the app uses) next to a plain ridge fit of the same vectors, for reference.
Usage: python scripts/eval_listen.py
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from musicrec import prior
from musicrec.app import BLEND, TAIL
from musicrec.deezer import norm
from musicrec.evaluate import metrics
from musicrec.listen import ListenModel, Std
from musicrec.load import load_ratings
from musicrec.recommender import Recommender, read_links

r, L, lm, rec = load_ratings(), read_links(), ListenModel(), Recommender()
sp = lm.space
link = [L.get(f"rym:{i}", {}) for i in r.rym_id]
r["aoty"] = [l.get("aoty") for l in link]
r["ra"] = [sp.album_row(l.get("lb_album")) for l in link]
r["rt"] = [sp.track_row(l.get("lb_track")) for l in link]
f32 = lambda a: np.asarray(a, dtype=np.float32)


class Ridge:
    """The earlier per-listener fit: ridge regression with its strength chosen album by album."""

    def fit(self, X, y):
        m = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(X, y)
        return prior.Taste(m.coef_, m.intercept_, None, 0.0, 1.0, prior.Prior.flat(X.shape[1]))


def line(label: str, y, preds: dict) -> None:
    show = lambda m: f"spearman {m['spearman']:.3f}  top tenth rated 8+ {m['top10%_love(>=8)']:.2f}"
    print(f"{label:38s}" + "   |   ".join(f"{k}: {show(metrics(f32(y), f32(p)))}" for k, p in preds.items()))


al = r.dropna(subset=["ra"]).astype({"ra": int})
Xa, ya, ga = np.asarray(sp.V[al.ra.to_numpy()], dtype=np.float64), al.rating.to_numpy(dtype=np.float64), pd.factorize(al.artist_latin.map(norm))[0]
print(f"{len(al)} rated releases found as albums, {r.rt.notna().sum()} as songs, of {len(r)}")
line("listening space, held-out artists", ya, {"prior": prior.oof(lm.prior, Xa, ya, ga), "ridge": prior.oof(Ridge(), Xa, ya, ga)})

so = r[r.ra.isna()].dropna(subset=["rt"]).astype({"rt": int})
Xs = np.asarray(sp.V[so.rt.to_numpy()], dtype=np.float64)
on_songs = lambda fit: fit.predict(Xs)
line(f"album-fitted vector on {len(so)} songs", so.rating, {"prior": on_songs(lm.prior.fit(Xa, ya)), "ridge": on_songs(Ridge().fit(Xa, ya))})
if sp.fused is not None:  # the same songs through the ratings model: taste fitted on rated albums, songs placed by its tower
    ab = r.dropna(subset=["aoty"]).astype({"aoty": int})
    fit = rec.prior.fit(np.asarray(rec.V[ab.aoty.to_numpy()], dtype=np.float64), ab.rating.to_numpy(dtype=np.float64))
    via = fit.predict(Std(sp.fused, rec.mu, rec.sd)[so.rt.to_numpy()])
    both = TAIL * via + (1 - TAIL) * on_songs(lm.prior.fit(Xa, ya))
    line(f"same {len(so)} songs via the ratings model", so.rating, {"tower": via, "averaged with the listening space": both})

b = r.dropna(subset=["aoty", "ra"]).astype({"aoty": int, "ra": int})
y, g = b.rating.to_numpy(dtype=np.float64), pd.factorize(b.artist_latin.map(norm))[0]
Xr, Xl = np.asarray(rec.V[b.aoty.to_numpy()], dtype=np.float64), np.asarray(sp.V[b.ra.to_numpy()], dtype=np.float64)
print(f"--- {len(b)} releases known to both spaces, held-out artists")
pa, pl = prior.oof(rec.prior, Xr, y, g), prior.oof(lm.prior, Xl, y, g)
line("ratings space", y, {"prior": pa, "ridge": prior.oof(Ridge(), Xr, y, g)})
line("listening space", y, {"prior": pl, "ridge": prior.oof(Ridge(), Xl, y, g)})
line(f"blended {BLEND[0]:g} / {BLEND[1]:g} as in the app", y, {"prior": BLEND[0] * pa + BLEND[1] * pl})
