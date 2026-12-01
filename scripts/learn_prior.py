"""Learn each item space's prior over taste vectors from Album of the Year users (see src/musicrec/prior.py).

Usage: python scripts/learn_prior.py [--tag prod] [--users 5000] [--min 50] [--iters 8]
Writes data/models/hybrid_TAG_prior.npz and, when the listening model is installed, data/models/lb/prior.npz.
Run it again whenever either model is retrained: a prior only fits the vectors it was learned on.
"""
import argparse
import time

import numpy as np
import pandas as pd

from musicrec import listen
from musicrec.deezer import norm
from musicrec.load import ROOT
from musicrec.prior import learn
from musicrec.recommender import album_vectors, prior_path

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="prod")
ap.add_argument("--users", type=int, default=5000, help="how many listeners to learn from, at most")
ap.add_argument("--min", type=int, default=50, help="ratings a listener needs, on albums the space knows")
ap.add_argument("--iters", type=int, default=8)
args = ap.parse_args()

R = pd.read_parquet(ROOT / "data/external/aoty/ratings.parquet")
A = pd.read_parquet(ROOT / "data/external/aoty/albums.parquet").sort_values("item").reset_index(drop=True)
n_items = len(A)
artist = pd.factorize(A.artist.fillna("").map(norm))[0]


def population(rows: np.ndarray, V):
    """(item vectors, ratings on the 1-10 scale, artist ids) for each listener with enough ratings on albums this
    space knows. `rows` gives every album's row in V, or -1."""
    r = R[rows[R.item.to_numpy()] >= 0]
    c = r.groupby("user").size()
    chosen = np.random.default_rng(1).permutation(c.index[c >= args.min].to_numpy())[: args.users]
    for _, g in r[r.user.isin(chosen)].groupby("user"):
        items = g.item.to_numpy()
        yield np.asarray(V[rows[items]], dtype=np.float32), g.rating.to_numpy() / 10.0, artist[items]


def run(name: str, rows: np.ndarray, V, out) -> None:
    t = time.time()
    p = learn(population(rows, V), args.iters)
    p.save(out)
    print(f"{name}: {p.n_users} listeners, {int((rows >= 0).sum())} albums, typical listener {p.centre:.1f} ± {p.spread:.1f}, "
          f"{p.discount:g} ratings count as one independent one, {time.time() - t:.0f}s -> {out.relative_to(ROOT)}", flush=True)


V, n_core, _, _ = album_vectors(args.tag)
run("ratings space", np.arange(n_items), V, prior_path(args.tag))
if listen.available():
    sp = listen.Space()
    run("listening space", listen.aoty_rows(sp), sp.V, sp.dir / "prior.npz")
