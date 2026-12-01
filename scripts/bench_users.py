"""Many-listener benchmark: how well does an item space predict a person's ratings?

One listener's ratings cannot tell two models apart: on about 700 albums, anything under 0.04 is noise.
This runs the same test over many Album of the Year users. For each one, a taste vector is fitted on some
of their ratings and asked to rank albums by artists it has seen none of their ratings for (artist-grouped
5-fold); the score is the rank correlation with what they actually gave, averaged over users.

The test users are fixed (data/cache/bench/test_users.npy), so a ratings model can be trained without
them and compared on equal terms. The listening model has never seen any Album of the Year rating.
When several spaces are given they are compared on the albums all of them know.

Usage: python scripts/bench_users.py [--lb DIR ...] [--ratings TAG ...] [--users 1500] [--min 100]
  --lb DIR       a listening-model directory (default: the installed one, data/models/lb)
  --ratings TAG  item vectors from data/models/hybrid_TAG.npz; only a fair test if TAG was trained without the test users
  --bridge TAG   the first listening space mapped into hybrid_TAG's space: what a ratings-style vector would be for an
                 album that has listeners but no ratings (each album's vector comes from a map fitted on other artists)
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from musicrec.deezer import norm
from musicrec.listen import DIR, Space
from musicrec.load import ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--lb", action="append", default=[])
ap.add_argument("--ratings", action="append", default=[])
ap.add_argument("--bridge", action="append", default=[], help="TAG: listening vectors mapped into hybrid_TAG's space by a map that never saw the album's artist")
ap.add_argument("--users", type=int, default=1500)
ap.add_argument("--min", type=int, default=100, help="ratings a user needs to be a test user")
ap.add_argument("--min-known", type=int, default=60, help="of those, how many must be on albums every space knows")
ap.add_argument("--jobs", type=int, default=4)
ap.add_argument("--concat", action="store_true", help="also test all the spaces' vectors side by side as one space")
ap.add_argument("--prior", type=int, default=0, help="also fit each user with a prior over taste vectors learned from this many other users")
ap.add_argument("--bridge-alpha", type=float, default=300.0)
ap.add_argument("--alpha", default="grouped", choices=["grouped", "loo"], help="how the ridge strength is chosen: by held-out artists, or album by album")
args = ap.parse_args()
if not args.lb and (args.bridge or not args.ratings):
    args.lb = [str(DIR)]

BENCH = ROOT / "data/cache/bench"
BENCH.mkdir(parents=True, exist_ok=True)
ALPHAS = np.logspace(-1, 5, 13)
A = pd.read_parquet(ROOT / "data/external/aoty/albums.parquet").sort_values("item").reset_index(drop=True)
R = pd.read_parquet(ROOT / "data/external/aoty/ratings.parquet")
n_items = len(A)
artist = pd.factorize(A.artist.fillna("").map(norm))[0]


def test_users() -> np.ndarray:
    """The fixed set of test users, drawn once from everyone with enough ratings."""
    f = BENCH / "test_users.npy"
    if not f.exists():
        c = R.groupby("user").size()
        np.save(f, np.sort(np.random.default_rng(0).choice(c.index[c >= 100].to_numpy(), 1500, replace=False)))
    return np.load(f)[: args.users]


def lb_keys(sp: Space) -> np.ndarray:
    """Listening-space key of every Album of the Year album (0 where it is not found). Keys outlive retraining."""
    f = BENCH / "aoty_lb_keys.npy"
    if not f.exists():
        t = time.time()
        np.save(f, np.array([sp.find_album(a, b) or 0 for a, b in zip(A.artist.fillna(""), A.title.fillna(""))], dtype=np.uint64))
        print(f"matched albums to the listening space in {time.time() - t:.0f}s", flush=True)
    return np.load(f)


# ---------- the spaces: name -> (vectors for the albums it knows, index of each album into them or -1)
spaces: dict[str, tuple[np.ndarray, np.ndarray]] = {}
listeners = None
for d in args.lb:
    sp = Space(d)
    rows = np.array([-1 if r is None else r for r in (sp.album_row(int(k)) if k else None for k in lb_keys(sp))])
    known = np.flatnonzero(rows >= 0)
    idx = np.full(n_items, -1)
    idx[known] = np.arange(len(known))
    spaces[f"listening:{Path(d).name}"] = (np.asarray(sp.V[rows[known]], dtype=np.float32), idx)
    if listeners is None:
        listeners = np.full(n_items, np.nan)
        listeners[known] = np.log1p(np.asarray(sp.n_users)[rows[known]].astype(np.float64))
for tag in args.ratings:
    V = np.load(ROOT / f"data/models/hybrid_{tag}.npz")["full"][:n_items].astype(np.float32)
    spaces[f"ratings:{tag}"] = (V, np.arange(n_items))

for tag in args.bridge:
    from sklearn.linear_model import Ridge
    Vl, il = next(v for k, v in spaces.items() if k.startswith("listening:"))
    known = np.flatnonzero(il >= 0)
    X = Vl[il[known]].astype(np.float64)
    Y = np.load(ROOT / f"data/models/hybrid_{tag}.npz")["full"][:n_items][known].astype(np.float64)
    w = np.log1p(np.bincount(R.item, minlength=n_items)[known])  # albums with more ratings have better-determined targets
    out = np.zeros_like(Y)
    for a, b in GroupKFold(5).split(X, groups=artist[known]):
        out[b] = Ridge(alpha=args.bridge_alpha).fit(X[a], Y[a], sample_weight=w[a]).predict(X[b])
    r2 = 1 - ((Y - out) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
    print(f"bridge to {tag}: held-out R2 {r2[:-1].mean():.3f} across taste dimensions, {r2[-1]:.3f} for the quality term", flush=True)
    spaces[f"bridge:{tag}"] = (out.astype(np.float32), il)

common = np.all([idx >= 0 for _, idx in spaces.values()], axis=0)
if args.concat and len(spaces) > 1:  # every space side by side, to see whether they know different things
    rows = np.flatnonzero(common)
    idx = np.full(n_items, -1)
    idx[rows] = np.arange(len(rows))
    spaces["all together"] = (np.hstack([V[i[rows]] for V, i in spaces.values()]), idx)
print(f"{common.sum()} of {n_items} albums are known to every space compared", flush=True)

# everyone else's average for an album, leaving the user's own rating out
tot, cnt = np.bincount(R.item, R.rating, n_items), np.bincount(R.item, minlength=n_items)


GM, K = float(R.rating.mean()), 3.0


def others_mean(items: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
    """The crowd's average for each album without this user's own rating, pulled towards the overall mean when few rated it."""
    mine = (y, 1) if y is not None else (0.0, 0)
    return (tot[items] - mine[0] + K * GM) / (cnt[items] - mine[1] + K)


def ridge_path(Xtr: np.ndarray, ttr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    """Ridge predictions for Xte at every strength in ALPHAS, from one eigendecomposition. Shape (len(Xte), len(ALPHAS))."""
    lam, Q = np.linalg.eigh(Xtr.T @ Xtr)
    return (Xte @ Q) @ ((Q.T @ (Xtr.T @ ttr))[:, None] / (np.maximum(lam, 0)[:, None] + ALPHAS[None, :]))


def fit_predict(Xa: np.ndarray, ta: np.ndarray, ga: np.ndarray, Xb: np.ndarray) -> np.ndarray:
    """Fit a taste vector on (Xa, ta) and predict Xb. How hard to regularise is chosen by holding out whole
    artists, because that is the question being asked; choosing it album by album lets a user's other albums by
    the same artist vouch for a fit that will not carry over to artists they have not rated."""
    mu = ta.mean()
    t = ta - mu
    if args.alpha == "loo" or len(np.unique(ga)) < 4:
        return RidgeCV(alphas=ALPHAS).fit(Xa, t).predict(Xb) + mu
    err = np.zeros(len(ALPHAS))
    for i, j in GroupKFold(4).split(Xa, t, ga):
        mi = t[i].mean()
        err += ((ridge_path(Xa[i], t[i] - mi, Xa[j]) + mi - t[j][:, None]) ** 2).sum(0)
    return ridge_path(Xa, t, Xb)[:, int(np.argmin(err))] + mu


def oof(X: np.ndarray, y: np.ndarray, g: np.ndarray, base: np.ndarray | None = None) -> np.ndarray:
    """Predictions for each album from a model that saw none of this user's ratings for that artist.
    With `base`, the taste vector only models what `base` (the crowd's average) leaves unexplained."""
    out = np.zeros(len(y))
    for a, b in GroupKFold(5).split(X, y, g):
        m, s = X[a].mean(0), X[a].std(0) + 1e-6
        target, add = y[a], 0.0
        if base is not None:
            lin = np.polyfit(base[a], y[a], 1) if base[a].std() > 0 else np.array([0.0, y[a].mean()])
            target, add = y[a] - np.polyval(lin, base[a]), np.polyval(lin, base[b])
        out[b] = fit_predict(((X[a] - m) / s).astype(np.float64), target, g[a], ((X[b] - m) / s).astype(np.float64)) + add
    return out


class Prior:
    """What taste vectors look like across the population, learned from users outside the test set.

    Every user is modelled as z = x . w + noise, with z their ratings standardised and w drawn from N(mu, Sigma).
    mu is the typical listener, Sigma says along which directions people really differ, and both are fitted by EM.
    A new user's vector is then the posterior mean given their ratings: no per-user tuning, and with few ratings
    the prediction falls back to the typical listener instead of to nothing."""

    def __init__(self, V: np.ndarray, idx: np.ndarray, with_crowd: bool, train: dict, iters: int = 8):
        self.V, self.idx, self.with_crowd = V, idx, with_crowd
        rows = idx[common]
        self.m, self.s = V[rows].mean(0), V[rows].std(0) + 1e-6
        stats = []
        for items, y in train.values():
            X, z = self.feats(items, y), (y - y.mean()) / (y.std() + 1e-9)
            stats.append((X.T @ X, X.T @ z, float(z @ z), len(z)))
        d = stats[0][0].shape[0]
        mu, Sig, s2 = np.zeros(d), np.eye(d) * 0.01, 0.7
        for _ in range(iters):
            Si = np.linalg.inv(Sig)
            ms, Ss, res = [], np.zeros((d, d)), 0.0
            for G, c, zz, n in stats:
                S = np.linalg.inv(Si + G / s2)
                mu_u = S @ (Si @ mu + c / s2)
                ms.append(mu_u)
                Ss += S
                res += zz - 2 * mu_u @ c + mu_u @ G @ mu_u + np.sum(G * S)
            M = np.array(ms)
            mu = M.mean(0)
            Sig = (M - mu).T @ (M - mu) / len(M) + Ss / len(M) + 1e-6 * np.eye(d)
            s2 = res / sum(n for *_, n in stats)
        self.mu, self.Si, self.s2 = mu, np.linalg.inv(Sig), s2

    def feats(self, items: np.ndarray, y: np.ndarray | None, crowd: np.ndarray | None = None) -> np.ndarray:
        cols = [(self.V[self.idx[items]] - self.m) / self.s]
        if self.with_crowd:
            cols.append(((others_mean(items, y) if crowd is None else crowd)[:, None] - GM) / 10.0)
        return np.hstack(cols + [np.ones((len(items), 1))]).astype(np.float64)

    def oof(self, items: np.ndarray, y: np.ndarray, g: np.ndarray, crowd: np.ndarray) -> np.ndarray:
        X, out = self.feats(items, y, crowd), np.zeros(len(y))
        for a, b in GroupKFold(5).split(X, y, g):
            z = (y[a] - y[a].mean()) / (y[a].std() + 1e-9)
            out[b] = X[b] @ np.linalg.solve(self.Si + X[a].T @ X[a] / self.s2, self.Si @ self.mu + X[a].T @ z / self.s2)
        return out


def score(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Rank correlation, and where the top tenth of predictions sit among the user's own ratings (0.5 = chance)."""
    k = max(1, len(y) // 10)
    return float(spearmanr(y, p).statistic), float((rankdata(y) / len(y))[np.argsort(-p)[:k]].mean())


def run(user, items: np.ndarray, y: np.ndarray, in_data: bool = True) -> dict | None:
    keep = common[items]
    items, y = items[keep], y[keep].astype(np.float64)
    g = artist[items]
    if len(y) < args.min_known or y.std() == 0 or len(np.unique(g)) < 5:
        return None
    crowd = others_mean(items, y if in_data else None)
    row = {"user": user, "n": len(y)}
    row["crowd"], row["crowd_top"] = score(y, crowd)
    if listeners is not None:
        row["listeners"], _ = score(y, listeners[items])
    for name, (V, idx) in spaces.items():
        X = V[idx[items]]
        row[name], row[name + "_top"] = score(y, oof(X, y, g))
        row[name + "+crowd"], _ = score(y, oof(X, y, g, crowd))
        for with_crowd, pr in priors.get(name, {}).items():
            pred = pr.oof(items, y, g, crowd)
            row[name + ("+crowd" if with_crowd else "") + " (learned prior)"], _ = score(y, pred)
            if not with_crowd:  # 1.0 means a predicted gap between two albums is, on average, the gap that materialises
                row[name + " slope"] = float(np.cov(pred, y)[0, 1] / max(pred.var(), 1e-9) / y.std())
    return row


def report(df: pd.DataFrame, title: str) -> None:
    print(f"\n{title}: {len(df)} users, median {int(df.n.median())} ratings each")
    cols = ["crowd"] + (["listeners"] if "listeners" in df else []) + [c for name in spaces for c in (name, name + "+crowd", name + " (learned prior)", name + "+crowd (learned prior)") if c in df]
    for c in cols:
        v, d = df[c].dropna(), (df[c] - df["crowd"]).dropna()
        label = {"crowd": "everyone else's average", "listeners": "listener count alone"}.get(c, c)
        top = f"   top tenth at {df[c + '_top'].mean():.3f}" if c + "_top" in df else ""
        gain = "" if c == "crowd" else f"   vs average {d.mean():+.3f} ± {d.std() / np.sqrt(len(d)):.3f}"
        print(f"  {label:44s} {v.mean():.3f} ± {v.std() / np.sqrt(len(v)):.3f}{gain}{top}")
    for name in spaces:
        if name + " slope" in df:
            print(f"  calibration slope with the learned prior, {name}: {df[name + ' slope'].median():.2f} (median)")


by_user = {u: (g.item.to_numpy(), g.rating.to_numpy()) for u, g in R[R.user.isin(test_users())].groupby("user")}
priors: dict[str, dict[bool, Prior]] = {}
if args.prior:
    t = time.time()
    rest = R[~R.user.isin(np.load(BENCH / "test_users.npy")) & common[R.item.to_numpy()]]
    big = rest.groupby("user").size()
    chosen = np.random.default_rng(1).permutation(big.index[big >= 50].to_numpy())[: args.prior]
    train = {u: (g.item.to_numpy(), g.rating.to_numpy().astype(np.float64)) for u, g in rest[rest.user.isin(chosen)].groupby("user")}
    train = {u: v for u, v in train.items() if v[1].std() > 0}
    for name, (V, idx) in spaces.items():
        priors[name] = {wc: Prior(V, idx, wc, train) for wc in (False, True)}
    print(f"learned taste priors from {len(train)} other users in {time.time() - t:.0f}s", flush=True)
t = time.time()
with threadpool_limits(1):  # one core per user being scored, instead of every solve grabbing all of them
    rows = Parallel(n_jobs=args.jobs, prefer="threads")(delayed(run)(u, i, y) for u, (i, y) in by_user.items())
df = pd.DataFrame([r for r in rows if r])
print(f"scored {len(df)} of {len(by_user)} test users in {time.time() - t:.0f}s")
report(df, "All test users")

# the slice whose taste is closest to the project owner's, and the owner through the same code path
J = pd.read_parquet(ROOT / "data/processed/john_aoty.parquet")
jr = pd.Series(J.rating.to_numpy(), J.item.to_numpy())
sim = {}
for u, (i, y) in by_user.items():
    both = np.isin(i, jr.index)
    if both.sum() >= 20 and y[both].std() > 0:
        sim[u] = np.corrcoef(y[both], jr.loc[i[both]].to_numpy())[0, 1]
near = pd.Series(sim).sort_values(ascending=False).head(max(50, len(df) // 5)).index
report(df[df.user.isin(near)], "Users whose ratings agree most with the owner's")
me = run("owner", J.item.to_numpy(), J.rating.to_numpy() * 10.0, in_data=False)
if me:
    print("\nOwner, same test:", {k: round(v, 3) for k, v in me.items() if k not in ("user",) and not k.endswith("_top")})

name = "_".join(n.replace(":", "-") for n in spaces) + ("" if args.alpha == "grouped" else "_loo")
df.to_parquet(BENCH / f"results_{name}.parquet")
print(f"\nper-user scores saved to data/cache/bench/results_{name}.parquet")
