"""The many-listener benchmark for listening models, run on Modal.

Same test as scripts/bench_users.py (1,500 fixed Album of the Year users, artists held out, listeners fitted with
the learned prior the app uses), for model directories on the "music-rec-lb" volume. It exists because the laptop
version stalls whenever the laptop sleeps, and a model can be scored here without downloading it first.
Scores are reported overall and by release era, with paired differences against the first model given.
A model may also be a .npy of album vectors from a ratings model (one row per Album of the Year album); that is
only a fair test if the model was trained without the test users, as scripts/modal_fusion.py does.

What it needs is uploaded once (the rating data stays in the private volume):
  for f in external/aoty/albums.parquet external/aoty/ratings.parquet cache/bench/test_users.npy cache/aoty_lb_keys.npy; do
      modal volume put music-rec-lb data/$f bench/data/$f; done

Usage:
  modal run scripts/modal_bench.py --models full-2789/model,lbmlhd/model
  modal deploy scripts/modal_bench.py     # then modal.Function.from_name('music-rec-bench', 'bench').spawn([...])
"""
import modal

app = modal.App("music-rec-bench")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "joblib", "threadpoolctl", "rapidfuzz", "requests")
    # every solve here is a 130 x 130 matrix: one BLAS thread each, and the parallelism comes from joblib threads
    .env({"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    .add_local_python_source("musicrec")
)
vol = modal.Volume.from_name("music-rec-lb")
FILES = ["meta.json", "mu.npy", "sd.npy", "n_users.npy", "album_keys.npy", "album_rows.npy", "track_keys.npy", "track_rows.npy", "items.npy"]


@app.function(image=image, volumes={"/vol": vol}, cpu=16, memory=48 * 1024, timeout=2 * 3600)
def bench(models: list[str], n_prior: int = 3000) -> dict:
    import os
    import shutil
    import time

    import numpy as np
    import pandas as pd
    from joblib import Parallel, delayed
    from scipy.stats import spearmanr

    if not os.path.exists("/data"):
        os.symlink("/vol/bench/data", "/data")  # the package looks for data/ beside itself
    from musicrec import prior
    from musicrec.deezer import norm
    from musicrec.listen import Space, aoty_rows
    from musicrec.load import ROOT

    t0 = time.time()
    A = pd.read_parquet(ROOT / "data/external/aoty/albums.parquet").sort_values("item").reset_index(drop=True)
    R = pd.read_parquet(ROOT / "data/external/aoty/ratings.parquet")
    n_items = len(A)
    artist = pd.factorize(A.artist.fillna("").map(norm))[0]
    year = pd.to_numeric(A.year, errors="coerce").to_numpy()
    spaces, known, info = {}, np.ones(n_items, bool), {}
    for m in models:
        if m.endswith(".npy"):  # album vectors of a ratings model, one row per Album of the Year album
            V = np.load(f"/vol/{m}").astype(np.float32)
            spaces[m] = (V - V.mean(0)) / (V.std(0) + 1e-6)
            info[m] = dict(albums_known=n_items)
            continue
        local = f"/tmp/models/{m.replace('/', '_')}"
        os.makedirs(local, exist_ok=True)
        for f in FILES:  # random reads from a 3 GB file are far quicker from local disk
            shutil.copyfile(f"/vol/{m}/{f}", f"{local}/{f}")
        sp = Space(local)
        rows = aoty_rows(sp)
        V = np.zeros((n_items, sp.V.shape[1]), np.float32)
        V[rows >= 0] = sp.V[rows[rows >= 0]]
        spaces[m] = V
        print("loaded", m, round(time.time() - t0), "s", flush=True)
        known &= rows >= 0
        info[m] = dict(albums_known=int((rows >= 0).sum()), median_listeners=int(np.median(np.asarray(sp.n_users)[rows[rows >= 0]])))
    test = np.load(ROOT / "data/cache/bench/test_users.npy")
    rest = R[~R.user.isin(test) & known[R.item.to_numpy()]]
    big = rest.groupby("user").size()
    chosen = np.random.default_rng(1).permutation(big.index[big >= 50].to_numpy())[:n_prior]
    pop = lambda ids, fr: {u: (g.item.to_numpy(), g.rating.to_numpy() / 10.0) for u, g in fr[fr.user.isin(ids)].groupby("user") if g.rating.std() > 0}  # noqa: E731
    train, tst = pop(chosen, rest), pop(test, R[known[R.item.to_numpy()]])
    tst = {u: v for u, v in tst.items() if len(v[1]) >= 60}
    eras = {"all": lambda y: np.ones(len(y), bool), "to 2013": lambda y: y <= 2013, "2014 on": lambda y: y >= 2014}

    ps = {m: prior.learn(((spaces[m][i], y, artist[i]) for i, y in train.values())) for m in models}
    print("priors learned", round(time.time() - t0), "s", flush=True)

    ratings_like, listening_like = [m for m in models if m.endswith(".npy")], [m for m in models if not m.endswith(".npy")]

    def one(Xs, y, g, yr):
        out, preds = {}, {}
        for m, p in ps.items():
            preds[m] = pred = prior.oof(p, Xs[m], y, g)
            for e, f in eras.items():
                k = f(yr)
                out[m, e] = spearmanr(y[k], pred[k]).statistic if k.sum() >= 20 and y[k].std() > 0 else np.nan
        for a in ratings_like:  # a ratings model's prediction mixed with a listening model's, as the app does
            for b in listening_like:
                for w in (0.1, 0.2, 0.3):
                    out[f"{a} + {w} x {b}", "all"] = spearmanr(y, (1 - w) * preds[a] + w * preds[b]).statistic
        return out

    # worker processes, not threads: many threads calling into numpy's BLAS at once crashed intermittently
    jobs = [delayed(one)({m: spaces[m][i] for m in models}, y, artist[i], year[i]) for i, y in tst.values() if len(np.unique(artist[i])) >= 5]
    print(len(jobs), "users to score", round(time.time() - t0), "s", flush=True)
    df = pd.DataFrame(Parallel(n_jobs=16, batch_size=32)(jobs))
    res = dict(albums_in_common=int(known.sum()), share_to_2013=round(float(np.mean(year[known] <= 2013)), 3), users=len(df),
               wall_s=round(time.time() - t0), models={})
    for m in models:
        res["models"][m] = dict(**info[m], discount=ps[m].discount, scores={e: round(float(df[m, e].mean()), 4) for e in eras})
        if m != models[0]:
            d = {e: (df[m, e] - df[models[0], e]).dropna() for e in eras}
            res["models"][m]["vs_first"] = {e: [round(float(v.mean()), 4), round(float(v.std() / np.sqrt(len(v))), 4)] for e, v in d.items()}
    res["blends"] = {c[0]: round(float(df[c].mean()), 4) for c in df.columns if " x " in c[0]}
    print(res, flush=True)
    return res


@app.local_entrypoint()
def main(models: str):
    import json

    print(json.dumps(bench.remote(models.split(",")), indent=1))
