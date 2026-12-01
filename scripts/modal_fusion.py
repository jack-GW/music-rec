"""Does knowing who listens to a release help place it in the ratings space when nobody has rated it?

The ratings model gives an unrated release a vector from a small network over a frozen LLM embedding of its name.
This trains that network three ways (name only, the listening model's vector only, both) with a fifth of all
artists removed from training, then has the benchmark's 1,500 held-out users rank their ratings of those unseen
albums: each user's taste is fitted on the albums the model did see, with the learned prior the app uses.
For comparison it also scores the listening space on its own, which is how the app treats such albums today.

Everything it reads is already on Modal: ratings under bench/data on "music-rec-lb" (see scripts/modal_bench.py),
name embeddings on "music-rec-hf-cache" (scripts/modal_llm_embed.py), the listening model under <tag>/model.

Usage: modal run scripts/modal_fusion.py        or deploy and spawn `run`
"""
import modal

app = modal.App("music-rec-fusion")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.8,<3", "numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "joblib", "threadpoolctl", "rapidfuzz", "requests")
    .env({"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    .add_local_python_source("musicrec")
)
vol, cache = modal.Volume.from_name("music-rec-lb"), modal.Volume.from_name("music-rec-hf-cache")
LB_FILES = ["meta.json", "mu.npy", "sd.npy", "n_users.npy", "album_keys.npy", "album_rows.npy", "track_keys.npy", "track_rows.npy", "items.npy"]


@app.function(image=image, gpu="L40S", volumes={"/vol": vol, "/cache": cache}, cpu=8, memory=48 * 1024, timeout=3 * 3600)
def run(lb_model: str = "full-2789/model", cold_share: float = 0.2, epochs: int = 12, variants: list[str] | None = None, save: str = "") -> dict:
    import os
    import shutil
    import time

    import numpy as np
    import pandas as pd
    from joblib import Parallel, delayed
    from scipy.stats import spearmanr

    if not os.path.exists("/data"):
        os.symlink("/vol/bench/data", "/data")
    from musicrec import prior
    from musicrec.cf import zscore_by_user
    from musicrec.deezer import norm
    from musicrec.hybrid import item_vectors, train
    from musicrec.listen import Space, aoty_rows
    from musicrec.load import ROOT

    t0 = time.time()
    A = pd.read_parquet(ROOT / "data/external/aoty/albums.parquet").sort_values("item").reset_index(drop=True)
    R = pd.read_parquet(ROOT / "data/external/aoty/ratings.parquet")
    n = len(A)
    artist = pd.factorize(A.artist.fillna("").map(norm))[0]
    test = np.load(ROOT / "data/cache/bench/test_users.npy")
    E = np.load("/cache/out/aoty_qwen3_emb_8b.npy")
    assert len(E) == n, (len(E), n)

    os.makedirs("/tmp/lb", exist_ok=True)
    for f in LB_FILES:
        shutil.copyfile(f"/vol/{lb_model}/{f}", f"/tmp/lb/{f}")
    sp = Space("/tmp/lb")
    rows = aoty_rows(sp)
    has = rows >= 0
    L = np.zeros((n, sp.V.shape[1]), np.float32)
    L[has] = sp.V[rows[has]]

    # albums the ratings model never sees: every album by a random fifth of the artists
    rng = np.random.default_rng(0)
    cold = np.isin(artist, rng.permutation(artist.max() + 1)[: int(cold_share * (artist.max() + 1))])
    print(f"{int(cold.sum())} of {n} albums held out of training; {int((cold & has).sum())} of them have listeners", flush=True)

    Rtr = R[~R.user.isin(test)]
    C = pd.read_parquet(ROOT / "data/external/critics/ratings.parquet")
    C["user"] = pd.factorize(C.critic)[0] + Rtr.user.max() + 1
    Rz = zscore_by_user(pd.concat([Rtr, C[["user", "item", "rating"]]], ignore_index=True))
    n_users = int(Rz.user.max()) + 1

    # the listening vector as tower input: about unit length like the name embedding, plus a flag for "no listeners"
    Lin = np.hstack([L / np.sqrt(L.shape[1]), has[:, None].astype(np.float32)]).astype(np.float16)
    inputs = {"name": E, "listening": Lin, "both": np.hstack([E, Lin])}

    warm = ~cold
    by_user = lambda fr: {u: (g.item.to_numpy(), g.rating.to_numpy() / 10.0) for u, g in fr.groupby("user")}  # noqa: E731
    big = Rtr[warm[Rtr.item.to_numpy()]].groupby("user").size()
    chosen = np.random.default_rng(1).permutation(big.index[big >= 50].to_numpy())[:3000]
    train_users, test_users = by_user(Rtr[Rtr.user.isin(chosen)]), by_user(R[R.user.isin(test)])

    def cold_eval(V: np.ndarray, usable: np.ndarray) -> pd.Series:
        """Per test user: taste fitted on the albums the model saw, rank correlation on the held-out ones.
        `usable` marks albums this space has a vector for."""
        m, s = V[warm & usable].mean(0), V[warm & usable].std(0) + 1e-6
        X = (V - m) / s
        fit_on, ask = warm & usable, cold & usable & has  # every method is asked about the same albums
        pop = ((X[i[fit_on[i]]], y[fit_on[i]], artist[i[fit_on[i]]]) for i, y in train_users.values() if fit_on[i].sum() >= 30 and y[fit_on[i]].std() > 0)
        p = prior.learn(pop)

        def one(u, i, y):
            a, b = fit_on[i], ask[i]
            if a.sum() < 40 or b.sum() < 15 or y[a].std() == 0 or y[b].std() == 0:
                return None
            return u, p.fit(X[i[a]], y[a]).predict(X[i[b]]), y[b]

        out = [r for r in Parallel(n_jobs=8, prefer="threads")(delayed(one)(u, i, y) for u, (i, y) in test_users.items()) if r]
        return pd.Series({u: (pred, y) for u, pred, y in out})

    preds = {"listening space alone": cold_eval(L, has)}
    res = {"cold_albums": int(cold.sum()), "cold_with_listeners": int((cold & has).sum()), "train": {}}
    for name in variants or list(inputs):
        t1 = time.time()
        model = train(Rz, inputs[name], n_users, cold_items=np.flatnonzero(cold), d=64, epochs=epochs, dev="cuda")
        V = item_vectors(model, inputs[name], np.arange(n))  # held-out albums have no learned residual: the tower alone
        res["train"][name] = round(time.time() - t1)
        preds[f"tower on {name}"] = cold_eval(V, np.ones(n, bool))
        if save:
            os.makedirs(f"/vol/{save}", exist_ok=True)
            np.save(f"/vol/{save}/vectors_{name}.npy", V)
        print(name, "done", round(time.time() - t0), "s", flush=True)
    users = sorted(set.intersection(*(set(s.index) for s in preds.values())))
    rho = pd.DataFrame({k: [spearmanr(s[u][1], s[u][0]).statistic for u in users] for k, s in preds.items()}, index=users)
    for a, b, w in (("tower on name", "listening space alone", 0.5), ("tower on both", "listening space alone", 0.5)):
        if a in preds:  # two predictions averaged, the way the app blends its two spaces today
            rho[f"{a} + {b}, averaged"] = [spearmanr(preds[a][u][1], w * preds[a][u][0] + (1 - w) * preds[b][u][0]).statistic for u in users]
    base = "tower on name" if "tower on name" in rho else rho.columns[0]
    res.update(users=len(users), albums_per_user=float(np.median([len(preds[base][u][1]) for u in users])), scores={}, vs_name_tower={})
    for k in rho:
        d = rho[k] - rho[base]
        res["scores"][k] = round(float(rho[k].mean()), 4)
        res["vs_name_tower"][k] = [round(float(d.mean()), 4), round(float(d.std() / np.sqrt(len(d))), 4)]
    if save:
        vol.commit()
    res["wall_s"] = round(time.time() - t0)
    print(res, flush=True)
    return res


@app.local_entrypoint()
def main():
    import json

    print(json.dumps(run.remote(), indent=1))
