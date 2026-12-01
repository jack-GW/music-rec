"""Does knowing who listens to a release help place it in the ratings space when nobody has rated it?

The ratings model gives an unrated release a vector from a small network over a frozen LLM embedding of its name.
This trains that network three ways (name only, the listening model's vector only, both) with a fifth of all
artists removed from training, then has the benchmark's 1,500 held-out users rank their ratings of those unseen
albums: each user's taste is fitted on the albums the model did see, with the learned prior the app uses.
For comparison it also scores the listening space on its own, which is how the app treats such albums today.

Everything it reads is already on Modal: ratings under bench/data on "music-rec-lb" (see scripts/modal_bench.py),
name embeddings on "music-rec-hf-cache" (scripts/modal_llm_embed.py), the listening model under <tag>/model.

Training (torch, GPU) and scoring (numpy and scikit-learn in threads, CPU) run as separate functions: in one
process the scoring step crashed with a segmentation fault.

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


def _setup(lb_model: str, cold_share: float) -> dict:
    """What both steps need: albums, ratings, the listening vector of each album, and which albums are held out."""
    import os
    import shutil

    import numpy as np
    import pandas as pd

    if not os.path.exists("/data"):
        os.symlink("/vol/bench/data", "/data")
    from musicrec.deezer import norm
    from musicrec.listen import Space, aoty_rows
    from musicrec.load import ROOT

    A = pd.read_parquet(ROOT / "data/external/aoty/albums.parquet").sort_values("item").reset_index(drop=True)
    R = pd.read_parquet(ROOT / "data/external/aoty/ratings.parquet")
    artist = pd.factorize(A.artist.fillna("").map(norm))[0]
    test = np.load(ROOT / "data/cache/bench/test_users.npy")
    os.makedirs("/tmp/lb", exist_ok=True)
    for f in LB_FILES:
        shutil.copyfile(f"/vol/{lb_model}/{f}", f"/tmp/lb/{f}")
    sp = Space("/tmp/lb")
    rows = aoty_rows(sp)
    has = rows >= 0
    L = np.zeros((len(A), sp.V.shape[1]), np.float32)
    L[has] = sp.V[rows[has]]
    # albums the ratings model never sees: every album by a random share of the artists
    cold = np.isin(artist, np.random.default_rng(0).permutation(artist.max() + 1)[: int(cold_share * (artist.max() + 1))])
    return dict(n=len(A), R=R, artist=artist, test=test, has=has, L=L, cold=cold, root=ROOT)


@app.function(image=image, gpu=["L40S", "A100", "A10"], volumes={"/vol": vol, "/cache": cache}, cpu=4, memory=32 * 1024, timeout=3600)
def train_vectors(name: str, lb_model: str, cold_share: float, epochs: int, save: str) -> dict:
    """Train the ratings model with one kind of tower input and save every album's vector."""
    import os
    import time

    import numpy as np
    import pandas as pd

    S = _setup(lb_model, cold_share)
    from musicrec.cf import zscore_by_user
    from musicrec.hybrid import item_vectors, train

    t0 = time.time()
    n, L, has, cold = S["n"], S["L"], S["has"], S["cold"]
    E = np.load("/cache/out/aoty_qwen3_emb_8b.npy")
    assert len(E) == n, (len(E), n)
    Rtr = S["R"][~S["R"].user.isin(S["test"])]
    C = pd.read_parquet(S["root"] / "data/external/critics/ratings.parquet")
    C["user"] = pd.factorize(C.critic)[0] + Rtr.user.max() + 1
    Rz = zscore_by_user(pd.concat([Rtr, C[["user", "item", "rating"]]], ignore_index=True))
    # the listening vector as tower input: about unit length like the name embedding, plus a flag for "no listeners"
    Lin = np.hstack([L / np.sqrt(L.shape[1]), has[:, None].astype(np.float32)]).astype(np.float16)
    one = np.ones((n, 1), np.float16)
    # "mixed": one tower for every case. The name block and the listening block are each hidden at random in
    # training; "mixed@0.6,0.3" sets how often (name, listening).
    base, _, dr = name.partition("@")
    X = {"name": E, "listening": Lin, "both": np.hstack([E, Lin]), "mixed": np.hstack([E, one, Lin])}[base]
    w = E.shape[1] + 1
    kw = dict(blocks=[(0, w), (w, X.shape[1])], block_drop=[float(x) for x in dr.split(",")] if dr else 0.3) if base == "mixed" else {}
    print(name, "training on", len(Rz), "ratings, input width", X.shape[1], flush=True)
    model = train(Rz, X, int(Rz.user.max()) + 1, cold_items=np.flatnonzero(cold), d=64, epochs=epochs, dev="cuda", **kw)
    V = item_vectors(model, X, np.arange(n))  # held-out albums have no learned residual: the tower alone
    os.makedirs(f"/vol/{save}", exist_ok=True)
    out = {name: V}
    if base == "mixed":  # the same model asked about held-out albums with only one kind of evidence
        for kind, (c0, c1) in (("listening", (0, w)), ("name", (w, X.shape[1]))):
            Xk = X.copy()
            Xk[:, c0:c1] = 0
            Vk = V.copy()
            Vk[cold] = item_vectors(model, Xk)[cold]
            out[f"{name}, {kind} only"] = Vk
        import torch

        torch.save({"state": model.state_dict(), "d_in": X.shape[1], "name_width": w, "n_users": int(Rz.user.max()) + 1, "n_items": n}, f"/vol/{save}/{name}.pt")
    for k, v in out.items():
        np.save(f"/vol/{save}/vectors_{k}.npy", v)
    vol.commit()
    return dict(name=name, saved=list(out), train_s=round(time.time() - t0))


@app.function(image=image, volumes={"/vol": vol}, cpu=8, memory=32 * 1024, timeout=3600)
def evaluate(names: list[str], lb_model: str, cold_share: float, save: str) -> dict:
    """The benchmark's held-out users on the albums the ratings model never saw. No torch in this process."""
    import time

    import numpy as np
    import pandas as pd
    from joblib import Parallel, delayed
    from scipy.stats import spearmanr

    t0 = time.time()
    vol.reload()
    S = _setup(lb_model, cold_share)
    from musicrec import prior

    n, R, artist, test, has, L, cold = S["n"], S["R"], S["artist"], S["test"], S["has"], S["L"], S["cold"]
    warm = ~cold
    Rtr = R[~R.user.isin(test)]
    by_user = lambda fr: {u: (g.item.to_numpy(), g.rating.to_numpy() / 10.0) for u, g in fr.groupby("user")}  # noqa: E731
    big = Rtr[warm[Rtr.item.to_numpy()]].groupby("user").size()
    chosen = np.random.default_rng(1).permutation(big.index[big >= 50].to_numpy())[:3000]
    train_users, test_users = by_user(Rtr[Rtr.user.isin(chosen)]), by_user(R[R.user.isin(test)])
    print("data ready", round(time.time() - t0), "s", flush=True)

    def cold_eval(V: np.ndarray, usable: np.ndarray) -> pd.Series:
        """Per test user: taste fitted on the albums the model saw, predictions for the held-out ones.
        `usable` marks albums this space has a vector for; every method is asked about the same albums."""
        m, s = V[warm & usable].mean(0), V[warm & usable].std(0) + 1e-6
        X = ((V - m) / s).astype(np.float64)
        fit_on, ask = warm & usable, cold & usable & has
        pop = ((X[i[fit_on[i]]], y[fit_on[i]], artist[i[fit_on[i]]]) for i, y in train_users.values() if fit_on[i].sum() >= 30 and y[fit_on[i]].std() > 0)
        p = prior.learn(pop)

        def one(u, Xa, ya, Xb, yb):
            return u, p.fit(Xa, ya).predict(Xb), yb

        jobs = []
        for u, (i, y) in test_users.items():
            a, b = fit_on[i], ask[i]
            if a.sum() >= 40 and b.sum() >= 15 and y[a].std() > 0 and y[b].std() > 0:
                jobs.append(delayed(one)(u, X[i[a]], y[a], X[i[b]], y[b]))
        # worker processes, not threads: many threads calling into numpy's BLAS at once crashed intermittently
        return pd.Series({u: (pred, y) for u, pred, y in Parallel(n_jobs=8)(jobs)})

    preds = {"listening space alone": cold_eval(L, has)}
    print("listening space scored", round(time.time() - t0), "s", flush=True)
    for name in names:
        preds[f"tower on {name}"] = cold_eval(np.load(f"/vol/{save}/vectors_{name}.npy"), np.ones(n, bool))
        print(name, "scored", round(time.time() - t0), "s", flush=True)
    if "mixed" in names:  # or one taste vector fitted over both spaces side by side
        preds["tower on mixed and listening space, one fit"] = cold_eval(np.hstack([np.load(f"/vol/{save}/vectors_mixed.npy"), L]), has)
    users = sorted(set.intersection(*(set(s.index) for s in preds.values())))
    rho = pd.DataFrame({k: [spearmanr(s[u][1], s[u][0]).statistic for u in users] for k, s in preds.items()}, index=users)
    b = "listening space alone"
    for a in [k for k in preds if k != b]:  # two predictions averaged, the way the app blends its two spaces today
        rho[f"{a} + {b}, averaged"] = [spearmanr(preds[a][u][1], 0.5 * preds[a][u][0] + 0.5 * preds[b][u][0]).statistic for u in users]
    base = "tower on name" if "tower on name" in rho else rho.columns[0]
    res = dict(cold_albums=int(cold.sum()), cold_with_listeners=int((cold & has).sum()), users=len(users),
               albums_per_user=float(np.median([len(preds[base][u][1]) for u in users])), scores={}, vs_name_tower={})
    for k in rho:
        d = rho[k] - rho[base]
        res["scores"][k] = round(float(rho[k].mean()), 4)
        res["vs_name_tower"][k] = [round(float(d.mean()), 4), round(float(d.std() / np.sqrt(len(d))), 4)]
    res["wall_s"] = round(time.time() - t0)
    print(res, flush=True)
    return res


@app.function(image=image, gpu=["L40S", "A100", "A10"], volumes={"/vol": vol, "/cache": cache}, cpu=8, memory=64 * 1024, timeout=3 * 3600)
def produce(lb_model: str = "full-2789/model", drops: tuple = (0.8, 0.2), epochs: int = 12, out: str = "fused") -> dict:
    """The model for the app: the mixed tower trained on every rating, then every item placed with what is known of it.
    Writes to <out>/ on the volume:
      hybrid_fused.npz   full (tower + learned residual) and content (tower alone) for the rated catalogue, and .pt weights
      lb_fused.npy       a ratings-space vector for every row of the listening model, from its listening vector alone
      dz_vectors.npy     one row per row of data/processed/dz_albums.parquet: name, plus listening vector where the
                         release is found in the listening model (for scripts/add_cold_items.py --vectors)"""
    import json
    import os
    import time

    import numpy as np
    import pandas as pd
    import torch

    S = _setup(lb_model, 0.0)
    from musicrec.cf import zscore_by_user
    from musicrec.hybrid import item_vectors, train
    from musicrec.listen import Space

    t0 = time.time()
    n, L, has, R = S["n"], S["L"], S["has"], S["R"]
    E = np.load("/cache/out/aoty_qwen3_emb_8b.npy")
    C = pd.read_parquet(S["root"] / "data/external/critics/ratings.parquet")
    C["user"] = pd.factorize(C.critic)[0] + R.user.max() + 1
    Rz = zscore_by_user(pd.concat([R, C[["user", "item", "rating"]]], ignore_index=True))
    dl, w = L.shape[1], E.shape[1] + 1
    scale = np.sqrt(dl)
    X = np.hstack([E, np.ones((n, 1), np.float16), (L / scale).astype(np.float16), has[:, None].astype(np.float16)])
    model = train(Rz, X, int(Rz.user.max()) + 1, d=64, epochs=epochs, dev="cuda", blocks=[(0, w), (w, X.shape[1])], block_drop=list(drops))
    os.makedirs(f"/vol/{out}", exist_ok=True)
    np.savez(f"/vol/{out}/hybrid_fused.npz", full=item_vectors(model, X, np.arange(n)), content=item_vectors(model, X))
    torch.save({"state": model.state_dict(), "d": 64, "d_in": X.shape[1], "n_users": int(Rz.user.max()) + 1, "n_items": n, "name_width": w,
                "listening_width": dl, "drops": list(drops), "lb_model": lb_model}, f"/vol/{out}/hybrid_fused.pt")
    res = dict(ratings=len(Rz), albums=n, albums_with_listeners=int(has.sum()), train_s=round(time.time() - t0))
    print(res, flush=True)

    def tower(Lstd: np.ndarray, Ename: np.ndarray | None = None, known: np.ndarray | None = None) -> np.ndarray:
        """Vectors from the tower alone. Lstd: standardised listening vectors (rows of zeros where unknown)."""
        out_ = np.empty((len(Lstd), 65), np.float32)
        with torch.no_grad():
            for a in range(0, len(Lstd), 1 << 15):
                b = min(len(Lstd), a + (1 << 15))
                x = torch.zeros(b - a, X.shape[1], device="cuda")
                if Ename is not None:
                    x[:, : w - 1] = torch.from_numpy(Ename[a:b].astype(np.float32)).cuda()
                    x[:, w - 1] = 1
                x[:, w : w + dl] = torch.from_numpy(np.asarray(Lstd[a:b], dtype=np.float32)).cuda() / scale
                x[:, -1] = 1 if known is None else torch.from_numpy(known[a:b].astype(np.float32)).cuda()
                out_[a:b] = model.tower(x).cpu().numpy()
        return out_

    sp = Space("/tmp/lb")
    lb = np.empty((len(sp.V), 65), np.float16)
    for a in range(0, len(sp.V), 1 << 20):  # every album and track the listening model knows, from its listening vector
        lb[a : a + (1 << 20)] = tower(sp.V[a : a + (1 << 20)])
    np.save(f"/vol/{out}/lb_fused.npy", lb)
    res.update(lb_rows=len(lb), lb_s=round(time.time() - t0))
    print(res, flush=True)

    D = pd.read_parquet(S["root"] / "data/processed/dz_albums.parquet")
    Ed = np.load("/cache/out/dz_qwen3_emb_8b.npy")
    assert len(Ed) == len(D), (len(Ed), len(D))
    keys = [sp.find_album(str(a), str(t)) for a, t in zip(D.artist, D.title)]
    rows = np.array([-1 if k is None else sp.album_row(k) for k in keys])
    Ld = np.zeros((len(D), dl), np.float32)
    Ld[rows >= 0] = sp.V[rows[rows >= 0]]
    np.save(f"/vol/{out}/dz_vectors.npy", tower(Ld, Ed, rows >= 0))
    res.update(dz_albums=len(D), dz_with_listeners=int((rows >= 0).sum()), wall_s=round(time.time() - t0))
    with open(f"/vol/{out}/meta.json", "w") as f:
        json.dump(res, f)
    vol.commit()
    print(res, flush=True)
    return res


@app.function(image=image, cpu=0.5, memory=1024, timeout=3 * 3600)
def run(lb_model: str = "full-2789/model", cold_share: float = 0.2, epochs: int = 12, variants: list[str] | None = None,
        save: str = "fusion", score: bool = True) -> dict:
    """`cold_share=0, score=False` just trains on every album and saves the vectors, e.g. for scripts/modal_bench.py."""
    trained = list(train_vectors.starmap([(v, lb_model, cold_share, epochs, save) for v in variants or ["name", "listening", "both", "mixed"]]))
    res = evaluate.remote([k for t in trained for k in t["saved"]], lb_model, cold_share, save) if score else {}
    res["train"] = trained
    return res


@app.local_entrypoint()
def main():
    import json

    print(json.dumps(run.remote(), indent=1))
