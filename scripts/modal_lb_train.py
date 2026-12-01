"""Train the listening-behaviour model on the listener x item tables, on a Modal GPU.

Reads <tag>/out/{albums,tracks,user_albums,user_tracks}.parquet from the "music-rec-lb" volume (written by
scripts/modal_listenbrainz.py, or by scripts/modal_mlhd.py for ListenBrainz and MLHD+ together: tag lbmlhd, with
group_split=100_000_000 so that MLHD+ listeners are only contrasted with music that existed in their data)
and writes <tag>/model/: items.npy (float16, one row per item,
d columns + bias), mu/sd/n_users.npy, sorted key -> row tables, albums.arrow and tracks.arrow (names), meta.json.

A complete model is saved to the volume after every epoch.

Usage (runs entirely on Modal, independent of this machine's connection):
  modal deploy scripts/modal_lb_train.py
  python -c "import modal; print(modal.Function.from_name('music-rec-lb-train', 'train').spawn('full-2789').object_id)"
or, tied to this terminal:  modal run scripts/modal_lb_train.py --tag full-2789
"""
import json
from pathlib import Path

import modal

app = modal.App("music-rec-lb-train")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.8,<3", "numpy", "pyarrow", "pandas", "scikit-learn", "scipy")  # 2.5 has no kernels for Modal's newest GPUs
    .add_local_file(Path(__file__).resolve().parents[1] / "src" / "musicrec" / "implicit.py", "/root/implicit.py")
)
vol = modal.Volume.from_name("music-rec-lb")


# The pairs alone take 55 GB of GPU memory, so nothing with 80 GB will do.
@app.function(image=image, gpu="H200", memory=200_000, cpu=16, volumes={"/vol": vol}, timeout=10 * 3600)
def train(tag: str, d: int = 128, epochs: int = 4, min_album_users: int = 10, min_track_users: int = 10, batch: int = 1 << 19,
          negatives: int = 16, neg_power: float = 0.0, neg_mix: float = 0.5, out_name: str = "model", probe: dict | None = None,
          group_split: int | None = None, max_batches: int | None = None) -> dict:
    """`probe` (optional) is one listener's held-out test: album keys with ratings and artist groups, and song keys with
    ratings. After every epoch the model is scored on it, so variants can be compared without downloading them.
    `group_split`: listeners with ids from this value up are a second group, whose negatives come only from items
    that group played. `max_batches` reads only that many 16.7M-row batches of each table, for a quick trial run."""
    import time

    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    import torch

    import implicit

    t0 = time.time()
    print("GPU:", torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB, torch {torch.__version__}", flush=True)
    out = f"/vol/{tag}/out"
    albums = pd.read_parquet(f"{out}/albums.parquet", columns=["album_id", "album_key", "artist_name", "release_name", "release_mbid", "n_users", "n_plays", "last_year"])
    tracks = pd.read_parquet(f"{out}/tracks.parquet", columns=["track_id", "track_key", "artist_name", "track_name", "recording_mbid", "n_users", "n_plays", "last_year"])
    albums = albums[albums.n_users >= min_album_users].reset_index(drop=True)
    tracks = tracks[tracks.n_users >= min_track_users].reset_index(drop=True)
    na, nt = len(albums), len(tracks)

    def canon(df, mbid: str) -> np.ndarray:
        """Row of the most-listened item sharing this item's MBID: merges 'feat.' and spelling variants."""
        has = df[mbid].notna() & (df[mbid] != "")
        first = df[has].reset_index().sort_values("n_users", ascending=False).drop_duplicates(mbid).set_index(mbid)["index"]
        return df[mbid].map(first).fillna(pd.Series(np.arange(len(df)), index=df.index)).astype(np.int64).to_numpy()

    ca, ct = canon(albums, "release_mbid"), canon(tracks, "recording_mbid")

    albums["last_year"] = albums.last_year.where(albums.last_year <= 2026)  # a few plays carry junk timestamps
    tracks["last_year"] = tracks.last_year.where(tracks.last_year <= 2026)

    # Billions of pairs: read straight into three flat arrays (10 bytes a pair) and never sort or copy them.
    files = [(pq.ParquetFile(f"{out}/user_albums.parquet"), "album_id", albums.album_id.to_numpy(), ca),
             (pq.ParquetFile(f"{out}/user_tracks.parquet"), "track_id", tracks.track_id.to_numpy(), na + ct)]
    total = sum(f.metadata.num_rows for f, *_ in files)
    u, i, plays = np.empty(total, np.int32), np.empty(total, np.int32), np.empty(total, np.uint16)
    n = 0
    for f, col, keep, to in files:
        lut = np.full(int(keep.max()) + 1, -1, dtype=np.int32)
        lut[keep] = to
        for k, bt in enumerate(f.iter_batches(batch_size=1 << 24, columns=["user_id", col, "plays"])):
            if max_batches is not None and k >= max_batches:
                break
            get = lambda c: bt.column(bt.schema.get_field_index(c)).to_numpy()  # noqa: E731
            ids = get(col)
            rows = np.where(ids < len(lut), lut[np.minimum(ids, len(lut) - 1)], -1)
            ok = rows >= 0
            m = int(ok.sum())
            u[n : n + m], i[n : n + m], plays[n : n + m] = get("user_id")[ok], rows[ok], np.minimum(get("plays")[ok], 65535)
            n += m
        print(f"read {col[:-3]} pairs, {n:,} so far, {time.time() - t0:.0f}s", flush=True)
    u, i, plays = u[:n], i[:n], plays[:n]
    # A listener who played two spellings that were merged into one item keeps two rows for it; that is rare
    # and harmless, and merging them would mean sorting everything.
    C = 1 << 27
    present = np.zeros(int(max(u[a : a + C].max() for a in range(0, n, C))) + 1, bool)
    n_listeners = np.zeros(na + nt, np.int64)
    for a in range(0, n, C):
        present[u[a : a + C]] = True
        n_listeners += np.bincount(i[a : a + C], minlength=na + nt)
    n_listeners = n_listeners.astype(np.int32)
    users = np.flatnonzero(present)
    dense = np.cumsum(present, dtype=np.int32) - 1
    for a in range(0, n, C):
        u[a : a + C] = dense[u[a : a + C]]
    del present, dense
    user_group = group_items = None
    if group_split is not None:
        user_group = (users >= group_split).astype(np.int64)
        seen = np.zeros(na + nt, bool)
        for a in range(0, n, C):
            seen[i[a : a + C][user_group[u[a : a + C]] == 1]] = True
        group_items = [np.arange(na + nt), np.flatnonzero(seen)]
        print(f"{int(user_group.sum()):,} listeners in the second group, contrasted with {int(seen.sum()):,} items", flush=True)
    print(f"{len(users):,} listeners, {na:,} albums ({(ca != np.arange(na)).sum():,} variants merged), {nt:,} tracks "
          f"({(ct != np.arange(nt)).sum():,} merged), {len(u):,} pairs; loaded in {time.time() - t0:.0f}s", flush=True)

    t1 = time.time()
    import os

    import pyarrow.feather as feather

    def export(model, ep: int) -> None:
        """Write a complete, loadable model to the volume. Runs after every epoch."""
        V = np.c_[model.items.weight.detach().cpu().numpy(), model.bias.weight.detach().cpu().numpy()].astype(np.float16)
        m = f"/vol/{tag}/{out_name}"
        os.makedirs(m, exist_ok=True)
        # Everything the laptop needs, in forms it can memory-map: vectors, their mean and spread over trained rows,
        # listeners per row, sorted key -> row tables (variants point at the row they were merged into), and names.
        np.save(f"{m}/items.npy", V)
        live = n_listeners > 0
        Vf = V[live][:: max(1, live.sum() // 2_000_000)].astype(np.float32)
        np.save(f"{m}/mu.npy", Vf.mean(0))
        np.save(f"{m}/sd.npy", Vf.std(0) + 1e-6)
        np.save(f"{m}/n_users.npy", n_listeners)
        for name, keys, rows in (("album", albums.album_key.to_numpy(np.uint64), ca), ("track", tracks.track_key.to_numpy(np.uint64), na + ct)):
            o = np.argsort(keys)
            np.save(f"{m}/{name}_keys.npy", keys[o])
            np.save(f"{m}/{name}_rows.npy", rows[o].astype(np.int32))
        a_out = albums.assign(row=ca, n_users=n_listeners[:na])[ca == np.arange(na)][["row", "artist_name", "release_name", "n_users", "last_year"]]
        t_out = tracks.assign(row=na + ct, n_users=n_listeners[na:])[ct == np.arange(nt)][["row", "artist_name", "track_name", "n_users", "last_year"]]
        feather.write_feather(a_out.rename(columns={"release_name": "title"}).reset_index(drop=True), f"{m}/albums.arrow", compression="uncompressed")
        feather.write_feather(t_out.rename(columns={"track_name": "title"}).reset_index(drop=True), f"{m}/tracks.arrow", compression="uncompressed")
        meta = {"n_albums": na, "n_items": na + nt, "d": d, "listeners": int(len(users)), "pairs": int(len(u)), "min_users": 30, "shrink_k": 20.0,
                "source": tag, "epochs_done": ep + 1}
        with open(f"{m}/meta.json", "w") as fh:
            json.dump(meta, fh)
        vol.commit()
        print(f"saved model after epoch {ep}", flush=True)
        if probe:
            try:  # the test must never be able to stop a training run
                scores.append({"epoch": ep, **probe_scores(V.astype(np.float32))})
            except Exception as e:
                scores.append({"epoch": ep, "error": repr(e)[:200]})
            print(out_name, scores[-1], flush=True)

    scores = []
    key_row = {"album": dict(zip(albums.album_key.to_numpy(np.uint64).tolist(), ca.tolist())),
               "track": dict(zip(tracks.track_key.to_numpy(np.uint64).tolist(), (na + ct).tolist()))} if probe else {}

    def probe_scores(V: np.ndarray) -> dict:
        from scipy.stats import spearmanr
        from sklearn.linear_model import RidgeCV
        from sklearn.model_selection import GroupKFold

        ar = [(key_row["album"].get(int(k)), y, g) for k, y, g in zip(probe["album_keys"], probe["album_y"], probe["album_g"])]
        ar = [x for x in ar if x[0] is not None]
        X, y, g = V[[x[0] for x in ar]], np.array([x[1] for x in ar], np.float32), np.array([x[2] for x in ar])
        oof = np.zeros(len(y))
        for a, b in GroupKFold(5).split(X, y, g):
            mu_, sd_ = X[a].mean(0), X[a].std(0) + 1e-6
            oof[b] = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit((X[a] - mu_) / sd_, y[a]).predict((X[b] - mu_) / sd_)
        sr = [(key_row["track"].get(int(k)), y_) for k, y_ in zip(probe["song_keys"], probe["song_y"])]
        sr = [x for x in sr if x[0] is not None]
        mu_, sd_ = X.mean(0), X.std(0) + 1e-6
        fit = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit((X - mu_) / sd_, y)
        songs = fit.predict((V[[x[0] for x in sr]] - mu_) / sd_)
        return {"albums": round(float(spearmanr(y, oof).statistic), 3), "songs": round(float(spearmanr([x[1] for x in sr], songs).statistic), 3),
                "n_albums": len(ar), "n_songs": len(sr)}

    implicit.train(u, i, plays, len(users), na + nt, [(0, na), (na, na + nt)], d=d, epochs=epochs, batch=batch,
                   negatives=negatives, dev="cuda", sparse=True, on_epoch=export, neg_power=neg_power, neg_mix=neg_mix,
                   user_group=user_group, group_items=group_items)
    vol.commit()
    return {"listeners": int(len(users)), "albums": na, "tracks": nt, "pairs": int(len(u)), "d": d, "epochs": epochs, "out_name": out_name,
            "neg_power": neg_power, "neg_mix": neg_mix, "probe": scores, "load_s": round(t1 - t0), "train_s": round(time.time() - t1)}


@app.local_entrypoint()
def main(tag: str, d: int = 128, epochs: int = 4, min_album_users: int = 10, min_track_users: int = 10, negatives: int = 16):
    res = train.remote(tag, d, epochs, min_album_users, min_track_users, negatives=negatives)
    Path(__file__).resolve().parents[1].joinpath("data", "cache", f"lb_train_{tag}.json").write_text(json.dumps(res, indent=1))
    print(res)
