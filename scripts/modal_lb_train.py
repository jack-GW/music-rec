"""Train the listening-behaviour model on the full ListenBrainz tables, on a Modal GPU.

Reads <tag>/out/{albums,tracks,user_albums,user_tracks}.parquet from the "music-rec-lb" volume
(written by scripts/modal_listenbrainz.py) and writes <tag>/model/: items.npy (float16, one row per
item, d columns + bias), albums.parquet and tracks.parquet (row, ids, names, n_users).

Usage: modal run scripts/modal_lb_train.py --tag full-2789 [--d 128] [--epochs 6] [--min-track-users 10]
"""
import json
from pathlib import Path

import modal

app = modal.App("music-rec-lb-train")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "numpy", "pyarrow", "pandas")
    .add_local_file(Path(__file__).resolve().parents[1] / "src" / "musicrec" / "implicit.py", "/root/implicit.py")
)
vol = modal.Volume.from_name("music-rec-lb")


@app.function(image=image, gpu=["A100-80GB", "H100"], memory=120_000, cpu=8, volumes={"/vol": vol}, timeout=4 * 3600)
def train(tag: str, d: int = 128, epochs: int = 6, min_album_users: int = 5, min_track_users: int = 10, batch: int = 1 << 19,
          negatives: int = 16) -> dict:
    import time

    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    import torch

    import implicit

    t0 = time.time()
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

    def remap(ids: np.ndarray, keep: np.ndarray, to: np.ndarray) -> np.ndarray:
        lut = np.full(int(max(ids.max(), keep.max())) + 1, -1, dtype=np.int64)
        lut[keep] = to
        return lut[ids]

    ua = pq.read_table(f"{out}/user_albums.parquet", columns=["user_id", "album_id", "plays"])
    ut = pq.read_table(f"{out}/user_tracks.parquet", columns=["user_id", "track_id", "plays"])
    ia = remap(ua["album_id"].to_numpy(), albums.album_id.to_numpy(), ca)
    it = remap(ut["track_id"].to_numpy(), tracks.track_id.to_numpy(), na + ct)
    u = np.concatenate([ua["user_id"].to_numpy()[ia >= 0], ut["user_id"].to_numpy()[it >= 0]])
    plays = np.concatenate([ua["plays"].to_numpy()[ia >= 0], ut["plays"].to_numpy()[it >= 0]]).astype(np.int64)
    i = np.concatenate([ia[ia >= 0], it[it >= 0]])
    del ua, ut, ia, it
    users, u = np.unique(u, return_inverse=True)
    # after merging variants a listener can hold several rows for one item: add their plays together
    code = u.astype(np.int64) * (na + nt) + i
    code, inv = np.unique(code, return_inverse=True)
    plays = np.bincount(inv, weights=plays).astype(np.float32)
    u, i = (code // (na + nt)).astype(np.int32), (code % (na + nt)).astype(np.int32)
    del code, inv
    n_listeners = np.bincount(i, minlength=na + nt).astype(np.int32)
    print(f"{len(users):,} listeners, {na:,} albums ({(ca != np.arange(na)).sum():,} variants merged), {nt:,} tracks "
          f"({(ct != np.arange(nt)).sum():,} merged), {len(u):,} pairs; loaded in {time.time() - t0:.0f}s", flush=True)

    t1 = time.time()
    model = implicit.train(u, i, plays, len(users), na + nt, [(0, na), (na, na + nt)], d=d, epochs=epochs, batch=batch,
                           negatives=negatives, dev="cuda")
    V = np.c_[model.items.weight.detach().cpu().numpy(), model.bias.weight.detach().cpu().numpy()].astype(np.float16)
    import os

    os.makedirs(f"/vol/{tag}/model", exist_ok=True)
    np.save(f"/vol/{tag}/model/items.npy", V)
    np.save(f"/vol/{tag}/model/n_users.npy", n_listeners)
    # `row` is where an item's vector lives; a variant points at the row of the item it was merged into
    albums.assign(row=ca, variant=ca != np.arange(na)).to_parquet(f"/vol/{tag}/model/albums.parquet", index=False)
    tracks.assign(row=na + ct, variant=ct != np.arange(nt)).to_parquet(f"/vol/{tag}/model/tracks.parquet", index=False)
    vol.commit()
    return {"listeners": int(len(users)), "albums": na, "tracks": nt, "pairs": int(len(u)), "d": d, "epochs": epochs,
            "load_s": round(t1 - t0), "train_s": round(time.time() - t1)}


@app.local_entrypoint()
def main(tag: str, d: int = 128, epochs: int = 6, min_album_users: int = 5, min_track_users: int = 10, negatives: int = 16):
    res = train.remote(tag, d, epochs, min_album_users, min_track_users, negatives=negatives)
    Path(__file__).resolve().parents[1].joinpath("data", "cache", f"lb_train_{tag}.json").write_text(json.dumps(res, indent=1))
    print(res)
