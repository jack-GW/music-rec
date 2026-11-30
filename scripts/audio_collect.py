"""Collect audio embeddings for albums that have community ratings, to train audio against
the collaborative signal at scale (rather than against one listener's ratings).

Samples catalogue albums that are linked to Deezer, downloads up to k previews each, embeds
them with CLAP and deletes the audio. Resumable.
Output: data/processed/audio_albums.parquet (aoty_item, dz_album, track_ids) + data/embeddings/clap_music.npz
Usage: python scripts/audio_collect.py [--n 6000] [--k 3] [--min-ratings 15]
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from musicrec import deezer
from musicrec.audio import Store, embed_tracks
from musicrec.load import ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=6000)
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--min-ratings", type=int, default=15)
args = ap.parse_args()
deezer.MIN_INTERVAL = 0.25  # share Deezer's rate limit with the crawler

A = pd.read_parquet(ROOT / "data/external/aoty/albums.parquet")
L = pd.read_parquet(ROOT / "data/processed/aoty_dz_links.parquet").merge(A[["item", "n"]], left_on="aoty_item", right_on="item")
J = set(pd.read_parquet(ROOT / "data/processed/john_aoty.parquet")["item"])
pool = L[L.n >= args.min_ratings]
# always include the albums used as the held-out test, then a random sample of the rest
todo = pd.concat([pool[pool.aoty_item.isin(J)], pool[~pool.aoty_item.isin(J)].sample(frac=1, random_state=0)]).head(args.n)
print(f"{len(pool):,} linked albums with {args.min_ratings}+ ratings; collecting {len(todo):,} ({todo.aoty_item.isin(J).sum()} held-out test albums)", flush=True)

out = ROOT / "data/processed/audio_albums.parquet"
done = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["aoty_item", "dz_album", "track_ids"])
rows = done.to_dict("records")
seen = set(done.aoty_item)
store = Store()
todo = todo[~todo.aoty_item.isin(seen)]
for start in range(0, len(todo), 200):
    chunk = todo.iloc[start : start + 200]
    with ThreadPoolExecutor(6) as ex:
        tracks = list(ex.map(lambda a: deezer.fetch_album_previews(int(a), args.k), chunk.dz_album))
    store = embed_tracks([t for ts in tracks for t in ts], store, delete_audio=True)
    rows += [{"aoty_item": int(i), "dz_album": int(a), "track_ids": json.dumps([t for t in ts if t in store])}
             for i, a, ts in zip(chunk.aoty_item, chunk.dz_album, tracks)]
    pd.DataFrame(rows).to_parquet(out, index=False)
    print(f"{len(rows):,} albums collected, {len(store.ids):,} tracks embedded", flush=True)
print("done")
