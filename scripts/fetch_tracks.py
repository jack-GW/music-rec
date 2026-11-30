"""Fetch track lists for the albums a listener is most likely to love, so songs can be scored individually.

Usage: python scripts/fetch_tracks.py [--user default] [--top 3000]
Writes tracks into the catalogue database (data/catalog.db) and data/processed/album_tracks.parquet
(item, dz_album, dz_track, title, position, rank, duration, isrc).
"""
import argparse
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from musicrec import deezer
from musicrec.catalog import connect
from musicrec.load import ROOT
from musicrec.recommender import EXTRA_ITEMS, Recommender, shrink

ap = argparse.ArgumentParser()
ap.add_argument("--user", default="default")
ap.add_argument("--top", type=int, default=3000)
args = ap.parse_args()
deezer.MIN_INTERVAL = 0.2

rec = Recommender(args.user)
A = pd.read_parquet(ROOT / "data/external/aoty/albums.parquet")
L = pd.read_parquet(ROOT / "data/processed/aoty_dz_links.parquet")
core = A.merge(L, left_on="item", right_on="aoty_item")[["item", "dz_album", "n"]]
core["score"] = shrink(rec.predict(core["item"].to_numpy()), core.n, rec.b)
pool = [core[["item", "dz_album", "score"]]]
if EXTRA_ITEMS.exists():
    X = pd.read_parquet(EXTRA_ITEMS)
    X["score"] = shrink(rec.predict(X["item"].to_numpy()), np.nan, rec.b)
    pool.append(X[["item", "dz_album", "score"]])
top = pd.concat(pool).sort_values("score", ascending=False).drop_duplicates("dz_album").head(args.top)

con = connect()
have = {r[0] for r in con.execute("SELECT DISTINCT dz_album FROM tracks")}
todo = top[~top.dz_album.isin(have)]
print(f"{len(top):,} albums wanted, {len(todo):,} to fetch", flush=True)
with ThreadPoolExecutor(4) as ex:
    for n, (alb, tracks) in enumerate(zip(todo.dz_album, ex.map(lambda a: deezer.album_tracks(int(a)), todo.dz_album))):
        con.executemany("INSERT OR IGNORE INTO tracks(dz_track,dz_album,title,isrc,duration,rank,position) VALUES(?,?,?,?,?,?,?)",
                        [(t["dz_track"], int(alb), t["title"], t["isrc"], t["duration"], t["rank"], t["position"]) for t in tracks])
        if n % 200 == 0:
            con.commit()
            print(f"{n:,}/{len(todo):,}", flush=True)
con.commit()
t = pd.read_sql("SELECT * FROM tracks", con).merge(top[["item", "dz_album"]], on="dz_album")
t.to_parquet(ROOT / "data/processed/album_tracks.parquet", index=False)
print(f"{len(t):,} tracks across {t.dz_album.nunique():,} albums")
