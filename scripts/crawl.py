"""Grow the catalogue by breadth-first crawl of Deezer's related-artist graph.

Seeds are the artists in data/processed/rated_deezer.csv. Resumable: rerun at any time.
Usage: python scripts/crawl.py [--max-artists 100000] [--max-hop 6]
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from musicrec import deezer
from musicrec.catalog import connect
from musicrec.load import ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--max-artists", type=int, default=100_000)
ap.add_argument("--max-hop", type=int, default=6)
args = ap.parse_args()
deezer.MIN_INTERVAL = 0.14  # ~7 req/s, leaving headroom under Deezer's 10/s for interactive use

REL, ALB = deezer.CACHE / "related", deezer.CACHE / "artist_albums"


def fetch(aid: int):
    """(related artists, albums) for one artist; reads the earlier JSON cache when present."""
    f = REL / f"{aid}.json"
    if f.exists():
        rel = json.loads(f.read_text())
    else:
        rel = [{"id": a["id"], "name": a["name"], "fans": a.get("nb_fan", 0)}
               for a in deezer._get(f"/artist/{aid}/related", limit=25).get("data", [])]
    f = ALB / f"{aid}.json"
    if f.exists():
        alb = json.loads(f.read_text())
    else:
        alb = [{"id": a["id"], "title": a["title"], "fans": a.get("fans", 0), "date": a.get("release_date", ""),
                "type": a.get("record_type", ""), "genre_id": a.get("genre_id", -1)}
               for a in deezer._get(f"/artist/{aid}/albums", limit=100).get("data", [])]
    return aid, rel, alb


con = connect()
seeds = pd.read_csv(ROOT / "data" / "processed" / "rated_deezer.csv").dropna(subset=["dz_album"])
for aid, name in zip(seeds.dz_artist_id.astype(int), seeds.dz_artist):
    con.execute("INSERT INTO artists(dz_artist,name,hop,links) VALUES(?,?,0,0) ON CONFLICT(dz_artist) DO UPDATE SET hop=0", (aid, name))
con.commit()

t0, n0 = time.time(), con.execute("SELECT count(*) FROM artists WHERE done=1").fetchone()[0]
with ThreadPoolExecutor(8) as ex:
    while True:
        done = con.execute("SELECT count(*) FROM artists WHERE done=1").fetchone()[0]
        if done >= args.max_artists:
            break
        batch = con.execute(
            "SELECT dz_artist, hop FROM artists WHERE done=0 AND hop<=? ORDER BY hop, links DESC LIMIT 400", (args.max_hop,)
        ).fetchall()
        if not batch:
            break
        hops = dict(batch)
        for aid, rel, alb in ex.map(fetch, list(hops)):
            for r in rel:
                con.execute(
                    "INSERT INTO artists(dz_artist,name,fans,hop,links) VALUES(?,?,?,?,1) "
                    "ON CONFLICT(dz_artist) DO UPDATE SET links=links+1, fans=max(fans, excluded.fans)",
                    (r["id"], r["name"], r.get("fans") or 0, hops[aid] + 1),
                )
            con.executemany(
                "INSERT OR IGNORE INTO albums(dz_album,dz_artist,title,date,type,fans,genre_id) VALUES(?,?,?,?,?,?,?)",
                [(a["id"], aid, a["title"], a["date"], a["type"], a["fans"] or 0, a["genre_id"]) for a in alb],
            )
            con.execute("UPDATE artists SET done=1 WHERE dz_artist=?", (aid,))
        con.commit()
        na, nb = con.execute("SELECT count(*) FROM artists").fetchone()[0], con.execute("SELECT count(*) FROM albums").fetchone()[0]
        rate = (done + len(batch) - n0) / (time.time() - t0)
        print(f"crawled {done + len(batch)} artists (hop {batch[-1][1]}), {na} known, {nb} albums, {rate:.1f} artists/s", flush=True)
print("done")
