"""Build a candidate album pool by walking Deezer's related-artist graph out from the rated artists.

Usage: python scripts/build_candidates.py [--hop2 1500] [--per-artist 4]
Writes data/processed/candidates.csv. All API responses are cached, so reruns are cheap.
"""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from musicrec.deezer import CACHE, _get, norm
from musicrec.load import ROOT, load_ratings

ap = argparse.ArgumentParser()
ap.add_argument("--hop2", type=int, default=1500, help="how many second-hop artists to keep (by in-degree)")
ap.add_argument("--per-artist", type=int, default=4)
args = ap.parse_args()


def cached(kind: str, key: int, fn):
    d = CACHE / kind
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{key}.json"
    if f.exists():
        return json.loads(f.read_text())
    v = fn()
    f.write_text(json.dumps(v))
    return v


def related(aid: int) -> list[dict]:
    return cached("related", aid, lambda: [
        {"id": a["id"], "name": a["name"], "fans": a.get("nb_fan", 0)}
        for a in _get(f"/artist/{aid}/related", limit=25).get("data", [])
    ])


def albums(aid: int) -> list[dict]:
    return cached("artist_albums", aid, lambda: [
        {"id": a["id"], "title": a["title"], "fans": a.get("fans", 0), "date": a.get("release_date", ""),
         "type": a.get("record_type", ""), "genre_id": a.get("genre_id", -1)}
        for a in _get(f"/artist/{aid}/albums", limit=100).get("data", [])
    ])


rated = pd.read_csv(ROOT / "data" / "processed" / "rated_deezer.csv").dropna(subset=["dz_album"])
seeds = Counter(rated["dz_artist_id"].astype(int))
names: dict[int, str] = dict(zip(rated["dz_artist_id"].astype(int), rated["dz_artist"]))

def warm(fn, ids):
    """Fill the on-disk cache in parallel; the loops below then read from cache."""
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(fn, ids))


warm(related, list(seeds))
hop1: Counter = Counter()
for n, a in enumerate(seeds):
    for r in related(a):
        hop1[r["id"]] += 1
        names[r["id"]] = r["name"]
    if n % 100 == 0:
        print("hop1", n, len(seeds), flush=True)
hop1_only = [a for a in hop1 if a not in seeds]

warm(related, hop1_only)
hop2: Counter = Counter()
for n, a in enumerate(hop1_only):
    for r in related(a):
        if r["id"] not in seeds and r["id"] not in hop1:
            hop2[r["id"]] += 1
            names[r["id"]] = r["name"]
    if n % 300 == 0:
        print("hop2", n, len(hop1_only), flush=True)
hop2_keep = [a for a, _ in hop2.most_common(args.hop2)]
print(f"artists: {len(seeds)} seed, {len(hop1_only)} hop1, {len(hop2)} hop2 (keeping {len(hop2_keep)})")

r = load_ratings()
rated_keys = {(norm(a), norm(t)) for a, t in zip(r.artist_latin, r.title)} | {(norm(a), norm(t)) for a, t in zip(r.artist, r.title)}
rated_dz = set(rated["dz_album"].astype(int))

rows = []
warm(albums, list(seeds) + hop1_only + hop2_keep)
pool = [(a, 0) for a in seeds] + [(a, 1) for a in hop1_only] + [(a, 2) for a in hop2_keep]
for n, (aid, hop) in enumerate(pool):
    seen_titles = set()
    cands = sorted((x for x in albums(aid) if x["type"] in ("album", "ep")), key=lambda x: -x["fans"])
    kept = 0
    for x in cands:
        key = norm(x["title"])
        if key in seen_titles or x["id"] in rated_dz or (norm(names.get(aid, "")), key) in rated_keys:
            continue
        seen_titles.add(key)
        rows.append({"dz_album": x["id"], "title": x["title"], "artist": names.get(aid, ""), "dz_artist_id": aid,
                     "date": x["date"], "type": x["type"], "fans": x["fans"], "genre_id": x["genre_id"], "hop": hop,
                     "links": {0: seeds, 1: hop1, 2: hop2}[hop][aid]})
        kept += 1
        if kept >= args.per_artist:
            break
    if n % 300 == 0:
        print("albums", n, len(pool), flush=True)

df = pd.DataFrame(rows).drop_duplicates("dz_album")
out = ROOT / "data" / "processed" / "candidates.csv"
df.to_csv(out, index=False)
print(len(df), "candidate albums ->", out)
print(df.groupby("hop").size().to_string())
