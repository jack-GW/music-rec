"""Match every rated release to Deezer and download previews.

Usage: python scripts/match_rated.py [--k 5]
Writes data/processed/rated_deezer.csv (rym_id -> deezer album + track ids).
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from musicrec.deezer import fetch_album_previews, match_album, match_track
from musicrec.load import ROOT, load_ratings

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=5)
args = ap.parse_args()

out = ROOT / "data" / "processed" / "rated_deezer.csv"
out.parent.mkdir(parents=True, exist_ok=True)
done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["rym_id"])
seen = set(done["rym_id"])

rows = done.to_dict("records")
r = load_ratings()
todo = [x for x in r.itertuples() if x.rym_id not in seen]


def work(x):
    m = match_album(x.artist_latin, x.title, x.artist) or {}
    tracks = fetch_album_previews(m["dz_album"], args.k) if m else []
    if not tracks:  # singles are often only findable as tracks
        t = match_track(x.artist_latin, x.title, x.artist)
        if t:
            tracks, m = t.pop("track_ids"), t
    return {"rym_id": x.rym_id, **m, "track_ids": json.dumps(tracks)}


with ThreadPoolExecutor(8) as ex:
    for i, row in enumerate(ex.map(work, todo)):
        rows.append(row)
        if i % 50 == 0:
            pd.DataFrame(rows).to_csv(out, index=False)
            print(i, len(todo), row.get("dz_artist"), "-", row.get("dz_title"), flush=True)

df = pd.DataFrame(rows)
df.to_csv(out, index=False)
hit = df["dz_album"].notna()
print(f"matched {hit.sum()}/{len(df)}; with audio {(df.track_ids != '[]').sum()}")
