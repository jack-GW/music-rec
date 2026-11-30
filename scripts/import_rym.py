"""Import a RateYourMusic export into a listener's feedback log.

Usage: python scripts/import_rym.py [--user default] [--export path/to/export.csv]
Every rating is logged under its RYM id and linked to the same release in each item space
(the album catalogue, and the listening-behaviour space of albums and songs). Safe to rerun:
earlier RYM events for the user are replaced, everything else in the log is kept.
"""
import argparse
import json
from dataclasses import asdict

import pandas as pd

from musicrec import feedback, listen
from musicrec.load import ROOT, latest_export, load_ratings
from musicrec.match import Index
from musicrec.recommender import write_links

ap = argparse.ArgumentParser()
ap.add_argument("--user", default="default")
ap.add_argument("--export", default="")
args = ap.parse_args()

r = load_ratings(args.export or latest_export())
A = pd.read_parquet(ROOT / "data/external/aoty/albums.parquet")
ix = Index(A.artist, A.title, A.item)
r["aoty"] = [ix.find(a, t, alt) for a, t, alt in zip(r.artist_latin, r.title, r.artist)]
# 64-bit keys must stay Python ints: a float column would silently round them
lb_album, lb_track = [None] * len(r), [None] * len(r)
if listen.available():
    sp = listen.Space()
    lb_album = [sp.find_album(a, t, alt) for a, t, alt in zip(r.artist_latin, r.title, r.artist)]
    # a release that is not an album in the listening data is usually a single: look for it as a song
    lb_track = [None if al is not None else sp.find_track(a, t, alt) for a, t, alt, al in zip(r.artist_latin, r.title, r.artist, lb_album)]

num = lambda v: None if v is None or v != v else int(v)
write_links([{"key": f"rym:{x.rym_id}", "aoty": num(x.aoty), "lb_album": num(al), "lb_track": num(tr)}
             for x, al, tr in zip(r.itertuples(), lb_album, lb_track)])
keep = [e for e in feedback.read(args.user) if e.source != "rym"]
new = [feedback.Event(item=f"rym:{x.rym_id}", signal="rating", value=float(x.rating), source="rym", ts=1.0) for x in r.itertuples()]
with feedback.path(args.user).open("w") as f:
    for e in keep + new:
        f.write(json.dumps(asdict(e)) + "\n")
print(f"{len(r)} ratings imported for '{args.user}': {r.aoty.notna().sum()} found in the album catalogue, "
      f"{sum(v is not None for v in lb_album)} as albums and {sum(v is not None for v in lb_track)} as songs in the listening space")
