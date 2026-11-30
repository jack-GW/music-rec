"""Import a RateYourMusic export into a listener's feedback log.

Usage: python scripts/import_rym.py [--user default] [--export path/to/export.csv]
Ratings are matched to the album catalogue by artist and title. Safe to rerun: earlier
RYM events for the user are replaced, everything else in the log is kept.
"""
import argparse
import json
from dataclasses import asdict

import pandas as pd

from musicrec import feedback
from musicrec.load import ROOT, latest_export, load_ratings
from musicrec.match import Index

ap = argparse.ArgumentParser()
ap.add_argument("--user", default="default")
ap.add_argument("--export", default="")
args = ap.parse_args()

r = load_ratings(args.export or latest_export())
A = pd.read_parquet(ROOT / "data/external/aoty/albums.parquet")
ix = Index(A.artist, A.title, A.item)
r["item"] = [ix.find(a, t, alt) for a, t, alt in zip(r.artist_latin, r.title, r.artist)]
m = r.dropna(subset=["item"]).astype({"item": int})

keep = [e for e in feedback.read(args.user) if e.source != "rym"]
new = [feedback.Event(item=f"aoty:{i}", signal="rating", value=float(v), source="rym", ts=1.0)
       for i, v in m.groupby("item").rating.mean().items()]
with feedback.path(args.user).open("w") as f:
    for e in keep + new:
        f.write(json.dumps(asdict(e)) + "\n")
print(f"{len(r)} ratings in export, {len(new)} matched to the catalogue and imported for user '{args.user}'")
