"""Import a Spotify listening-history export into a listener's feedback log.

Works with the "extended streaming history" export (Streaming_History_Audio_*.json), which
names the album of every play. Request it at spotify.com/account/privacy; it takes a few days.

Usage: python scripts/import_spotify.py path/to/export_folder [--user default]

Listening is turned into one implicit score per album: how much of the listener's total
listening that album received, as a percentile among everything they played more than
briefly, mapped to 5.5-9.5. Plays under 30 seconds count as skips and pull an album down.
Implicit scores carry half the weight of an explicit rating and never override one.
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from musicrec import feedback
from musicrec.load import ROOT
from musicrec.match import Index

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--user", default="default")
ap.add_argument("--min-minutes", type=float, default=8, help="ignore albums with less total listening than this")
args = ap.parse_args()

files = sorted(Path(args.folder).rglob("Streaming_History_Audio_*.json")) or sorted(Path(args.folder).rglob("endsong_*.json"))
if not files:
    raise SystemExit("No Streaming_History_Audio_*.json found. The basic export (StreamingHistory_music_*.json) has no "
                     "album names; request the extended streaming history instead.")
plays = pd.concat([pd.DataFrame(json.loads(f.read_text())) for f in files], ignore_index=True)
plays = plays.rename(columns={"master_metadata_album_artist_name": "artist", "master_metadata_album_album_name": "album",
                              "master_metadata_track_name": "track"}).dropna(subset=["artist", "album"])
plays["skip"] = plays["ms_played"] < 30_000

g = plays.groupby(["artist", "album"]).agg(minutes=("ms_played", lambda s: s.sum() / 60000), plays=("skip", "size"),
                                           skip_rate=("skip", "mean"), last=("ts", "max")).reset_index()
g = g[g.minutes >= args.min_minutes]
pct = g.minutes.rank(pct=True)
g["score"] = (5.5 + 4.0 * pct - 2.0 * (g.skip_rate - g.skip_rate.median()).clip(lower=0)).clip(1, 10).round(2)

A = pd.read_parquet(ROOT / "data/external/aoty/albums.parquet")
ix = Index(A.artist, A.title, A.item)
g["item"] = [ix.find(a, t) for a, t in zip(g.artist, g.album)]
m = g.dropna(subset=["item"]).astype({"item": int}).sort_values("minutes", ascending=False).drop_duplicates("item")

keep = [e for e in feedback.read(args.user) if e.source != "spotify"]
new = [feedback.Event(item=f"aoty:{r.item}", signal="implicit", value=float(r.score), source="spotify",
                      ts=pd.Timestamp(r.last).timestamp()) for r in m.itertuples()]
with feedback.path(args.user).open("w") as f:
    for e in keep + new:
        f.write(json.dumps(asdict(e)) + "\n")
print(f"{len(plays):,} plays, {len(g):,} albums with {args.min_minutes:g}+ minutes, "
      f"{len(new):,} matched to the catalogue and imported for user '{args.user}'")
print(m.head(10)[["artist", "album", "minutes", "plays", "skip_rate", "score"]].round(2).to_string(index=False))
