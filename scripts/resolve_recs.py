"""Check generated recommendations against Deezer: confirm they exist, attach ids, cover art and a preview.

Usage: python scripts/resolve_recs.py
Reads data/cache/llm_recs/gen_*.csv, writes data/processed/recs_resolved.csv (one row per song).
"""
import glob
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from rapidfuzz import fuzz

from musicrec.deezer import album_tracks, match_album, match_track, norm
from musicrec.load import ROOT, load_ratings

r = load_ratings()
rated = {(norm(a), norm(t)) for a, t in zip(r.artist_latin, r.title)} | {(norm(a), norm(t)) for a, t in zip(r.artist, r.title)}
rated_artists = {norm(a) for a in r.artist_latin} | {norm(a) for a in r.artist}

rows = []
for f in sorted(glob.glob(str(ROOT / "data/cache/llm_recs/gen_*.csv"))):
    d = pd.read_csv(f).assign(source=f.split("gen_")[-1][:-4])
    if "song" not in d:
        d = d.rename(columns={"title": "album", "best_song": "song"})
    rows.append(d)
recs = pd.concat(rows, ignore_index=True)
recs = recs[[(norm(a), norm(t)) not in rated for a, t in zip(recs.artist, recs.album)]]
recs = recs[[(norm(a), norm(t)) not in rated for a, t in zip(recs.artist, recs.song)]]


def resolve(x) -> dict:
    out = x._asdict()
    out["new_artist"] = norm(x.artist) not in rated_artists
    t = match_track(x.artist, str(x.song))
    if t:
        out.update(dz_track=t["track_ids"][0], dz_album=t["dz_album"], cover=t["cover"], link=t["link"], found="song")
        return out
    a = match_album(x.artist, str(x.album))
    if a:  # album exists but the named song was not found: fall back to its closest-titled or first track
        tr = album_tracks(a["dz_album"])
        tr = sorted(tr, key=lambda t: -fuzz.ratio(norm(t["title"]), norm(str(x.song))))
        if tr:
            out.update(dz_track=tr[0]["dz_track"], dz_album=a["dz_album"], cover=a["cover"],
                       link=f"https://www.deezer.com/track/{tr[0]['dz_track']}", found="album")
            return out
    out["found"] = "no"
    return out


with ThreadPoolExecutor(6) as ex:
    res = pd.DataFrame(list(ex.map(resolve, recs.itertuples(index=False))))
# several generators naming the same song independently is itself evidence: keep the count
g = res.groupby(["artist", "song"])
res = res.assign(n_sources=g["pred"].transform("size"), pred=g["pred"].transform("mean"))
res = res.sort_values(["n_sources", "pred"], ascending=False).drop_duplicates(["artist", "song"])
res.to_csv(ROOT / "data/processed/recs_resolved.csv", index=False)
print(res.found.value_counts().to_dict(), "| new artists:", int(res.new_artist.sum()), "of", len(res))
