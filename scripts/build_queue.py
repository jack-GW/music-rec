"""Turn scored catalogue albums into playable song picks and add them to The Crate's queue.

Score = collaborative model, blended with the optional Claude re-rank where one exists.
Each album becomes one song: the re-ranker's pick when it named one, else the album's most played track.
Usage: python scripts/build_queue.py [--n 400]
"""
import argparse
import glob
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from musicrec.deezer import album_tracks, match_album, match_track, norm
from musicrec.load import ROOT, load_ratings
from musicrec.match import Index, base_key

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=400)
args = ap.parse_args()

A = pd.read_parquet(ROOT / "data/external/aoty/albums.parquet")
S = pd.read_parquet(ROOT / "data/processed/aoty_cf_scores.parquet")
A = A.merge(S, on="item")
files = sorted(glob.glob(str(ROOT / "data/cache/rerank2/pred*.csv")))
if files:
    A = A.merge(pd.concat([pd.read_csv(f) for f in files]).rename(columns={"pred": "claude"}), on="item", how="left")
else:
    A = A.assign(claude=np.nan, best_song=np.nan, reason=np.nan)
# blend weights fitted on held-out ratings (see README): 0.71 * claude + 0.40 * cf - 0.80
A["score"] = np.where(A.claude.notna(), 0.71 * A.claude + 0.40 * A.cf - 0.80, A.cf - 0.6)
r = load_ratings()
rated_artists = {norm(a) for a in r.artist_latin} | {norm(a) for a in r.artist}
# an alternate edition, remix or re-recording of something already rated is not a discovery
rated_base = {base_key(a, t) for a, t in zip(r.artist_latin, r.title)} | {base_key(a, t) for a, t in zip(r.artist, r.title)}
A["rated"] |= [base_key(a, t) in rated_base for a, t in zip(A.artist, A.title)]
A["rated"] |= A.reason.astype(str).str.contains(r"already rated|you already|same album|same record|re-recording|pairs .* with", case=False, regex=True)
top = A[(~A.rated) & (A.n >= 8)].sort_values("score", ascending=False).head(args.n)


CACHE = ROOT / "data/cache/queue_resolve.json"
cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}


def resolve(x) -> dict:
    out = {"artist": x.artist, "album": x.title, "year": x.year, "kind": "album", "pred": round(float(x.score), 1),
           "source": "catalogue", "new_artist": norm(x.artist) not in rated_artists, "found": "no",
           "item": int(x["item"]), "claude": x.claude}
    hit = cache.get(str(int(x["item"])))
    if hit:
        return {**out, **hit, "reason": hit.get("reason") or out.get("reason")}
    out.update(_resolve(x))
    cache[str(int(x["item"]))] = {k: out[k] for k in ("song", "dz_track", "dz_album", "cover", "link", "found", "reason") if k in out}
    return out


def _resolve(x) -> dict:
    out = {"found": "no"}
    reason = x.reason if isinstance(x.reason, str) and x.reason else f"Rated {x['mean'] / 10:.1f}/10 by {int(x.n)} listeners whose taste overlaps yours"
    out["reason"] = reason
    song = x.best_song if isinstance(x.best_song, str) and x.best_song else None
    if song:
        t = match_track(x.artist, song)
        if t:
            out.update(song=t["dz_title"], dz_track=t["track_ids"][0], dz_album=t["dz_album"], cover=t["cover"], link=t["link"], found="song")
            return out
    a = match_album(x.artist, x.title)
    if a:
        tr = [t for t in album_tracks(a["dz_album"]) if t["preview"]]
        if tr:
            best = max(tr, key=lambda t: (fuzz.ratio(norm(t["title"]), norm(song)) if song else 0, t["rank"]))
            out.update(song=best["title"], dz_track=best["dz_track"], dz_album=a["dz_album"], cover=a["cover"],
                       link=f"https://www.deezer.com/track/{best['dz_track']}", found="album")
    return out


with ThreadPoolExecutor(6) as ex:
    new = pd.DataFrame(list(ex.map(resolve, [x for _, x in top.iterrows()])))
CACHE.write_text(json.dumps(cache))
print(new.found.value_counts().to_dict())

q = ROOT / "data/processed/recs_resolved.csv"
old = pd.read_csv(q) if q.exists() else pd.DataFrame()
old = old[old.get("source", "") != "catalogue"] if len(old) else old
have = {(norm(str(a)), norm(str(b))) for a, b in zip(old.get("artist", []), old.get("album", []))}
new = new[[(norm(a), norm(b)) not in have for a, b in zip(new.artist, new.album)]]
out = pd.concat([old, new], ignore_index=True).sort_values("pred", ascending=False)
# link hand-picked rows to catalogue items too, so the taste model can rescore them
ix = Index(A.artist, A.title, A["item"])
if "item" not in out:
    out["item"] = np.nan
miss = out["item"].isna()
out.loc[miss, "item"] = [ix.find(str(a), str(b)) for a, b in zip(out.artist[miss], out.album[miss])]
if "claude" not in out:
    out["claude"] = np.nan
gen = out.claude.isna() & (out.source != "catalogue")
out.loc[gen, "claude"] = out.pred[gen] - 0.9  # picks made in "recommend" mode run about 0.9 hotter than scored ones
out.to_csv(q, index=False)
out.dropna(subset=["dz_track", "item"])[["dz_track", "item"]].astype(int).to_csv(ROOT / "data/processed/track_items.csv", index=False)
print(f"{out['item'].notna().sum()} of {len(out)} picks linked to the album catalogue")
print(f"queue: {len(out)} picks ({(out.found != 'no').sum()} playable), {len(new)} new from the catalogue")
