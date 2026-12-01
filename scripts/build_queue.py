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
from musicrec.catalog import cover
from musicrec import listen
from musicrec.app import TAIL
from musicrec.recommender import EXTRA_ITEMS, Recommender, shrink, write_links

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=400)
ap.add_argument("--user", default="default")
ap.add_argument("--fresh", type=int, default=150, help="how many recent never-rated releases to add")
ap.add_argument("--fresh-since", type=int, default=2024)
ap.add_argument("--songs", type=int, default=600, help="how many songs to take straight from the listening-behaviour space")
ap.add_argument("--min-ratings", type=int, default=8, help="skip albums with fewer community ratings than this")
args = ap.parse_args()

A = pd.read_parquet(ROOT / "data/external/aoty/albums.parquet")
rec = Recommender(args.user)
# the listener's taste model over every album in the catalogue, trusted less where few people have rated the album
A["cf"] = shrink(rec.predict()[: len(A)], A.n, rec.b)
A["rated"] = A["item"].isin(rec.rated)
files = sorted(glob.glob(str(ROOT / "data/cache/rerank2/pred*.csv")))
if files:
    A = A.merge(pd.concat([pd.read_csv(f) for f in files]).rename(columns={"pred": "claude"}), on="item", how="left")
else:
    A = A.assign(claude=np.nan, best_song=np.nan, reason=np.nan)
# same blend the app uses: the taste model, plus the optional knowledge re-rank where one exists.
# Albums without a re-rank are shaded down slightly: the model alone is a little over-confident on them.
A["score"] = np.where(A.claude.notna(), 0.6 * A.claude + 0.4 * A.cf, A.cf)
known = A[A.rated]
rated_artists = {norm(a) for a in known.artist}
# an alternate edition, remix or re-recording of something already rated is not a discovery
rated_base = {base_key(a, t) for a, t in zip(known.artist, known.title)}
try:  # ratings that could not be matched to the catalogue still count as heard
    r = load_ratings()
    rated_artists |= {norm(a) for a in r.artist_latin} | {norm(a) for a in r.artist}
    rated_base |= {base_key(a, t) for a, t in zip(r.artist_latin, r.title)} | {base_key(a, t) for a, t in zip(r.artist, r.title)}
except FileNotFoundError:
    pass
A["rated"] |= [base_key(a, t) in rated_base for a, t in zip(A.artist, A.title)]
A["rated"] |= A.reason.astype(str).str.contains(r"already rated|you already|same album|same record|re-recording|pairs .* with", case=False, regex=True)
top = A[(~A.rated) & (A.n >= args.min_ratings)].sort_values("score", ascending=False).head(args.n)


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

# ---- recent releases the rating data has never seen, placed by the text tower alone
if EXTRA_ITEMS.exists() and args.fresh:
    X = pd.read_parquet(EXTRA_ITEMS)
    # With no ratings to lean on, trust the text tower more for albums that at least have an audience,
    # and only consider artists within two hops of the listener's own in the related-artist graph.
    trust = 0.45 + 0.35 * np.minimum(1.0, np.log10(X.fans.fillna(0) + 1) / 3.5)
    X["cf"] = rec.b + (rec.predict()[rec.n_core:] - rec.b) * trust
    if "hop" in X:
        X = X[X.hop <= 2]
    X = X[X.fans.fillna(0) >= 30]
    t = ROOT / "data/processed/teacher_labels.csv"
    X["claude"] = X.dz_album.map(pd.read_csv(t).set_index("dz_album").pred) if t.exists() else np.nan
    X["score"] = np.where(X.claude.notna(), 0.6 * X.claude + 0.4 * X.cf, X.cf)
    # a "new release" should be new music: drop reissues, anthologies, soundtracks and multi-title bundles
    side = X.title.str.contains(
        r"\b(live|director'?s cut|archives?|best (of|collection)|collection|anthology|masters|singles|deluxe|remix(es)?|remaster(ed)?|"
        r"soundtrack|bande originale|banda sonora|original (motion picture|series|game|score)|ost|demos?|sessions?|anniversary|edition|"
        r"(19|20)\d\d\s*[-–]\s*((19|20)\d\d|\d\d))\b| / ", case=False, regex=True)
    X = X[(X.year >= args.fresh_since) & (X.year <= pd.Timestamp.now().year) & ~side & ~X["item"].isin(rec.rated)
          & [base_key(a, b) not in rated_base for a, b in zip(X.artist, X.title)]]

    def resolve_fresh(x) -> dict:
        out = {"artist": x.artist, "album": x.title, "year": x.year, "kind": x.kind, "pred": round(float(x.score), 1), "source": "fresh",
               "new_artist": norm(x.artist) not in rated_artists, "found": "no", "item": int(x["item"]), "claude": x.claude,
               "reason": "Too new for anyone's ratings to be in the training data; placed from what the model knows of the artist"}
        tr = [t for t in album_tracks(int(x.dz_album)) if t["preview"]]
        if tr:
            best = max(tr, key=lambda t: t["rank"])
            out.update(song=best["title"], dz_track=best["dz_track"], dz_album=int(x.dz_album), cover=cover(int(x.dz_album)),
                       link=f"https://www.deezer.com/track/{best['dz_track']}", found="album")
        return out

    with ThreadPoolExecutor(6) as ex:
        fresh = pd.DataFrame(list(ex.map(resolve_fresh, [x for _, x in X.sort_values("score", ascending=False).head(args.fresh).iterrows()])))
    new = pd.concat([new, fresh], ignore_index=True)
    print(f"fresh releases: {(fresh.found != 'no').sum()} playable of {len(fresh)}")

# ---- songs straight from the listening-behaviour space: every track there has its own score
sp = lm = fused = None
if listen.available() and args.songs:
    lm = listen.ListenModel(args.user)
    sp = lm.space
    nu = np.asarray(sp.n_users)
    s_all = shrink(lm.predict()[sp.n_albums:], nu[sp.n_albums:], lm.b, k=sp.shrink_k)  # every track in the space
    fused = listen.in_ratings_space(rec, sp)  # and the ratings model's view of each, where its tower has placed them
    if fused is not None:
        s_all = (1 - TAIL) * s_all + TAIL * shrink(fused[sp.n_albums:], nu[sp.n_albums:], rec.b, k=sp.shrink_k)
    s_all[nu[sp.n_albums:] < sp.min_users] = -np.inf
    s_all[[r - sp.n_albums for r in lm.rated if r >= sp.n_albums]] = -np.inf
    top = sp.n_albums + np.argsort(-s_all)[: args.songs * 10]
    T = sp.names(top).assign(score=s_all[top - sp.n_albums]).dropna(subset=["artist_name"])
    T = T[[base_key(a, t) not in rated_base for a, t in zip(T.artist_name, T.title)]]
    T = T[T.groupby(T.artist_name.map(norm)).cumcount() < 2].head(args.songs)  # at most two songs per artist
    favs = lm.nearest_favourites(T.row.to_numpy())
    fn = sp.names(sorted({f for fv in favs for f in fv}))
    fav_name = {int(r): f"{a} – {t}" for r, a, t in zip(fn.row, fn.artist_name, fn.title) if isinstance(a, str)}

    def resolve_song(arg) -> dict:
        x, fav = arg
        near = " and ".join(fav_name[f] for f in fav if f in fav_name)
        out = {"artist": x.artist_name, "song": x.title, "album": "", "year": np.nan, "kind": "song", "pred": round(float(x.score), 1),
               "source": "listen", "new_artist": norm(x.artist_name) not in rated_artists, "found": "no", "claude": np.nan,
               "lb_track": str(listen.lb_key(x.artist_name, x.title)), "reason": f"Played by the listeners who play {near}" if near else ""}
        hit = song_cache.get(out["lb_track"])
        if hit is None:
            t = match_track(x.artist_name, x.title)
            hit = {"found": "no"} if not t else {"dz_track": t["track_ids"][0], "dz_album": t["dz_album"], "cover": t["cover"], "link": t["link"],
                                                    "album": t.get("dz_album_title", ""), "song": t["dz_title"], "found": "song"}
            song_cache[out["lb_track"]] = hit
        return {**out, **hit}

    SONGS = ROOT / "data/cache/queue_songs.json"
    song_cache = json.loads(SONGS.read_text()) if SONGS.exists() else {}
    with ThreadPoolExecutor(6) as ex:
        songs = pd.DataFrame(list(ex.map(resolve_song, zip([x for _, x in T.iterrows()], favs))))
    SONGS.write_text(json.dumps(song_cache))
    songs = songs[[base_key(a, b) not in rated_base for a, b in zip(songs.artist, songs.album.fillna(""))]]  # song from an album already rated
    new = pd.concat([new, songs], ignore_index=True)
    print(f"songs from the listening space: {(songs.found != 'no').sum()} playable of {len(songs)}")

# ---- which song from a recommended album? The one the listening model scores highest for this listener,
# when it knows the album's tracks; the most-played track otherwise.
TR = ROOT / "data/processed/album_tracks.parquet"
if lm is not None and TR.exists():
    at = pd.read_parquet(TR)
    known = new.dropna(subset=["dz_album"])
    artist_of = {int(a): str(n) for a, n in zip(known.dz_album, known.artist)}
    at = at[at.dz_album.isin(artist_of) & (at.duration >= 100)]  # not an intro or a skit
    at["key"] = [sp.find_track(artist_of[int(a)], t) for a, t in zip(at.dz_album, at.title)]
    at = at[at.key.notna()].copy()
    at["row"] = [sp.track_row(int(k)) for k in at.key]
    rows = at.row.to_numpy(dtype=np.int64)
    at["score"] = shrink(lm.predict(rows), np.asarray(sp.n_users)[rows], lm.b, k=sp.shrink_k)
    if fused is not None:
        at["score"] = (1 - TAIL) * at.score + TAIL * shrink(fused[rows], np.asarray(sp.n_users)[rows], rec.b, k=sp.shrink_k)
    best = at.sort_values("score", ascending=False).drop_duplicates("dz_album").set_index("dz_album")
    pick = new.source.isin(["catalogue", "fresh"]) & new.dz_album.isin(best.index) & (new.found != "no")
    b = best.loc[new.dz_album[pick]]
    changed = int((b.dz_track.to_numpy() != new.dz_track[pick].to_numpy()).sum())
    new.loc[pick, "song"] = b.title.to_numpy()
    new.loc[pick, "dz_track"] = b.dz_track.to_numpy()
    new.loc[pick, "link"] = ["https://www.deezer.com/track/%d" % t for t in b.dz_track]
    new.loc[pick, "lb_track"] = [str(int(k)) for k in b.key]
    print(f"song chosen by the listening model for {int(pick.sum())} albums ({changed} differ from the most-played track)")

q = ROOT / "data/processed/recs_resolved.csv"
old = pd.read_csv(q, dtype={"lb_track": str, "lb_album": str}) if q.exists() else pd.DataFrame()
old = old[~old.get("source", pd.Series(dtype=str)).isin(["catalogue", "fresh", "listen"])] if len(old) else old
have = {(norm(str(a)), norm(str(b))) for a, b in zip(old.get("artist", []), old.get("album", []))}
new = new[[(norm(a), norm(str(b))) not in have or src == "listen" for a, b, src in zip(new.artist, new.album, new.source)]]
out = pd.concat([old, new], ignore_index=True).sort_values("pred", ascending=False)
# link hand-picked rows to catalogue items too, so the taste model can rescore them
ix = Index(A.artist, A.title, A["item"])
if "item" not in out:
    out["item"] = np.nan
miss = out["item"].isna()
out.loc[miss, "item"] = [ix.find(str(a), str(b)) for a, b in zip(out.artist[miss], out.album[miss])]
if "claude" not in out:
    out["claude"] = np.nan
gen = out.claude.isna() & out.source.isin(["songs", "deepcuts", "gaps"])
out.loc[gen, "claude"] = out.pred[gen] - 0.9  # picks made in "recommend" mode run about 0.9 hotter than scored ones
for c in ("lb_track", "lb_album"):
    if c not in out:
        out[c] = None
    out[c] = out[c].astype(object).where(out[c].notna(), None)
if sp is not None:  # so that a verdict on any pick, from any lane, also teaches the song-level model
    todo = out.lb_track.isna() & out.song.notna()
    out.loc[todo, "lb_track"] = [(lambda k: None if k is None else str(k))(sp.find_track(str(a), str(t))) for a, t in zip(out.artist[todo], out.song[todo])]
    todo = out.lb_album.isna() & out.album.notna() & (out.album.astype(str) != "")
    out.loc[todo, "lb_album"] = [(lambda k: None if k is None else str(k))(sp.find_album(str(a), str(t))) for a, t in zip(out.artist[todo], out.album[todo])]
out.to_csv(q, index=False)
num = lambda v: None if v is None or v != v or v == "" else int(float(v)) if isinstance(v, float) else int(v)
write_links([{"key": f"track:{int(x.dz_track)}", "aoty": num(x["item"]), "lb_album": num(x.lb_album), "lb_track": num(x.lb_track)}
             for _, x in out.dropna(subset=["dz_track"]).iterrows()])
out.dropna(subset=["dz_track", "item"])[["dz_track", "item"]].astype(int).to_csv(ROOT / "data/processed/track_items.csv", index=False)
print(f"{out['item'].notna().sum()} of {len(out)} picks linked to the album catalogue")
print(f"queue: {len(out)} picks ({(out.found != 'no').sum()} playable), {len(new)} new from the catalogue")
