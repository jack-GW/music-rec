"""Local web app: audition recommended songs and give feedback.

Run:  python -m musicrec.app            (then open http://localhost:8096)
Every thumb or rating is appended to the listener's feedback log, which the
taste models train on.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel

from . import feedback, listen, recommender
from .catalog import cover
from .deezer import album_tracks, norm
from .load import ROOT
from .match import strip_edition

USER = os.environ.get("MUSICREC_USER", "default")
QUEUE = ROOT / "data" / "processed" / "recs_resolved.csv"
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="music-rec")
_preview: dict[int, tuple[float, str]] = {}


def _clean(v):
    return None if isinstance(v, float) and math.isnan(v) else v


_rec = None


def rec():
    """The listener's taste model, loaded once; None until a trained model exists."""
    global _rec
    if _rec is None and recommender.available():
        _rec = recommender.Recommender(USER)
    return _rec


BLEND = (0.75, 0.25)  # album space vs listening space, where a pick is known to both
_lrec = None


def lrec():
    """The listener's taste model in the listening-behaviour space (songs and albums), if that model exists."""
    global _lrec
    if _lrec is None and listen.available():
        _lrec = listen.ListenModel(USER)
    return _lrec


_pop = None


def popularity() -> dict:
    """catalogue item -> log10 of how many community ratings it has (how 'obvious' a pick is)."""
    global _pop
    if _pop is None:
        f = ROOT / "data" / "external" / "aoty" / "albums.parquet"
        a = pd.read_parquet(f, columns=["item", "n"]) if f.exists() else pd.DataFrame({"item": [], "n": []})
        _pop = dict(zip(a["item"], np.log10(a["n"].clip(lower=1))))
    return _pop


_names = None


def item_names() -> dict:
    """catalogue item -> 'Artist – Title', for explanations."""
    global _names
    if _names is None:
        _names = {}
        f = ROOT / "data" / "external" / "aoty" / "albums.parquet"
        if f.exists():
            a = pd.read_parquet(f, columns=["item", "artist", "title"])
            _names = dict(zip(a["item"], a["artist"] + " – " + a["title"]))
    return _names


def queue() -> list[dict]:
    if not QUEUE.exists():
        return []
    df = pd.read_csv(QUEUE, dtype={"lb_track": str, "lb_album": str})
    df = df[df["found"] != "no"].dropna(subset=["dz_track"])
    df["dz_track"] = df["dz_track"].astype(int)
    seen = {e.item for e in feedback.read(USER)}
    df = df[~("track:" + df["dz_track"].astype(str)).isin(seen)]
    r = rec()
    claude = df["claude"] if "claude" in df else pd.Series(np.nan, index=df.index)
    df["why_claude"] = df["reason"].where(~df["reason"].astype(str).str.startswith(("Rated ", "Too new")), None)
    df["pred_model"], df["why_model"], df["sd"] = np.nan, None, np.nan
    if r is not None and "item" in df:
        has = df["item"].notna()
        df = df[~(has & df["item"].isin(r.rated))].copy()
        has = df["item"].notna()
        items = df.loc[has, "item"].astype(int).to_numpy()
        n = 10 ** df.loc[has, "item"].map(popularity())
        df.loc[has, "pred_model"] = recommender.shrink(r.predict(items), n, r.b).clip(1, 10)
        df.loc[has, "sd"] = r.uncertainty(items)  # how unsure the model still is about this listener here
        names = item_names()
        why = []
        for item, favs, cnt in zip(items, r.nearest_favourites(items), n):
            near = " and ".join(names.get(f, "?") for f in favs)
            src = f"{int(cnt):,} listeners have rated it" if cnt == cnt else "no community ratings yet, placed from text alone"
            why.append(f"Nearest to records you love: {near}. ({src})" if near else None)
        df.loc[has, "why_model"] = why
    # the listening-behaviour space scores the song itself when it knows it, else the song's album
    lm = lrec()
    df["pred_album_space"] = df["pred_model"]
    if lm is not None and "lb_track" in df:
        sp = lm.space
        key = lambda v: int(v) if isinstance(v, str) and v else None
        rows = [sp.track_row.get(key(t)) if sp.track_row.get(key(t)) is not None else sp.album_row.get(key(a))
                for t, a in zip(df["lb_track"], df["lb_album"])]
        known = np.array([r is not None for r in rows])
        if known.any():
            rr = np.array([r for r in rows if r is not None])
            lb = recommender.shrink(lm.predict(rr), sp.n_users[rr], lm.b, k=sp.shrink_k).clip(1, 10)
            df["pred_listen"] = np.nan
            df.loc[known, "pred_listen"] = lb
            is_song = np.array([sp.track_row.get(key(t)) is not None for t in df["lb_track"]])
            # where both spaces know the pick, average them; the album space still carries more evidence per album
            both_spaces = df["pred_model"].notna() & df["pred_listen"].notna()
            wa, wl = BLEND  # fitted by cross-validation on held-out ratings; see README
            df["pred_model"] = np.where(both_spaces, wa * df["pred_model"] + wl * df["pred_listen"], df["pred_model"].fillna(df["pred_listen"]))
            df.loc[known, "sd"] = df.loc[known, "sd"].fillna(pd.Series(lm.uncertainty(rr), index=df.index[known]))
            why_l = pd.Series(None, index=df.index, dtype=object)
            song_rows = df.index[known & is_song]
            if len(song_rows):
                favs = lm.nearest_favourites(np.array([r for r, k, sgl in zip(rows, known, is_song) if k and sgl]))
                why_l[song_rows] = ["Played by the listeners who play " + " and ".join(sp.name(f) for f in fv) if fv else None for fv in favs]
            df["why_model"] = why_l.fillna(df["why_model"])
    # default ranking is the learned model alone; the knowledge re-rank is an opt-in blend
    both = df["pred_model"].notna() & claude.reindex(df.index).notna()
    df["pred_blend"] = np.where(both, 0.6 * claude.reindex(df.index) + 0.4 * df["pred_model"], df["pred_model"].fillna(claude.reindex(df.index)))
    df["pred"] = df["pred_model"].fillna(df["pred_blend"])
    df["scored_by"] = np.where(df["pred_model"].notna(), "model", "knowledge")
    # one song per album: the same record can arrive through several lanes
    df = df.sort_values("pred", ascending=False).drop_duplicates("dz_track")
    df = df[~df["dz_album"].duplicated() | df["dz_album"].isna()]
    df["pop"] = df["item"].map(popularity()) if "item" in df else np.nan
    # variety: each further song by the same artist is nudged down the order (its shown score is unchanged)
    df["spread"] = 0.3 * df.groupby(df["artist"].astype(str).map(norm)).cumcount()
    df["song"] = df["song"].astype(str).map(strip_edition).str.replace(r"\s*\((DAY|Live)\b[^)]*\)", "", regex=True)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64").astype(object).where(df["year"].notna(), None)
    cols = ["dz_track", "song", "artist", "album", "year", "cover", "pred", "pred_model", "pred_blend", "why_model", "why_claude",
            "source", "link", "new_artist", "scored_by", "pop", "sd", "spread"]
    return [{k: _clean(v) for k, v in r.items()} for r in df[[c for c in cols if c in df]].to_dict("records")]


class Feedback(BaseModel):
    dz_track: int | None = None  # a song from the listening queue ...
    aoty_item: int | None = None  # ... or an album from teach mode
    signal: str  # thumb | rating | unheard
    value: float = 0.0
    listened: float = 0.0  # seconds of the preview heard before the verdict


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/queue")
def api_queue():
    return {"items": queue(), "stats": stats()}


def stats() -> dict:
    events = feedback.read(USER)
    thumbs = [e.value for e in events if e.source == "app" and e.signal == "thumb"]
    return {
        "liked": sum(v > 0 for v in thumbs),
        "passed": sum(v < 0 for v in thumbs),
        "rated": sum(e.source == "app" and e.signal == "rating" for e in events),
        "signals": max([m.n_signals for m in (rec(), lrec()) if m is not None], default=0),
    }


@app.post("/api/feedback")
def api_feedback(fb: Feedback):
    if (fb.dz_track is None) == (fb.aoty_item is None):
        raise HTTPException(400, "give exactly one of dz_track or aoty_item")
    if fb.signal == "thumb" and fb.value not in (1, -1):
        raise HTTPException(400, "thumb must be 1 or -1")
    if fb.signal == "rating" and not 1 <= fb.value <= 10:
        raise HTTPException(400, "rating must be 1-10")
    if fb.signal not in ("thumb", "rating", "unheard"):
        raise HTTPException(400, "unknown signal")
    key = f"track:{fb.dz_track}" if fb.dz_track is not None else f"aoty:{fb.aoty_item}"
    events = [feedback.Event(item=key, signal=fb.signal, value=fb.value, source="app")]
    if fb.listened > 0:  # kept for future models; an explicit verdict always outranks it
        events.append(feedback.Event(item=key, signal="play", value=min(fb.listened / 30.0, 1.0), source="app"))
    feedback.append(USER, events)
    for m in (rec(), lrec()):
        if m is not None:
            m.fit()  # a few milliseconds each: the next queue request is already re-ranked
    return {"ok": True, "stats": stats()}


_pool = None


def teach_pool() -> pd.DataFrame:
    """Well-known albums (so the listener probably has an opinion) that have cover art available."""
    global _pool
    if _pool is None:
        a = pd.read_parquet(ROOT / "data/external/aoty/albums.parquet")
        links = pd.read_parquet(ROOT / "data/processed/aoty_dz_links.parquet")[["aoty_item", "dz_album"]]
        _pool = a[a.n >= 120].merge(links, left_on="item", right_on="aoty_item")
    return _pool


TEACH_TRACKS = ROOT / "data" / "cache" / "teach_tracks.json"


def teach_song(item: int, dz_album: int, artist: str = "") -> dict | None:
    """The best-known song on an album, remembered once looked up, and registered so that a
    verdict on the song reaches the taste model."""
    cache = json.loads(TEACH_TRACKS.read_text()) if TEACH_TRACKS.exists() else {}
    if str(item) not in cache:
        tracks = [t for t in album_tracks(dz_album) if t["preview"]]
        if not tracks:
            cache[str(item)] = None
        else:
            t = max(tracks, key=lambda t: t["rank"])
            cache[str(item)] = {"dz_track": t["dz_track"], "song": t["title"]}
            lb = lrec().space.exact_track(artist, t["title"]) if lrec() is not None else None
            recommender.write_links([{"key": f"track:{t['dz_track']}", "aoty": item, "lb_album": None, "lb_track": lb}])
        TEACH_TRACKS.write_text(json.dumps(cache))
    return cache[str(item)]


@app.get("/api/calibrate")
def api_calibrate(n: int = 12):
    """Songs whose ratings would teach the taste model most right now: the best-known track from
    each album the model is least sure about, among albums it thinks the listener might like."""
    r = rec()
    if r is None:
        return {"items": [], "stats": stats()}
    done = {e.item for e in feedback.read(USER)}
    pool = teach_pool()
    pool = pool[~pool["item"].isin(r.rated) & ~("aoty:" + pool["item"].astype(str)).isin(done)]
    picks = pool.set_index("item").loc[r.most_informative(pool["item"].to_numpy(), 5 * n)].reset_index()
    items = []
    for _, x in picks.drop_duplicates("artist").iterrows():  # one question per artist at a time
        t = teach_song(int(x["item"]), int(x.dz_album), x.artist)
        if t and f"track:{t['dz_track']}" not in done:
            items.append({"item": int(x["item"]), "dz_track": t["dz_track"], "song": strip_edition(t["song"]), "artist": x.artist,
                          "album": x.title, "year": int(x.year) if pd.notna(x.year) else None, "genres": x.genres or "",
                          "cover": cover(int(x.dz_album)), "link": f"https://www.deezer.com/track/{t['dz_track']}"})
        if len(items) >= n:
            break
    return {"items": items, "stats": stats(), "pool": len(pool)}


@app.get("/api/preview/{dz_track}")
def api_preview(dz_track: int):
    """Deezer preview links are signed and expire, so fetch a fresh one on demand."""
    hit = _preview.get(dz_track)
    if hit and time.time() - hit[0] < 600:
        return RedirectResponse(hit[1])
    url = requests.get(f"https://api.deezer.com/track/{dz_track}", timeout=15).json().get("preview")
    if not url:
        raise HTTPException(404, "no preview for this track")
    _preview[dz_track] = (time.time(), url)
    return RedirectResponse(url)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8096)))
