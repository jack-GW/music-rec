"""Local web app: audition recommended songs and give feedback.

Run:  python -m musicrec.app            (then open http://localhost:8096)
Every thumb or rating is appended to the listener's feedback log, which the
taste models train on.
"""
from __future__ import annotations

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

from . import feedback, recommender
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
    df = pd.read_csv(QUEUE)
    df = df[df["found"] != "no"].dropna(subset=["dz_track"])
    df["dz_track"] = df["dz_track"].astype(int)
    seen = {e.item for e in feedback.read(USER)}
    df = df[~("track:" + df["dz_track"].astype(str)).isin(seen)]
    r = rec()
    claude = df["claude"] if "claude" in df else pd.Series(np.nan, index=df.index)
    df["why_claude"] = df["reason"].where(~df["reason"].astype(str).str.startswith(("Rated ", "Too new")), None)
    df["pred_model"], df["why_model"] = np.nan, None
    if r is not None and "item" in df:
        has = df["item"].notna()
        df = df[~(has & df["item"].isin(r.rated))].copy()
        has = df["item"].notna()
        items = df.loc[has, "item"].astype(int).to_numpy()
        n = 10 ** df.loc[has, "item"].map(popularity())
        df.loc[has, "pred_model"] = recommender.shrink(r.predict(items), n, r.b).clip(1, 10)
        names = item_names()
        why = []
        for item, favs, cnt in zip(items, r.nearest_favourites(items), n):
            near = " and ".join(names.get(f, "?") for f in favs)
            src = f"{int(cnt):,} listeners have rated it" if cnt == cnt else "no community ratings yet, placed from text alone"
            why.append(f"Nearest to records you love: {near}. ({src})" if near else None)
        df.loc[has, "why_model"] = why
    # default ranking is the learned model alone; the knowledge re-rank is an opt-in blend
    both = df["pred_model"].notna() & claude.reindex(df.index).notna()
    df["pred_blend"] = np.where(both, 0.6 * claude.reindex(df.index) + 0.4 * df["pred_model"], df["pred_model"].fillna(claude.reindex(df.index)))
    df["pred"] = df["pred_model"].fillna(df["pred_blend"])
    df["scored_by"] = np.where(df["pred_model"].notna(), "model", "knowledge")
    # one song per album: the same record can arrive through several lanes
    df = df.sort_values("pred", ascending=False).drop_duplicates("dz_track")
    df = df[~df["dz_album"].duplicated() | df["dz_album"].isna()]
    df["pop"] = df["item"].map(popularity()) if "item" in df else np.nan
    df["song"] = df["song"].astype(str).map(strip_edition).str.replace(r"\s*\((DAY|Live)\b[^)]*\)", "", regex=True)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64").astype(object).where(df["year"].notna(), None)
    cols = ["dz_track", "song", "artist", "album", "year", "cover", "pred", "pred_model", "pred_blend", "why_model", "why_claude",
            "source", "link", "new_artist", "scored_by", "pop"]
    return [{k: _clean(v) for k, v in r.items()} for r in df[[c for c in cols if c in df]].to_dict("records")]


class Feedback(BaseModel):
    dz_track: int
    signal: str  # thumb | rating
    value: float
    listened: float = 0.0  # seconds of the preview heard before the verdict


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/queue")
def api_queue():
    events = feedback.read(USER)
    thumbs = [e.value for e in events if e.source == "app" and e.signal == "thumb"]
    return {
        "items": queue(),
        "stats": {
            "liked": sum(v > 0 for v in thumbs),
            "passed": sum(v < 0 for v in thumbs),
            "rated": sum(e.source == "app" and e.signal == "rating" for e in events),
            "signals": rec().n_signals if rec() is not None else 0,
        },
    }


@app.post("/api/feedback")
def api_feedback(fb: Feedback):
    if fb.signal == "thumb" and fb.value not in (1, -1):
        raise HTTPException(400, "thumb must be 1 or -1")
    if fb.signal == "rating" and not 1 <= fb.value <= 10:
        raise HTTPException(400, "rating must be 1-10")
    if fb.signal not in ("thumb", "rating"):
        raise HTTPException(400, "unknown signal")
    events = [feedback.Event(item=f"track:{fb.dz_track}", signal=fb.signal, value=fb.value, source="app")]
    if fb.listened > 0:  # kept for future models; an explicit verdict always outranks it
        events.append(feedback.Event(item=f"track:{fb.dz_track}", signal="play", value=min(fb.listened / 30.0, 1.0), source="app"))
    feedback.append(USER, events)
    if rec() is not None:
        rec().fit()  # a few milliseconds: the next queue request is already re-ranked
    return {"ok": True}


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
