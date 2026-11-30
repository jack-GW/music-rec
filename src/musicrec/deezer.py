"""Match albums to Deezer and fetch 30-second track previews.

Deezer's public API needs no key. Limit is 50 requests / 5 s per IP.
Preview URLs are signed and expire, so they are downloaded right after lookup.
"""
from __future__ import annotations

import json
import re
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from rapidfuzz import fuzz

from .load import ROOT

API = "https://api.deezer.com"
CACHE = ROOT / "data" / "cache" / "deezer"
AUDIO = ROOT / "data" / "cache" / "previews"

_session = requests.Session()
_lock = threading.Lock()
_last = [0.0]
MIN_INTERVAL = 0.11  # ~9 req/s, under the 10/s cap


def _get(path: str, **params) -> dict:
    for attempt in range(6):
        with _lock:
            wait = MIN_INTERVAL - (time.time() - _last[0])
            if wait > 0:
                time.sleep(wait)
            _last[0] = time.time()
        try:
            r = _session.get(f"{API}{path}", params=params, timeout=20)
            d = r.json()
        except (requests.RequestException, ValueError):
            time.sleep(1 + attempt)
            continue
        err = d.get("error") if isinstance(d, dict) else None
        if err and err.get("code") == 4:  # quota
            time.sleep(2 + attempt)
            continue
        return d
    return {}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").casefold()
    s = re.sub(r"\((deluxe|remaster|expanded|bonus|anniversary|special)[^)]*\)", " ", s)
    s = re.sub(r"\[[^\]]*\]", " ", s)
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"^the\s+", "", s.strip())
    return re.sub(r"\s+", " ", s).strip()


def _q(s: str) -> str:
    return re.sub(r'["\']', " ", s).strip()


def score(cand: dict, artists: list[str], title: str) -> float:
    ca, ct = norm(cand["artist"]["name"]), norm(cand["title"])
    a = max(max(fuzz.token_set_ratio(ca, norm(x)), fuzz.partial_ratio(ca, norm(x))) for x in artists if x)
    t = max(fuzz.ratio(ct, norm(title)), 0.9 * fuzz.token_set_ratio(ct, norm(title)))
    return min(a, t)


def match_album(artist: str, title: str, alt_artist: str | None = None, min_score: float = 82) -> dict | None:
    """Best Deezer album for (artist, title), or None."""
    artists = [a for a in dict.fromkeys([artist, alt_artist]) if a]
    queries = [f'artist:"{_q(a)}" album:"{_q(title)}"' for a in artists]
    queries += [f"{_q(a)} {_q(title)}" for a in artists]
    best, best_s = None, 0.0
    for q in queries:
        for c in _get("/search/album", q=q, limit=15).get("data", []):
            s = score(c, artists, title)
            # prefer the plain edition: exact-title bonus, then fewer tracks
            s_adj = s + (1 if norm(c["title"]) == norm(title) else 0) - 0.01 * (c.get("nb_tracks") or 0)
            if s >= min_score and s_adj > best_s:
                best, best_s = c, s_adj
        if best is not None:
            break
    if best is None:
        return None
    return {
        "dz_album": best["id"],
        "dz_title": best["title"],
        "dz_artist": best["artist"]["name"],
        "dz_artist_id": best["artist"]["id"],
        "dz_tracks": best.get("nb_tracks"),
        "dz_type": best.get("record_type"),
        "dz_score": round(best_s, 1),
        "cover": best.get("cover_medium", ""),
    }


def album_tracks(dz_album: int) -> list[dict]:
    d = _get(f"/album/{dz_album}/tracks", limit=200)
    return [
        {"dz_track": t["id"], "title": t["title"], "duration": t["duration"], "preview": t.get("preview") or "",
         "rank": t.get("rank") or 0, "isrc": t.get("isrc") or "", "position": t.get("track_position") or 0}
        for t in d.get("data", [])
    ]


def pick(tracks: list[dict], k: int) -> list[dict]:
    """Up to k tracks with previews, spread evenly over the tracklist; skips sub-45s interludes when possible."""
    ok = [t for t in tracks if t["preview"]]
    long = [t for t in ok if t["duration"] >= 45]
    ok = long or ok
    if len(ok) <= k:
        return ok
    idx = sorted({round(i * (len(ok) - 1) / (k - 1)) for i in range(k)})
    return [ok[i] for i in idx]


def _download(t: dict) -> bool:
    out = AUDIO / f"{t['dz_track']}.mp3"
    if out.exists() and out.stat().st_size > 10_000:
        return True
    try:
        r = requests.get(t["preview"], timeout=30)
        if r.status_code == 200 and len(r.content) > 10_000:
            out.write_bytes(r.content)
            return True
    except requests.RequestException:
        pass
    return False


def fetch_album_previews(dz_album: int, k: int = 5) -> list[int]:
    """Download up to k previews for an album; returns the track ids now on disk. Cached."""
    AUDIO.mkdir(parents=True, exist_ok=True)
    (CACHE / "albums").mkdir(parents=True, exist_ok=True)
    meta = CACHE / "albums" / f"{dz_album}.json"
    if meta.exists():
        return json.loads(meta.read_text())
    chosen = pick(album_tracks(dz_album), k)
    with ThreadPoolExecutor(5) as ex:
        got = [t["dz_track"] for t, ok in zip(chosen, ex.map(_download, chosen)) if ok]
    meta.write_text(json.dumps(got))
    return got


def match_track(artist: str, title: str, alt_artist: str | None = None, min_score: float = 82) -> dict | None:
    """Best Deezer track for a single. 'A / B' titles are matched on the A-side."""
    title = re.split(r"\s+/\s+", title)[0]
    artists = [a for a in dict.fromkeys([artist, alt_artist]) if a]
    # collaborations are listed under the lead artist on Deezer
    artists += [re.split(r"\s+(?:&|x|feat\.?|with)\s+|,\s+", a)[0] for a in list(artists)]
    artists = list(dict.fromkeys(artists))
    best, best_s = None, 0.0
    for q in [f'artist:"{_q(a)}" track:"{_q(title)}"' for a in artists] + [f"{_q(artists[0])} {_q(title)}"]:
        for c in _get("/search/track", q=q, limit=15).get("data", []):
            if not c.get("preview"):
                continue
            s = score(c, artists, title) + 0.001 * min(c.get("rank", 0) / 1e4, 100)
            if s >= min_score and s > best_s:
                best, best_s = c, s
        if best is not None:
            break
    if best is None:
        return None
    out = AUDIO / f"{best['id']}.mp3"
    AUDIO.mkdir(parents=True, exist_ok=True)
    if not _download({"dz_track": best["id"], "preview": best["preview"]}):
        return None
    return {
        "dz_album": best["album"]["id"],
        "dz_title": best["title"],
        "dz_artist": best["artist"]["name"],
        "dz_artist_id": best["artist"]["id"],
        "dz_tracks": 1,
        "dz_type": "track",
        "dz_score": round(best_s, 1),
        "cover": best["album"].get("cover_medium", ""),
        "dz_album_title": best["album"].get("title", ""),
        "link": best.get("link", ""),
        "track_ids": [best["id"]],
    }
