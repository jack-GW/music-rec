"""SQLite catalogue of artists, albums and tracks, grown by crawling Deezer's artist graph.

The catalogue is shared by every listener: it holds what exists, not what anyone thinks of it.
`hop` is the graph distance from the nearest seed artist and `links` counts how many crawled
artists list this one as related, which is a cheap popularity-within-the-neighbourhood signal.
"""
from __future__ import annotations

import sqlite3

from .load import ROOT

DB = ROOT / "data" / "catalog.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS artists(
  dz_artist INTEGER PRIMARY KEY, name TEXT, fans INTEGER DEFAULT 0,
  hop INTEGER, links INTEGER DEFAULT 0, done INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS albums(
  dz_album INTEGER PRIMARY KEY, dz_artist INTEGER, title TEXT, date TEXT, type TEXT,
  fans INTEGER DEFAULT 0, genre_id INTEGER, tracks_done INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS tracks(
  dz_track INTEGER PRIMARY KEY, dz_album INTEGER, title TEXT, isrc TEXT,
  duration INTEGER, rank INTEGER, position INTEGER);
CREATE INDEX IF NOT EXISTS artists_todo ON artists(done, hop, links);
CREATE INDEX IF NOT EXISTS albums_artist ON albums(dz_artist);
CREATE INDEX IF NOT EXISTS tracks_album ON tracks(dz_album);
CREATE INDEX IF NOT EXISTS tracks_isrc ON tracks(isrc);
"""


def connect() -> sqlite3.Connection:
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB, timeout=60)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    return con


def cover(dz_album: int, size: str = "big") -> str:
    """Deezer serves album art from a stable redirect, so covers need not be stored."""
    return f"https://api.deezer.com/album/{dz_album}/image?size={size}"


def album_text(artist: str, title: str, date: str | int | None, kind: str) -> str:
    """The one-line description of a release that knowledge encoders embed. Keep stable:
    embeddings computed from one format are not comparable with another."""
    year = str(date or "")[:4]
    kind = {"album": "album", "ep": "EP", "single": "single", "track": "song"}.get(kind, kind or "album")
    return f"{artist} - {title} ({year} {kind})"
