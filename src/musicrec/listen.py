"""The listening-behaviour space: albums and tracks embedded from who plays what (ListenBrainz).

Item identity is the pipeline's stable 64-bit key of (artist name, title), so a rating keeps
pointing at the right row when the model is retrained on a newer dump.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata

import numpy as np
import pandas as pd

from .deezer import norm
from .load import ROOT
from .match import Index, strip_edition
from .recommender import TasteModel

DIR = ROOT / "data" / "models" / "lb"


def lb_key(artist: str, title: str) -> int:
    """The data pipeline's item key, recomputed locally: low 64 bits of md5 over the normalised
    (artist, title). Must match scripts/modal_listenbrainz.py's item_key exactly."""
    def n(x: str) -> str:
        x = unicodedata.normalize("NFC", x).translate(str.maketrans("’‘“”", "\'\'\"\""))
        return re.sub(r"\s+", " ", x).strip().lower()
    return int.from_bytes(hashlib.md5((n(artist) + chr(31) + n(title)).encode()).digest()[8:], "little")


def available() -> bool:
    return (DIR / "items.npy").exists()


class Space:
    """Item vectors plus lookups from names and keys to rows."""

    def __init__(self):
        self.albums = pd.read_parquet(DIR / "albums.parquet")
        self.tracks = pd.read_parquet(DIR / "tracks.parquet")
        V = np.load(DIR / "items.npy").astype(np.float32)
        self.mu, self.sd = V.mean(0), V.std(0) + 1e-6
        self.V = (V - self.mu) / self.sd
        self.n_albums = len(self.albums)
        # how much evidence an item needs before its vector is trusted, scaled to the size of the training data
        meta = json.loads((DIR / "meta.json").read_text()) if (DIR / "meta.json").exists() else {}
        self.min_users, self.shrink_k = meta.get("min_users", 20), meta.get("shrink_k", 5.0)
        # keys are 64-bit: keep them as Python ints everywhere (a float would round them)
        self.album_row = {int(k): int(r) for k, r in zip(self.albums.album_key.to_numpy(np.uint64), self.albums.row)}
        self.track_row = {int(k): int(r) for k, r in zip(self.tracks.track_key.to_numpy(np.uint64), self.tracks.row)}
        # listeners per vector row (after variants were merged); older models lack the file
        f = DIR / "n_users.npy"
        self.n_users = np.load(f) if f.exists() else np.concatenate([self.albums.n_users.to_numpy(), self.tracks.n_users.to_numpy()])
        if "variant" in self.tracks:  # keep variants for key lookups above, but list each song and album once
            self.albums, self.tracks = self.albums[~self.albums.variant], self.tracks[~self.tracks.variant]
        self._arow = dict(zip(self.albums.row.to_numpy(), range(len(self.albums))))
        self._trow = dict(zip(self.tracks.row.to_numpy(), range(len(self.tracks))))
        self._ia = self._it = None

    # -- name matching (fuzzy indexes are slow to build, so only on demand: importers and queue builders)
    def find_album(self, artist: str, title: str, alt: str | None = None):
        if self._ia is None:
            self._ia = Index(self.albums.artist_name, self.albums.release_name, [int(k) for k in self.albums.album_key.to_numpy(np.uint64)])
        return self._ia.find(artist, title, alt)

    def find_track(self, artist: str, title: str, alt: str | None = None):
        if self._it is None:
            self._it = Index(self.tracks.artist_name, self.tracks.track_name, [int(k) for k in self.tracks.track_key.to_numpy(np.uint64)])
        return self._it.find(artist, strip_edition(title.split(" / ")[0]), alt)

    def exact_track(self, artist: str, title: str):
        """Instant lookup by recomputing the key, for the app (no index to build)."""
        for t in dict.fromkeys([title, strip_edition(title)]):
            k = lb_key(artist, t)
            if k in self.track_row:
                return k
        return None

    def exact_album(self, artist: str, title: str):
        for t in dict.fromkeys([title, strip_edition(title)]):
            k = lb_key(artist, t)
            if k in self.album_row:
                return k
        return None

    def name(self, row: int) -> str:
        if row in self._arow:
            a = self.albums.iloc[self._arow[row]]
            return f"{a.artist_name} – {a.release_name}"
        t = self.tracks.iloc[self._trow[row]]
        return f"{t.artist_name} – {t.track_name}"


class ListenModel(TasteModel):
    """A listener's taste vector in the listening-behaviour space. Songs are first-class here: a verdict
    on a song is fitted against that song's own vector, and every track in the space gets a score."""

    def __init__(self, user: str = "default", space: Space | None = None):
        self.space = space or Space()
        super().__init__(self.space.V, user)

    def resolve(self, key: str, links: dict) -> int | None:
        link = links.get(key)
        if not link:
            return None
        if link["lb_track"] is not None and link["lb_track"] in self.space.track_row:
            return self.space.track_row[link["lb_track"]]
        if link["lb_album"] is not None and link["lb_album"] in self.space.album_row:
            return self.space.album_row[link["lb_album"]]
        return None
