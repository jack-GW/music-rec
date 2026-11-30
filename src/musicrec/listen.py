"""The listening-behaviour space: albums and tracks embedded from who plays what (ListenBrainz).

Item identity is the pipeline's stable 64-bit key of (artist name, title), so a rating keeps
pointing at the right row when the model is retrained on a newer dump.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .deezer import norm
from .load import ROOT
from .match import Index, strip_edition
from .recommender import TasteModel

DIR = ROOT / "data" / "models" / "lb"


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
        self.n_users = np.concatenate([self.albums.n_users.to_numpy(), self.tracks.n_users.to_numpy()])
        self._ia = self._it = self._exact = None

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
        """Cheap exact lookup on normalised names, for the app."""
        if self._exact is None:
            self._exact = {(norm(a), norm(strip_edition(t))): k for a, t, k in
                           zip(self.tracks.artist_name, self.tracks.track_name, (int(k) for k in self.tracks.track_key.to_numpy(np.uint64)))}
        return self._exact.get((norm(artist), norm(strip_edition(title))))

    def name(self, row: int) -> str:
        if row < self.n_albums:
            a = self.albums.iloc[row]
            return f"{a.artist_name} – {a.release_name}"
        t = self.tracks.iloc[row - self.n_albums]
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
