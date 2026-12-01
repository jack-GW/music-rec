"""The listening-behaviour space: albums and tracks embedded from who plays what (ListenBrainz).

Item identity is the data pipeline's stable 64-bit key of (artist name, title), so a rating keeps
pointing at the right row when the model is retrained on a newer dump. The model has millions of
items, so everything here is memory-mapped and looked up on demand; nothing is loaded wholesale.

Files in data/models/lb/ (written by scripts/modal_lb_train.py):
  items.npy  float16 (n_items, d+1)     mu.npy, sd.npy   per-column mean and spread
  n_users.npy  listeners per row        {album,track}_keys.npy / _rows.npy   sorted key -> row
  albums.arrow, tracks.arrow  (row, artist_name, title, n_users, last_year)   meta.json
  fused.npy  float16 (n_items, 65), optional: each row placed in the ratings space by the ratings model's tower
             from its listening vector (scripts/modal_fusion.py), so the ratings model can score songs too
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather

from .load import ROOT
from .match import strip_edition
from .prior import Prior
from .recommender import TasteModel

DIR = ROOT / "data" / "models" / "lb"


def available() -> bool:
    return (DIR / "items.npy").exists() and (DIR / "meta.json").exists()


def lb_key(artist: str, title: str) -> int:
    """The data pipeline's item key, recomputed locally: low 64 bits of md5 over the normalised
    (artist, title). Must match scripts/modal_listenbrainz.py's item_key exactly."""
    def n(x: str) -> str:
        x = unicodedata.normalize("NFC", x).translate(str.maketrans("’‘“”", "''\"\""))
        return re.sub(r"\s+", " ", x).strip().lower()
    return int.from_bytes(hashlib.md5((n(artist) + chr(31) + n(title)).encode()).digest()[8:], "little")


def _spellings(s: str) -> list[str]:
    """Spellings worth trying: MusicBrainz prefers typographic punctuation (‐ … ’) where other sources use ASCII."""
    out = [s, s.replace("-", "‐"), s.replace("...", "…"), s.replace("‐", "-").replace("–", "-"), s.replace(" & ", " and "), s.replace(" and ", " & ")]
    return list(dict.fromkeys(x for x in out if x))


def _titles(title: str) -> list[str]:
    bare = re.sub(r"\s*[\(\[][^\)\]]*[\)\]]", "", title).strip()
    out = []
    for t in (title, strip_edition(title), bare, title.split(" / ")[0]):
        out += _spellings(t)
    return list(dict.fromkeys(x for x in out if x))


class Std:
    """Standardised view of a memory-mapped float16 matrix; rows are converted only when read."""

    def __init__(self, raw: np.ndarray, mu: np.ndarray, sd: np.ndarray):
        self.raw, self.mu, self.sd = raw, mu.astype(np.float32), sd.astype(np.float32)
        self.shape = raw.shape

    def __len__(self) -> int:
        return len(self.raw)

    def __getitem__(self, idx) -> np.ndarray:
        if isinstance(idx, np.ndarray) and idx.ndim == 1 and len(idx) > 1:  # read from disk in row order
            order = np.argsort(idx)
            out = np.empty((len(idx), self.shape[1]), np.float32)
            out[order] = self.raw[idx[order]]
            return (out - self.mu) / self.sd
        return (np.asarray(self.raw[idx], dtype=np.float32) - self.mu) / self.sd

    def scores(self, w: np.ndarray, b: float, chunk: int = 1 << 19) -> np.ndarray:
        """w . standardised(row) + b for every row, without materialising the standardised matrix."""
        ws = (w / self.sd).astype(np.float32)
        off = float(b - self.mu @ ws)
        out = np.empty(len(self.raw), np.float32)
        for s in range(0, len(self.raw), chunk):
            out[s : s + chunk] = self.raw[s : s + chunk].astype(np.float32) @ ws + off
        return out


class Space:
    """Item vectors plus lookups between keys, rows and names."""

    def __init__(self, path=None):
        """`path` is another model directory with the same files, e.g. a candidate to compare with the installed one."""
        self.dir = d = Path(path) if path else DIR
        meta = json.loads((d / "meta.json").read_text())
        self.V = Std(np.load(d / "items.npy", mmap_mode="r"), np.load(d / "mu.npy"), np.load(d / "sd.npy"))
        self.n_albums = meta["n_albums"]
        self.n_users = np.load(d / "n_users.npy", mmap_mode="r")
        self.fused = np.load(d / "fused.npy", mmap_mode="r") if (d / "fused.npy").exists() else None
        self._keys = {k: (np.load(d / f"{k}_keys.npy", mmap_mode="r"), np.load(d / f"{k}_rows.npy", mmap_mode="r")) for k in ("album", "track")}
        # how much evidence an item needs before its vector is trusted, scaled to the size of the training data
        self.min_users, self.shrink_k = meta.get("min_users", 20), meta.get("shrink_k", 5.0)
        self._names: dict[str, pa.Table] = {}

    def _row(self, kind: str, key: int | None) -> int | None:
        if key is None:
            return None
        keys, rows = self._keys[kind]
        i = int(np.searchsorted(keys, np.uint64(key)))
        return int(rows[i]) if i < len(keys) and int(keys[i]) == int(key) else None

    def album_row(self, key: int | None) -> int | None:
        return self._row("album", key)

    def track_row(self, key: int | None) -> int | None:
        return self._row("track", key)

    def _find(self, kind: str, artist: str, title: str, alt: str | None) -> int | None:
        for a in dict.fromkeys(x for art in (artist, alt) if art for x in _spellings(art)):
            for t in _titles(title):
                k = lb_key(a, t)
                r = self._row(kind, k)
                if r is not None and self.n_users[r] > 0:
                    return k
        return None

    def find_album(self, artist: str, title: str, alt: str | None = None) -> int | None:
        """Key of the album with this artist and title, trying the usual spelling differences."""
        return self._find("album", artist, title, alt)

    def find_track(self, artist: str, title: str, alt: str | None = None) -> int | None:
        return self._find("track", artist, title, alt)

    exact_album, exact_track = find_album, find_track

    def names(self, rows) -> pd.DataFrame:
        """artist_name, title, n_users for the given rows (albums and tracks may be mixed)."""
        rows = np.asarray(rows, dtype=np.int64)
        out = []
        for kind in ("albums", "tracks"):
            if kind not in self._names:
                self._names[kind] = feather.read_table(self.dir / f"{kind}.arrow", memory_map=True)
            t = self._names[kind]
            r = t.column("row").to_numpy()
            pos = np.searchsorted(r, rows)
            ok = (pos < len(r)) & (r[np.minimum(pos, len(r) - 1)] == rows)
            if ok.any():
                out.append(t.take(pa.array(pos[ok])).to_pandas())
        return pd.concat(out, ignore_index=True).set_index("row").reindex(rows).reset_index() if out else pd.DataFrame(columns=["row", "artist_name", "title", "n_users"])

    def name(self, row: int) -> str:
        n = self.names([row])
        return "?" if n.artist_name.isna().all() else f"{n.artist_name[0]} – {n.title[0]}"


def in_ratings_space(rec, sp: Space, rows=None) -> np.ndarray | None:
    """The ratings model's predicted rating for rows of the listening model (every row when `rows` is None), or
    None when the rows have not been placed in the ratings space. `rec` is the listener's Recommender."""
    if sp.fused is None:
        return None
    F, t = Std(sp.fused, rec.mu, rec.sd), rec.taste
    if rows is None:
        return t.rating(F.scores(t.w.astype(np.float32), t.b))
    return t.predict(F[np.asarray(rows, dtype=np.int64)])


AOTY_KEYS = ROOT / "data" / "cache" / "aoty_lb_keys.npy"


def aoty_rows(sp: Space) -> np.ndarray:
    """Row of every Album of the Year album in this space, -1 where the space does not know it. Matching by
    name takes minutes, so the keys are cached: they outlive retraining, rows do not."""
    if not AOTY_KEYS.exists():
        a = pd.read_parquet(ROOT / "data/external/aoty/albums.parquet").sort_values("item")
        np.save(AOTY_KEYS, np.array([sp.find_album(x, y) or 0 for x, y in zip(a.artist.fillna(""), a.title.fillna(""))], dtype=np.uint64))
    return np.array([-1 if r is None else r for r in (sp.album_row(int(k)) if k else None for k in np.load(AOTY_KEYS))])


class ListenModel(TasteModel):
    """A listener's taste vector in the listening-behaviour space. Songs are first-class here: a verdict
    on a song is fitted against that song's own vector, and every track in the space gets a score."""

    def __init__(self, user: str = "default", space: Space | None = None):
        self.space = space or Space()
        super().__init__(self.space.V, user, Prior.load(self.space.dir / "prior.npz"))

    def resolve(self, key: str, links: dict) -> int | None:
        link = links.get(key)
        if not link:
            return None
        r = self.space.track_row(link["lb_track"])
        return r if r is not None else self.space.album_row(link["lb_album"])
