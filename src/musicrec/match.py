"""Match (artist, title) pairs between catalogues that share no ids."""
from __future__ import annotations

import re
from collections import defaultdict

from rapidfuzz import fuzz, process

from .deezer import norm

_EDITION = re.compile(
    r"[\(\[][^\)\]]*\b(deluxe|remaster(ed)?|expanded|bonus|anniversary|special|legacy|collector'?s?|edition|version|"
    r"reissue|original album|mono|stereo|explicit|clean)\b[^\)\]]*[\)\]]",
    re.I,
)


def strip_edition(title: str) -> str:
    """'Horses (Legacy Edition)' -> 'Horses'."""
    return _EDITION.sub(" ", title or "").strip() or (title or "")


def key(artist: str, title: str) -> tuple[str, str]:
    return norm(artist), norm(strip_edition(title))


class Index:
    """Exact match on normalised (artist, title), then fuzzy title match within the same artist."""

    def __init__(self, artists, titles, ids):
        self.exact: dict[tuple[str, str], int] = {}
        self.by_artist: dict[str, list[tuple[str, int]]] = defaultdict(list)
        for a, t, i in zip(artists, titles, ids):
            k = key(str(a), str(t))
            self.exact.setdefault(k, i)
            self.by_artist[k[0]].append((k[1], i))

    def find(self, artist: str, title: str, alt_artist: str | None = None, min_score: float = 90):
        for a in dict.fromkeys([artist, alt_artist]):
            if not a:
                continue
            k = key(a, title)
            if k in self.exact:
                return self.exact[k]
            pool = self.by_artist.get(k[0])
            if pool:
                hit = process.extractOne(k[1], [p[0] for p in pool], scorer=fuzz.ratio, score_cutoff=min_score)
                if hit:
                    return pool[hit[2]][1]
        return None


def base_key(artist: str, title: str) -> tuple[str, str]:
    """Like key(), but drops every parenthetical, so alternate editions and re-recordings of one
    album collapse together: 'IGOR (Physical Release)' and 'Animals (2018 Remix)' -> 'igor', 'animals'."""
    base = re.sub(r"[\(\[][^\)\]]*[\)\]]", " ", title or "").strip()
    return norm(artist), norm(base or title or "")
