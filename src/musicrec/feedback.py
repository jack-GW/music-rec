"""One append-only feedback log per listener, whatever the source.

Every signal a listener gives (an RYM rating, a thumb in the app, a play from a
streaming export) becomes an Event. Models train on the log, so adding a source
means writing an importer that emits Events, nothing else.

Items are addressed as "track:<deezer id>" or "album:<deezer id>".
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .load import ROOT

LOGS = ROOT / "data" / "feedback"

# How each signal maps onto the 1-10 scale the models are trained on, and how much
# weight one event of that kind carries relative to an explicit rating.
THUMB_TARGET = {1.0: 8.5, -1.0: 3.5}
WEIGHT = {"rating": 1.0, "thumb": 0.7, "implicit": 0.5, "play": 0.15}


@dataclass
class Event:
    item: str  # "track:123" | "album:456"
    signal: str  # rating | thumb | implicit | play
    # rating: 1-10; thumb: +1 / -1; implicit: 1-10 inferred from listening history; play: fraction of a track heard (0-1)
    value: float
    source: str  # rym | app | spotify | apple
    ts: float = 0.0  # unix seconds; 0 when the source has no timestamp

    def target(self) -> float:
        """The event as a point on the 1-10 rating scale."""
        if self.signal in ("rating", "implicit"):
            return float(self.value)
        if self.signal == "thumb":
            return THUMB_TARGET[float(self.value)]
        return 4.0 + 4.0 * min(max(self.value, 0.0), 1.0)  # skipped ~4, played through ~8


def path(user: str) -> Path:
    LOGS.mkdir(parents=True, exist_ok=True)
    return LOGS / f"{user}.jsonl"


def append(user: str, events: list[Event]) -> None:
    with path(user).open("a") as f:
        for e in events:
            if not e.ts:
                e.ts = time.time()
            f.write(json.dumps(asdict(e)) + "\n")


def read(user: str) -> list[Event]:
    p = path(user)
    if not p.exists():
        return []
    return [Event(**json.loads(line)) for line in p.read_text().splitlines() if line.strip()]


def labels(user: str) -> dict[str, tuple[float, float]]:
    """item -> (target on the 1-10 scale, weight).

    Priority per item: the latest explicit signal (rating or thumb), else the latest score
    inferred from listening history, else the average of raw plays.
    """
    explicit: dict[str, Event] = {}
    implicit: dict[str, Event] = {}
    plays: dict[str, list[float]] = {}
    for e in read(user):
        if e.signal not in WEIGHT:  # e.g. "unheard": useful to know, but says nothing about taste
            continue
        if e.signal == "play":
            plays.setdefault(e.item, []).append(e.target())
            continue
        bucket = implicit if e.signal == "implicit" else explicit
        if e.item not in bucket or e.ts >= bucket[e.item].ts:
            bucket[e.item] = e
    out = {k: (e.target(), WEIGHT[e.signal]) for k, e in {**implicit, **explicit}.items()}
    for k, v in plays.items():
        if k not in out:
            # repeat listens add confidence, with diminishing returns
            out[k] = (sum(v) / len(v), min(WEIGHT["play"] * len(v) ** 0.5, 0.6))
    return out
