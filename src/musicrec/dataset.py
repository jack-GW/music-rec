"""Assemble (album track-embedding sets, ratings) for one listener."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .audio import Store
from .load import ROOT, load_ratings


def rated_frame() -> pd.DataFrame:
    """Ratings joined to their Deezer match, one row per rated release with audio."""
    m = pd.read_csv(ROOT / "data" / "processed" / "rated_deezer.csv").dropna(subset=["dz_album"])
    m["track_ids"] = m["track_ids"].map(json.loads)
    df = load_ratings().merge(m, on="rym_id")
    # different RYM issues of one release can land on the same Deezer album: keep one, average the rating
    df["rating"] = df.groupby("dz_album")["rating"].transform("mean")
    return df.drop_duplicates("dz_album").reset_index(drop=True)


def album_sets(track_lists, store: Store) -> tuple[list[np.ndarray], np.ndarray]:
    """Track vectors per album, plus a mask of which albums had at least one embedded track."""
    sets, ok = [], []
    for tids in track_lists:
        v = [store.get(t) for t in tids]
        v = [x for x in v if x is not None]
        ok.append(bool(v))
        sets.append(np.stack(v).astype(np.float32) if v else np.zeros((0, 512), np.float32))
    return sets, np.array(ok)


def year_side(years) -> np.ndarray:
    """Release year as two smooth features."""
    y = pd.to_numeric(pd.Series(years), errors="coerce").fillna(2010).to_numpy(dtype=np.float32)
    z = (y - 2000) / 25
    return np.stack([z, z**2], 1)
