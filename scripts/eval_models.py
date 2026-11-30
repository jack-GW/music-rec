"""Embed rated albums (if needed) and compare taste models with artist-grouped cross-validation.

Usage: python scripts/eval_models.py
"""
import numpy as np
import pandas as pd

from musicrec.audio import Store, embed_tracks
from musicrec.dataset import album_sets, rated_frame, year_side
from musicrec.evaluate import cross_validate
from musicrec.taste import KNN, MeanBaseline, Ridge, TasteNet

df = rated_frame()
store = embed_tracks([t for ts in df.track_ids for t in ts])
sets, ok = album_sets(df.track_ids, store)
df, sets = df[ok].reset_index(drop=True), [s for s, k in zip(sets, ok) if k]
y, groups = df.rating.to_numpy(np.float32), df.dz_artist_id.to_numpy()
side = year_side(df.year)
print(f"{len(df)} rated albums with audio, {len(set(groups))} artists, {sum(len(s) for s in sets)} tracks")

models = {
    "mean": (MeanBaseline, None),
    "knn": (KNN, None),
    "ridge": (Ridge, None),
    "ridge+year": (Ridge, side),
    "tastenet": (lambda: TasteNet(n_models=3), None),
    "tastenet+year": (lambda: TasteNet(n_models=3), side),
}
rows = {}
for name, (mk, s) in models.items():
    rows[name] = cross_validate(mk, sets, y, groups, side=s)
    print(name, {k: round(v, 3) for k, v in rows[name].items()}, flush=True)
print(pd.DataFrame(rows).T.round(3).to_string())
