"""Add releases that have no ratings anywhere to the scoreable catalogue.

Their vectors come from the text tower alone. Reads Deezer albums plus their text embeddings,
skips anything the rating catalogue already covers, and writes
data/models/extra_items.parquet + extra_vectors.npy (item ids continue after the core albums).

Usage: python scripts/add_cold_items.py --albums data/processed/candidates.csv --emb data/cache/cand/qwen3_emb_8b.npy
       python scripts/add_cold_items.py --albums data/processed/dz_albums.parquet --vectors data/models/ft_prod_dz.npy
"""
import argparse

import numpy as np
import pandas as pd
import torch

from musicrec.hybrid import Hybrid, item_vectors
from musicrec.load import ROOT
from musicrec.match import Index, strip_edition
from musicrec.recommender import EXTRA_ITEMS, EXTRA_VECTORS, MODELS

ap = argparse.ArgumentParser()
ap.add_argument("--albums", required=True)
ap.add_argument("--emb", default="", help="frozen text embeddings, pushed through the hybrid tower")
ap.add_argument("--vectors", default="", help="ready-made item vectors, e.g. from the fine-tuned LLM")
ap.add_argument("--tag", default="prod")
args = ap.parse_args()

d = pd.read_parquet(args.albums) if args.albums.endswith(".parquet") else pd.read_csv(args.albums)
if args.vectors:
    V = np.load(args.vectors).astype(np.float32)
else:
    ck = torch.load(MODELS / f"hybrid_{args.tag}.pt", weights_only=False)
    model = Hybrid(ck["n_users"], ck["n_items"], ck["d_in"], ck["d"])
    model.load_state_dict(ck["state"])
    V = item_vectors(model.eval(), np.load(args.emb))
assert len(V) == len(d), "albums and vectors must line up row for row"

A = pd.read_parquet(ROOT / "data/external/aoty/albums.parquet")
ix = Index(A.artist, A.title, A["item"])
covered = np.array([ix.find(str(a), strip_edition(str(t))) is not None for a, t in zip(d.artist, d.title)])
d, V = d[~covered].reset_index(drop=True), V[~covered]
d = d.assign(item=len(A) + np.arange(len(d)), year=pd.to_numeric(d.date.astype(str).str[:4], errors="coerce"), kind=d.type)
keep = ["item", "dz_album", "artist", "title", "year", "kind", "fans"] + [c for c in ("hop", "links") if c in d]
d[keep].to_parquet(EXTRA_ITEMS, index=False)
np.save(EXTRA_VECTORS, V)
print(f"{covered.sum():,} already covered by the rating catalogue; added {len(d):,} cold-start releases (ids {len(A):,}-{len(A) + len(d) - 1:,})")
