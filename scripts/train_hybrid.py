"""Train the hybrid model on Album of the Year listeners plus critics.

Usage: python scripts/train_hybrid.py --tag prod
       python scripts/train_hybrid.py --tag eval --holdout data/processed/john_aoty.parquet
       python scripts/train_hybrid.py --tag bench --holdout-users data/cache/bench/test_users.npy
With --holdout, every album in that file is removed from training, so vectors for those
albums come from the tower alone: an honest test of albums the model has no ratings for.
Writes data/models/hybrid_<tag>.npz (item vectors) and hybrid_<tag>.pt (weights).
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from musicrec.cf import zscore_by_user
from musicrec.hybrid import item_vectors, train
from musicrec.load import ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="prod")
ap.add_argument("--holdout", default="")
ap.add_argument("--holdout-users", default="", help=".npy of user ids whose ratings are left out entirely (the benchmark's test users)")
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--d", type=int, default=64)
ap.add_argument("--emb", default="data/cache/aoty/qwen3_emb_8b.npy", help="text embeddings, one row per catalogue album")
args = ap.parse_args()

EXT = ROOT / "data/external"
R = pd.read_parquet(EXT / "aoty/ratings.parquet")
if args.holdout_users:
    R = R[~R.user.isin(np.load(args.holdout_users))]
C = pd.read_parquet(EXT / "critics/ratings.parquet")
C["user"] = pd.factorize(C.critic)[0] + R.user.max() + 1
R = zscore_by_user(pd.concat([R, C[["user", "item", "rating"]]], ignore_index=True))
E = np.load(ROOT / args.emb)
cold = pd.read_parquet(args.holdout)["item"].to_numpy() if args.holdout else None
print(f"{len(R)} ratings, {R.user.max() + 1} raters, {len(E)} albums, holding out {0 if cold is None else len(cold)} albums", flush=True)

t = time.time()
model = train(R, E, int(R.user.max()) + 1, cold_items=cold, d=args.d, epochs=args.epochs)
print(f"trained in {time.time() - t:.0f}s", flush=True)

out = ROOT / "data/models"
out.mkdir(exist_ok=True)
items = np.arange(len(E))
np.savez(out / f"hybrid_{args.tag}.npz", full=item_vectors(model, E, items), content=item_vectors(model, E))
torch.save({"state": model.state_dict(), "d": args.d, "d_in": E.shape[1], "n_users": int(R.user.max()) + 1, "n_items": len(E)},
           out / f"hybrid_{args.tag}.pt")
print("saved", out / f"hybrid_{args.tag}.npz")
