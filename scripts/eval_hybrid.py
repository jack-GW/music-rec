"""How well do hybrid item vectors predict one listener's held-out ratings?

Artist-grouped cross-validation, as everywhere else. Usage: python scripts/eval_hybrid.py --tag eval
"""
import argparse
import glob

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

from musicrec.deezer import norm
from musicrec.evaluate import metrics
from musicrec.hybrid import Hybrid, item_vectors
from musicrec.load import ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="eval")
args = ap.parse_args()

V = np.load(ROOT / f"data/models/hybrid_{args.tag}.npz")
J = pd.read_parquet(ROOT / "data/processed/john_aoty.parquet")
A = pd.read_parquet(ROOT / "data/external/aoty/albums.parquet")
mf = np.load(ROOT / "data/external/aoty/mf64.npz")
show = lambda m: {k: round(v, 3) for k, v in m.items() if k in ("spearman", "pair_acc", "rmse", "top10%_love(>=8)")}


def cv(X, y, g):
    oof = np.zeros(len(y), np.float32)
    for tr, te in GroupKFold(5).split(X, y, g):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        oof[te] = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit((X[tr] - mu) / sd, y[tr]).predict((X[te] - mu) / sd)
    return oof


it, y, g = J["item"].to_numpy(), J.rating.to_numpy(np.float32), pd.factorize(J.artist.map(norm))[0]
print(f"--- {len(J)} rated albums that exist in the rating data")
print("community mean (no model)        ", show(metrics(y, A["mean"].to_numpy(np.float32)[it])))
print("matrix factorisation (sees them) ", show(metrics(y, cv(np.c_[mf["Q"][it], mf["b"][it]], y, g))))
print(f"hybrid[{args.tag}] full vectors         ", show(metrics(y, cv(V["full"][it], y, g))))
print(f"hybrid[{args.tag}] tower only           ", show(metrics(y, cv(V["content"][it], y, g))))

# every rated release that has a text embedding, including singles and albums outside the rating data
f = pd.read_csv(ROOT / "data/cache/llm_eval/frame.csv")
E = np.load(ROOT / "data/cache/llm_eval/qwen3_emb_8b.npy")
ck = torch.load(ROOT / f"data/models/hybrid_{args.tag}.pt", weights_only=False)
model = Hybrid(ck["n_users"], ck["n_items"], ck["d_in"], ck["d"]); model.load_state_dict(ck["state"]); model.eval()
T = item_vectors(model, E)
y2, g2 = f.rating.to_numpy(np.float32), f.dz_artist_id.to_numpy()
claude = pd.concat([pd.read_csv(x) for x in sorted(glob.glob(str(ROOT / "data/cache/llm_eval/fold*_pred.csv")))]).set_index("rym_id").pred
print(f"--- all {len(f)} rated releases with a text embedding (albums, EPs, singles, songs)")
print("ridge on raw 8B embedding        ", show(metrics(y2, cv(E.astype(np.float32), y2, g2))))
print(f"hybrid[{args.tag}] tower only           ", show(metrics(y2, cv(T, y2, g2))))
print("tower's own consensus guess      ", show(metrics(y2, T[:, -1])))
print("claude (in-context)              ", show(metrics(y2, f.rym_id.map(claude).to_numpy(np.float32))))
