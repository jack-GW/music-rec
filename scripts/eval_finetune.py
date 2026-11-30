"""Evaluate fine-tuned LLM item vectors on one listener's held-out ratings (cold start).

Usage: python scripts/eval_finetune.py --tag eval     (downloads the vectors from the Modal volume first)
"""
import argparse
import subprocess

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

from musicrec.deezer import norm
from musicrec.evaluate import metrics
from musicrec.load import ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="eval")
args = ap.parse_args()
out = ROOT / "data/models"
for name in ("items", "plain", "genre", "rated"):
    subprocess.run(["modal", "volume", "get", "music-rec-hf-cache", f"out/ft_{args.tag}_{name}.npy", str(out / f"ft_{args.tag}_{name}.npy"), "--force"],
                   check=True, capture_output=True)
show = lambda m: {k: round(v, 3) for k, v in m.items() if k in ("spearman", "pair_acc", "rmse", "top10%_love(>=8)")}


def cv(X, y, g):
    oof = np.zeros(len(y), np.float32)
    for tr, te in GroupKFold(5).split(X, y, g):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        oof[te] = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit((X[tr] - mu) / sd, y[tr]).predict((X[te] - mu) / sd)
    return oof


J = pd.read_parquet(ROOT / "data/processed/john_aoty.parquet")
items = np.load(out / f"ft_{args.tag}_items.npy")
pos = {int(i): k for k, i in enumerate(items)}
rows = np.array([pos[int(i)] for i in J["item"]])
y, g = J.rating.to_numpy(np.float32), pd.factorize(J.artist.map(norm))[0]
frozen = np.load(out / "hybrid_eval.npz")["content"][J["item"].to_numpy()]
print(f"--- {len(J)} rated albums, none of them seen in training (cold start)")
print("frozen 8B embedding + tower   ", show(metrics(y, cv(frozen, y, g))))
print("fine-tuned LLM, name only     ", show(metrics(y, cv(np.load(out / f'ft_{args.tag}_plain.npy')[rows], y, g))))
print("fine-tuned LLM, name + genres ", show(metrics(y, cv(np.load(out / f'ft_{args.tag}_genre.npy')[rows], y, g))))
f = pd.read_csv(ROOT / "data/cache/llm_eval/frame.csv")
R = np.load(out / f"ft_{args.tag}_rated.npy")
print(f"--- all {len(f)} rated releases incl. singles and songs")
print("fine-tuned LLM, name only     ", show(metrics(f.rating.to_numpy(np.float32), cv(R, f.rating.to_numpy(np.float32), f.dz_artist_id.to_numpy()))))
