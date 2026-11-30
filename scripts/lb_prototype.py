"""Prototype the listening-behaviour model on the ListenBrainz pilot slice and test it on one listener.

Usage: python scripts/lb_prototype.py [--dir data/external/listenbrainz/pilot] [--min-users 5]
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

from musicrec.deezer import norm
from musicrec.evaluate import metrics
from musicrec.implicit import train
from musicrec.load import ROOT, load_ratings
from musicrec.match import Index

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="data/external/listenbrainz/pilot")
ap.add_argument("--min-users", type=int, default=5)
ap.add_argument("--epochs", type=int, default=6)
ap.add_argument("--d", type=int, default=64)
args = ap.parse_args()
D = ROOT / args.dir

albums = pd.read_parquet(D / "albums.parquet")
tracks = pd.read_parquet(D / "tracks.parquet")
albums, tracks = albums[albums.n_users >= args.min_users], tracks[tracks.n_users >= args.min_users]
ua, ut = pd.read_parquet(D / "user_albums.parquet"), pd.read_parquet(D / "user_tracks.parquet")
na, nt = len(albums), len(tracks)
a_idx = pd.Series(np.arange(na), index=albums.album_id.to_numpy())
t_idx = pd.Series(na + np.arange(nt), index=tracks.track_id.to_numpy())
ua = ua[ua.album_id.isin(a_idx.index)]
ut = ut[ut.track_id.isin(t_idx.index)]
users, uu = np.unique(np.concatenate([ua.user_id.to_numpy(), ut.user_id.to_numpy()]), return_inverse=True)
u = uu
i = np.concatenate([a_idx.loc[ua.album_id].to_numpy(), t_idx.loc[ut.track_id].to_numpy()])
plays = np.concatenate([ua.plays.to_numpy(), ut.plays.to_numpy()])
print(f"{len(users):,} listeners, {na:,} albums, {nt:,} tracks, {len(u):,} listener-item pairs")

dev = "mps" if torch.backends.mps.is_available() else "cpu"
t = time.time()
model = train(u, i, plays, len(users), na + nt, [(0, na), (na, na + nt)], d=args.d, epochs=args.epochs, dev=dev)
print(f"trained on {dev} in {time.time() - t:.0f}s")
V = np.c_[model.items.weight.detach().cpu().numpy(), model.bias.weight.detach().cpu().numpy()]
out = ROOT / "data/models"
np.save(out / "lb_proto_items.npy", V.astype(np.float32))
albums.assign(row=np.arange(na))[["row", "album_id", "artist_name", "release_name", "n_users"]].to_parquet(out / "lb_proto_albums.parquet", index=False)
tracks.assign(row=na + np.arange(nt))[["row", "track_id", "artist_name", "track_name", "n_users"]].to_parquet(out / "lb_proto_tracks.parquet", index=False)

# ---- one listener: fold their ratings in and test on held-out artists
r = load_ratings()
ia = Index(albums.artist_name, albums.release_name, np.arange(na))
it = Index(tracks.artist_name, tracks.track_name, na + np.arange(nt))
r["a_row"] = [ia.find(a, t, alt) for a, t, alt in zip(r.artist_latin, r.title, r.artist)]
r["t_row"] = [it.find(a, t.split(" / ")[0], alt) for a, t, alt in zip(r.artist_latin, r.title, r.artist)]
show = lambda m: {k: round(v, 3) for k, v in m.items() if k in ("spearman", "pair_acc", "top10%_love(>=8)")}


def cv(X, y, g):
    oof = np.zeros(len(y), np.float32)
    for a, b in GroupKFold(5).split(X, y, g):
        m, s = X[a].mean(0), X[a].std(0) + 1e-6
        oof[b] = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit((X[a] - m) / s, y[a]).predict((X[b] - m) / s)
    return oof


ma = r.dropna(subset=["a_row"]).astype({"a_row": int})
y, g = ma.rating.to_numpy(np.float32), pd.factorize(ma.artist_latin.map(norm))[0]
print(f"--- {len(ma)} of {len(r)} rated releases found among listening-data albums")
print("listening-behaviour album vectors:", show(metrics(y, cv(V[ma.a_row], y, g))))
print("popularity only (log listeners):  ", show(metrics(y, np.log(albums.n_users.to_numpy()[ma.a_row]).astype(np.float32))))
recent = ma.year >= 2024
print(f"of which released 2024 or later: {int(recent.sum())}")

# does a taste vector fitted on ALBUMS score SONGS? fit on album matches, test on releases matched only as tracks
mt = r[r.a_row.isna()].dropna(subset=["t_row"]).astype({"t_row": int})
if len(mt) >= 30:
    mu, sd = V[ma.a_row].mean(0), V[ma.a_row].std(0) + 1e-6
    m = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit((V[ma.a_row] - mu) / sd, y)
    print(f"album-fitted taste vector applied to {len(mt)} rated songs (no song used in fitting):",
          show(metrics(mt.rating.to_numpy(np.float32), m.predict((V[mt.t_row] - mu) / sd).astype(np.float32))))
