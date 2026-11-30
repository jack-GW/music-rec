"""Try training recipes for the listening-behaviour model on the pilot slice, judged on one listener's
held-out ratings (albums: artist-grouped CV; songs: taste vector fitted on albums, tested on songs).

Usage: python scripts/lb_sweep.py
"""
import itertools
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

from musicrec.deezer import norm
from musicrec.implicit import train
from musicrec.listen import lb_key
from musicrec.load import ROOT, load_ratings
from musicrec.recommender import read_links

D = ROOT / "data/external/listenbrainz/pilot"
albums = pd.read_parquet(D / "albums.parquet")
tracks = pd.read_parquet(D / "tracks.parquet")
albums, tracks = albums[albums.n_users >= 5].reset_index(drop=True), tracks[tracks.n_users >= 5].reset_index(drop=True)
ua, ut = pd.read_parquet(D / "user_albums.parquet"), pd.read_parquet(D / "user_tracks.parquet")
na, nt = len(albums), len(tracks)


def canon(df: pd.DataFrame, mbid: str) -> np.ndarray:
    """Row of the most-listened item that shares this item's MBID: merges 'feat.' and spelling variants."""
    first = df[df[mbid].notna() & (df[mbid] != "")].reset_index().sort_values("n_users", ascending=False).drop_duplicates(mbid).set_index(mbid)["index"]
    return df[mbid].map(first).fillna(pd.Series(np.arange(len(df)), index=df.index)).astype(int).to_numpy()


a_row = pd.Series(np.arange(na), index=albums.album_id.to_numpy())
t_row = pd.Series(np.arange(nt), index=tracks.track_id.to_numpy())
ua, ut = ua[ua.album_id.isin(a_row.index)], ut[ut.track_id.isin(t_row.index)]
ia0, it0 = a_row.loc[ua.album_id].to_numpy(), t_row.loc[ut.track_id].to_numpy()
ca, ct = canon(albums, "release_mbid"), canon(tracks, "recording_mbid")
print(f"{na:,} albums ({(ca != np.arange(na)).sum():,} are variants of another), {nt:,} tracks ({(ct != np.arange(nt)).sum():,} variants)")

r = load_ratings()
L = read_links()
akey = {int(k): i for i, k in enumerate(albums.album_key.to_numpy(np.uint64))}
tkey = {int(k): i for i, k in enumerate(tracks.track_key.to_numpy(np.uint64))}
r["a"] = [akey.get(L[f"rym:{i}"]["lb_album"]) for i in r.rym_id]
r["t"] = [tkey.get(L[f"rym:{i}"]["lb_track"]) for i in r.rym_id]
ma, mt = r.dropna(subset=["a"]).astype({"a": int}), r[r.a.isna()].dropna(subset=["t"]).astype({"t": int})
ya, ga = ma.rating.to_numpy(np.float32), pd.factorize(ma.artist_latin.map(norm))[0]
dev = "mps" if torch.backends.mps.is_available() else "cpu"


def judge(V: np.ndarray, merge: bool) -> dict:
    ra = ca[ma.a] if merge else ma.a.to_numpy()
    rt = na + (ct[mt.t] if merge else mt.t.to_numpy())
    X, oof = V[ra], np.zeros(len(ya))
    for a, b in GroupKFold(5).split(X, ya, ga):
        m, s = X[a].mean(0), X[a].std(0) + 1e-6
        oof[b] = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit((X[a] - m) / s, ya[a]).predict((X[b] - m) / s)
    m, s = X.mean(0), X.std(0) + 1e-6
    songs = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit((X - m) / s, ya).predict((V[rt] - m) / s)
    return {"albums": round(spearmanr(ya, oof).statistic, 3), "songs": round(spearmanr(mt.rating, songs).statistic, 3)}


rows = []
grid = [dict(d=64, negatives=4, merge=False, binary=False, epochs=6), dict(d=64, negatives=4, merge=True, binary=False, epochs=6),
        dict(d=128, negatives=4, merge=True, binary=False, epochs=6), dict(d=64, negatives=16, merge=True, binary=False, epochs=6),
        dict(d=64, negatives=4, merge=True, binary=True, epochs=6), dict(d=64, negatives=4, merge=True, binary=False, epochs=12)]
for cfg in grid:
    ia, it = (ca[ia0], ct[it0]) if cfg["merge"] else (ia0, it0)
    df = pd.DataFrame({"u": np.concatenate([ua.user_id.to_numpy(), ut.user_id.to_numpy()]), "i": np.concatenate([ia, na + it]),
                       "p": np.concatenate([ua.plays.to_numpy(), ut.plays.to_numpy()])}).groupby(["u", "i"], as_index=False).p.sum()
    users, u = np.unique(df.u.to_numpy(), return_inverse=True)
    plays = np.ones(len(df)) if cfg["binary"] else df.p.to_numpy()
    t = time.time()
    model = train(u, df.i.to_numpy(), plays, len(users), na + nt, [(0, na), (na, na + nt)], d=cfg["d"], epochs=cfg["epochs"],
                  negatives=cfg["negatives"], dev=dev, verbose=False)
    V = np.c_[model.items.weight.detach().cpu().numpy(), model.bias.weight.detach().cpu().numpy()]
    rows.append({**cfg, **judge(V, cfg["merge"]), "sec": round(time.time() - t)})
    print(rows[-1], flush=True)
print(pd.DataFrame(rows).to_string(index=False))
