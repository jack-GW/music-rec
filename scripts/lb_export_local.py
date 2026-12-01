"""Put a locally trained prototype of the listening model into the layout the app loads
(the same files scripts/modal_lb_train.py writes for the full model). Used to test the loader."""
import json

import numpy as np
import pandas as pd
import pyarrow.feather as feather

from musicrec.load import ROOT

M, out = ROOT / "data/models", ROOT / "data/models/lb"
V = np.load(M / "lb_proto_items.npy").astype(np.float16)
D = ROOT / "data/external/listenbrainz/pilot"
a = pd.read_parquet(M / "lb_proto_albums.parquet").merge(pd.read_parquet(D / "albums.parquet", columns=["album_id", "album_key", "last_year"]), on="album_id").sort_values("row")
t = pd.read_parquet(M / "lb_proto_tracks.parquet").merge(pd.read_parquet(D / "tracks.parquet", columns=["track_id", "track_key", "last_year"]), on="track_id").sort_values("row")
for f in out.glob("*"):
    f.unlink()
np.save(out / "items.npy", V)
np.save(out / "mu.npy", V.astype(np.float32).mean(0))
np.save(out / "sd.npy", V.astype(np.float32).std(0) + 1e-6)
np.save(out / "n_users.npy", np.concatenate([a.n_users.to_numpy(), t.n_users.to_numpy()]).astype(np.int32))
for name, df, key in (("album", a, "album_key"), ("track", t, "track_key")):
    k = df[key].to_numpy(np.uint64)
    o = np.argsort(k)
    np.save(out / f"{name}_keys.npy", k[o])
    np.save(out / f"{name}_rows.npy", df.row.to_numpy(np.int32)[o])
feather.write_feather(a[["row", "artist_name", "release_name", "n_users", "last_year"]].rename(columns={"release_name": "title"}).reset_index(drop=True), out / "albums.arrow", compression="uncompressed")
feather.write_feather(t[["row", "artist_name", "track_name", "n_users", "last_year"]].rename(columns={"track_name": "title"}).reset_index(drop=True), out / "tracks.arrow", compression="uncompressed")
(out / "meta.json").write_text(json.dumps({"n_albums": len(a), "n_items": len(V), "d": V.shape[1] - 1, "min_users": 20, "shrink_k": 5.0, "source": "ListenBrainz pilot slice"}))
print("exported", len(a), "albums and", len(t), "tracks")
