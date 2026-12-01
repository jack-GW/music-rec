"""Download a trained listening-behaviour model from Modal into data/models/lb/, replacing the current one.

Usage: python scripts/install_lb_model.py --tag full-2789
Then relink ratings and rebuild the queue:  python scripts/import_rym.py && python scripts/build_queue.py
"""
import argparse
import json
import shutil
import subprocess

from musicrec.listen import DIR

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="full-2789")
args = ap.parse_args()

FILES = ["meta.json", "mu.npy", "sd.npy", "n_users.npy", "album_keys.npy", "album_rows.npy", "track_keys.npy", "track_rows.npy",
         "albums.arrow", "tracks.arrow", "items.npy"]
tmp = DIR.with_name("lb_incoming")
shutil.rmtree(tmp, ignore_errors=True)
tmp.mkdir(parents=True)
for f in FILES:  # fetch everything first, so a failed download never leaves a half-installed model
    subprocess.run(["modal", "volume", "get", "music-rec-lb", f"{args.tag}/model/{f}", str(tmp / f), "--force"], check=True, capture_output=True)
    print("fetched", f, f"{(tmp / f).stat().st_size / 1e6:,.0f} MB", flush=True)
shutil.rmtree(DIR, ignore_errors=True)
tmp.rename(DIR)
print("installed:", json.loads((DIR / "meta.json").read_text()))
