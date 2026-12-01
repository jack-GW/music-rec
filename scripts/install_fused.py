"""Install the fused ratings model built by scripts/modal_fusion.py (`produce`) as the app's ratings model.

Fetches <tag>/ from the "music-rec-lb" volume and writes:
  data/models/hybrid_prod.npz, .pt   the ratings model (the previous one is kept once as hybrid_prod_before_fused.*)
  data/models/lb/fused.npy           a ratings-space vector for every row of the installed listening model
  data/models/extra_items.parquet, extra_vectors.npy   releases outside the rating data, re-placed by the new tower
then relearns the priors. Rebuild the queue afterwards: python scripts/build_queue.py
The fused vectors only fit the listening model they were built from (meta.json names it).

Usage: python scripts/install_fused.py [--tag fused]
"""
import argparse
import json
import shutil
import subprocess
import sys

from musicrec.listen import DIR
from musicrec.load import ROOT
from musicrec.recommender import MODELS

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="fused")
args = ap.parse_args()

tmp = MODELS / "fused_incoming"
shutil.rmtree(tmp, ignore_errors=True)
tmp.mkdir(parents=True)
for f in ("meta.json", "hybrid_fused.npz", "hybrid_fused.pt", "dz_vectors.npy", "lb_fused.npy"):  # everything first, then swap
    subprocess.run(["modal", "volume", "get", "music-rec-lb", f"{args.tag}/{f}", str(tmp / f), "--force"], check=True, capture_output=True)
    print("fetched", f, f"{(tmp / f).stat().st_size / 1e6:,.0f} MB", flush=True)
meta = json.loads((tmp / "meta.json").read_text())
lb = json.loads((DIR / "meta.json").read_text())
assert meta["lb_rows"] == lb["n_items"], f"built for a listening model with {meta['lb_rows']} rows, the installed one has {lb['n_items']}"
for ext in ("npz", "pt"):
    keep = MODELS / f"hybrid_prod_before_fused.{ext}"
    if not keep.exists() and (MODELS / f"hybrid_prod.{ext}").exists():
        shutil.copyfile(MODELS / f"hybrid_prod.{ext}", keep)
    shutil.move(tmp / f"hybrid_fused.{ext}", MODELS / f"hybrid_prod.{ext}")
shutil.move(tmp / "lb_fused.npy", DIR / "fused.npy")
run = lambda *a: subprocess.run([sys.executable, *a], check=True, cwd=ROOT)  # noqa: E731
run("scripts/add_cold_items.py", "--albums", "data/processed/dz_albums.parquet", "--vectors", str(tmp / "dz_vectors.npy"))
run("scripts/learn_prior.py")
shutil.rmtree(tmp)
print("installed:", meta)
