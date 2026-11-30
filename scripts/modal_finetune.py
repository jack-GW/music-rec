"""Fine-tune the language model itself to predict taste (LoRA), on Modal.

The frozen-embedding tower can only use what a generic text embedding happens to expose.
Here the LLM is trained end to end on the rating data: text of a release -> LLM -> item
vector, scored against frozen rater embeddings. Albums in --holdout never appear in
training, so their error is a true cold-start measurement.

Genres are appended to the text half the time during training, so the model works both
with and without them at inference.

Usage:
  modal run scripts/modal_finetune.py --tag eval --holdout data/processed/john_aoty.parquet
Outputs (Modal volume music-rec-hf-cache, under out/): ft_<tag>_*.npy item vectors, ft_<tag>_lora/ adapter.
"""
import io
import json
from pathlib import Path

import modal

app = modal.App("music-rec-finetune")
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.5.1", "transformers==4.51.3", "peft==0.15.2", "accelerate", "numpy", "hf_transfer"
).env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/cache"})
vol = modal.Volume.from_name("music-rec-hf-cache", create_if_missing=True)

INSTRUCT = (
    "Instruct: Represent this music release by its genre, scene, critical acclaim "
    "and the kind of listener who loves it\nQuery: "
)


@app.function(image=image, gpu=["H100", "A100-80GB"], volumes={"/cache": vol}, timeout=3 * 3600)
def finetune(blob: bytes, texts: list[str], genres: list[str], extra: dict, tag: str,
             model_name: str = "Qwen/Qwen3-Embedding-8B", steps: int = 6000, items_per_step: int = 48,
             ratings_per_item: int = 128, lr: float = 1e-4, seed: int = 0, encode_all: bool = False) -> dict:
    import math
    import os
    import time

    import numpy as np
    import torch
    import torch.nn as nn
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    z = np.load(io.BytesIO(blob))
    U, I, Z, users_w, cold = z["user"], z["item"], z["z"], z["users"], z["cold"]
    n_items, d = len(texts), users_w.shape[1]

    # ratings grouped by item
    order = np.argsort(I, kind="stable")
    U, I, Z = U[order], I[order], Z[order]
    start = np.searchsorted(I, np.arange(n_items + 1))
    count = np.diff(start)
    is_cold = np.zeros(n_items, bool)
    is_cold[cold] = True
    # hold out some random albums too, so cold-start error is not measured on one listener's taste alone
    pool = np.flatnonzero((count >= 5) & ~is_cold)
    extra_cold = rng.choice(pool, 1500, replace=False)
    val_items = {"holdout": cold[count[cold] > 0], "random": extra_cold}
    is_cold[extra_cold] = True
    train_items = np.flatnonzero((count > 0) & ~is_cold)
    p = np.minimum(count[train_items], 64) ** 0.5
    p /= p.sum()

    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    base = AutoModel.from_pretrained(model_name, torch_dtype=torch.bfloat16).cuda()
    vol.commit()
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    for prm in model.parameters():
        if prm.requires_grad:
            prm.data = prm.data.float()
    h = base.config.hidden_size
    head = nn.Sequential(nn.Linear(h, 1024), nn.GELU(), nn.Linear(1024, d + 1)).cuda()
    users = torch.from_numpy(users_w).cuda()
    opt = torch.optim.AdamW([
        {"params": [q for q in model.parameters() if q.requires_grad], "lr": lr, "weight_decay": 0.0},
        {"params": head.parameters(), "lr": 10 * lr, "weight_decay": 0.01},
    ])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, 10 * lr], total_steps=steps, pct_start=0.05)

    def text(i: int, with_genre: bool) -> str:
        g = f" | genres: {genres[i]}" if with_genre and genres[i] else ""
        return INSTRUCT + texts[i] + g

    def encode(batch: list[str]) -> torch.Tensor:
        x = tok(batch, padding=True, truncation=True, max_length=96, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(**x).last_hidden_state[:, -1]
        return head(out.float())

    @torch.no_grad()
    def vectors(batch_texts: list[str], bs: int = 256) -> np.ndarray:
        model.eval()
        out = [encode(batch_texts[k : k + bs]).cpu().numpy() for k in range(0, len(batch_texts), bs)]
        model.train()
        return np.concatenate(out).astype(np.float32)

    def cold_rmse(items: np.ndarray, with_genre: bool) -> float:
        V = torch.from_numpy(vectors([text(i, with_genre) for i in items])).cuda()
        se, n = 0.0, 0
        for k, i in enumerate(items):
            s = slice(start[i], start[i + 1])
            pred = users[torch.from_numpy(U[s]).cuda()] @ V[k, :-1] + V[k, -1]
            se += (pred - torch.from_numpy(Z[s]).cuda()).pow(2).sum().item()
            n += s.stop - s.start
        return math.sqrt(se / max(n, 1))

    log = []
    t0 = time.time()
    model.train()
    for step in range(steps):
        items = rng.choice(train_items, items_per_step, p=p)
        V = encode([text(i, rng.random() < 0.5) for i in items])
        uu, zz, kk = [], [], []
        for k, i in enumerate(items):
            idx = np.arange(start[i], start[i + 1])
            if len(idx) > ratings_per_item:
                idx = rng.choice(idx, ratings_per_item, replace=False)
            uu.append(U[idx]); zz.append(Z[idx]); kk.append(np.full(len(idx), k))
        uu, zz, kk = (torch.from_numpy(np.concatenate(a)).cuda() for a in (uu, zz, kk))
        pred = (users[uu] * V[kk, :-1]).sum(-1) + V[kk, -1]
        # average within each album first, so heavily rated albums do not dominate the step
        per = torch.zeros(len(items), device="cuda").index_add_(0, kk, (pred - zz).pow(2))
        cnt = torch.zeros(len(items), device="cuda").index_add_(0, kk, torch.ones_like(zz))
        loss = (per / cnt).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == steps - 1:
            row = {"step": step, "loss": round(loss.item(), 4), "min": round((time.time() - t0) / 60, 1)}
            for name, its in val_items.items():
                row[f"{name}"] = round(cold_rmse(its, False), 4)
                row[f"{name}+genre"] = round(cold_rmse(its, True), 4)
            log.append(row)
            print(row, flush=True)

    os.makedirs("/cache/out", exist_ok=True)
    # an evaluation run only needs vectors for the held-out albums; a production run encodes the catalogue
    which = list(range(n_items)) if encode_all else [int(i) for i in cold]
    np.save(f"/cache/out/ft_{tag}_items.npy", np.array(which, dtype=np.int64))
    np.save(f"/cache/out/ft_{tag}_plain.npy", vectors([text(i, False) for i in which]))
    np.save(f"/cache/out/ft_{tag}_genre.npy", vectors([text(i, True) for i in which]))
    for name, tx in extra.items():
        np.save(f"/cache/out/ft_{tag}_{name}.npy", vectors([INSTRUCT + t for t in tx]))
    model.save_pretrained(f"/cache/out/ft_{tag}_lora")
    torch.save(head.state_dict(), f"/cache/out/ft_{tag}_head.pt")
    vol.commit()
    return {"log": log, "minutes": round((time.time() - t0) / 60, 1)}


@app.local_entrypoint()
def main(tag: str = "eval", holdout: str = "", steps: int = 6000, hybrid: str = "", model_name: str = "Qwen/Qwen3-Embedding-8B",
         encode_all: bool = False):
    import numpy as np
    import pandas as pd
    import torch

    from musicrec.cf import zscore_by_user
    from musicrec.load import ROOT

    EXT = ROOT / "data/external"
    R = pd.read_parquet(EXT / "aoty/ratings.parquet")
    C = pd.read_parquet(EXT / "critics/ratings.parquet")
    C["user"] = pd.factorize(C.critic)[0] + R.user.max() + 1
    R = zscore_by_user(pd.concat([R, C[["user", "item", "rating"]]], ignore_index=True))
    A = pd.read_parquet(EXT / "aoty/albums.parquet")
    texts = json.loads((ROOT / "data/cache/aoty/texts.json").read_text())
    # rater embeddings come from the frozen-tower model trained with the same albums held out
    users = torch.load(ROOT / f"data/models/hybrid_{hybrid or tag}.pt", weights_only=False)["state"]["users.weight"].cpu().numpy()
    cold = pd.read_parquet(holdout)["item"].to_numpy() if holdout else np.array([], dtype=np.int64)
    buf = io.BytesIO()
    np.savez(buf, user=R.user.to_numpy(np.int64), item=R["item"].to_numpy(np.int64), z=R.z.to_numpy(np.float32), users=users, cold=cold)
    extra = {"rated": json.loads((ROOT / "data/cache/llm_eval/texts.json").read_text())}
    if encode_all:  # a production run also places every crawled album that the rating data does not cover
        dz = ROOT / "data/cache/dz/texts.json"
        if dz.exists():
            extra["dz"] = json.loads(dz.read_text())
    res = finetune.remote(buf.getvalue(), texts, A.genres.fillna("").tolist(), extra, tag, model_name, steps, encode_all=encode_all)
    Path(ROOT / f"data/cache/finetune_{tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["log"][-1]), "| minutes:", res["minutes"])
