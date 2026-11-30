"""Knowledge embeddings for music releases from large language models, on Modal GPUs.

Two flavours:
  embed    - an LLM-based embedding model (sentence-transformers interface)
  hidden   - raw hidden states of a big instruct LLM at the last token of a prompt about the release

Usage:
  modal run scripts/modal_llm_embed.py --texts data/cache/llm_eval/texts.json --out data/cache/llm_eval
"""
import json
from pathlib import Path

import modal

app = modal.App("music-rec-llm-embed")
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.5.1", "transformers==4.51.3", "accelerate", "sentence-transformers==4.1.0", "numpy", "hf_transfer"
).env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/cache"})
vol = modal.Volume.from_name("music-rec-hf-cache", create_if_missing=True)

EMBED_INSTRUCT = (
    "Instruct: Represent this music release by its genre, scene, critical acclaim "
    "and the kind of listener who loves it\nQuery: "
)
HIDDEN_PROMPT = "Music release: {text}.\nAmong critics and dedicated music fans, the reputation of this release is"


@app.function(image=image, gpu=["L40S", "A100-80GB", "H100", "A100"], volumes={"/cache": vol}, timeout=3600)
def embed(texts: list[str], model: str = "Qwen/Qwen3-Embedding-8B", save_as: str = "") -> bytes:
    import io

    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(model, device="cuda", model_kwargs={"torch_dtype": torch.float16})
    v = st.encode(texts, prompt=EMBED_INSTRUCT, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    if save_as:  # large results go to the volume: fetch with `modal volume get music-rec-hf-cache out/<name>.npy`
        import os

        os.makedirs("/cache/out", exist_ok=True)
        np.save(f"/cache/out/{save_as}.npy", v.astype(np.float16))
        vol.commit()
        return b""
    vol.commit()
    buf = io.BytesIO()
    np.save(buf, v.astype(np.float16))
    return buf.getvalue()


@app.function(image=image, gpu=["A100-80GB", "H100"], volumes={"/cache": vol}, timeout=3600)
def hidden(texts: list[str], model: str = "Qwen/Qwen2.5-32B-Instruct", layers: tuple = (0.5, 0.65, 0.8, 1.0), save_as: str = "") -> bytes:
    """Returns float16 array (n_texts, n_layers, d): last-token hidden state at several depths."""
    import io

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    tok.padding_side = "left"
    llm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    vol.commit()
    n = llm.config.num_hidden_layers
    idx = [round(f * n) for f in layers]
    out = []
    for i in range(0, len(texts), 32):
        batch = [HIDDEN_PROMPT.format(text=t) for t in texts[i : i + 32]]
        x = tok(batch, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            hs = llm(**x, output_hidden_states=True).hidden_states
        out.append(torch.stack([hs[j][:, -1].float() for j in idx], 1).cpu().numpy().astype(np.float16))
    if save_as:  # one file per layer on the volume
        import os

        os.makedirs("/cache/out", exist_ok=True)
        H = np.concatenate(out)
        for k, f in enumerate(layers):
            np.save(f"/cache/out/{save_as}_L{int(f * 100)}.npy", H[:, k])
        vol.commit()
        return b""
    buf = io.BytesIO()
    np.save(buf, np.concatenate(out))
    return buf.getvalue()


@app.local_entrypoint()
def main(texts: str, out: str, which: str = "embed,hidden", prefix: str = "", volume_name: str = ""):
    t = json.loads(Path(texts).read_text())
    if volume_name and which == "hidden":
        hidden.remote(t, layers=(0.65, 1.0), save_as=volume_name)
        print("saved to volume as", f"out/{volume_name}_L65.npy and _L100.npy")
        return
    if volume_name:
        embed.remote(t, save_as=volume_name)
        print("saved to volume as", f"out/{volume_name}.npy")
        return
    jobs = {}
    if "embed" in which:
        jobs["qwen3_emb_8b"] = embed.spawn(t)
    if "hidden" in which:
        jobs["qwen25_32b_hidden"] = hidden.spawn(t)
    for name, call in jobs.items():
        Path(out, f"{prefix}{name}.npy").write_bytes(call.get())
        print("wrote", name)
