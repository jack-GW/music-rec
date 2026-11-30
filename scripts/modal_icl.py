"""In-context taste prediction with an open LLM on Modal.

The listener's ratings go in the prompt; the model reads them and predicts a rating for
each unseen release. Nothing is trained, so a new rating takes effect as soon as it is
appended. The shared ratings prefix is computed once (vLLM prefix caching), so scoring
thousands of candidates costs ~20 tokens each.

Ratings are shown on a 0-9 scale so every answer is one token; the prediction is the
probability-weighted mean of the digit the model would say next.

Usage:
  modal run scripts/modal_icl.py --folds data/cache/llm_eval --model Qwen/Qwen2.5-32B-Instruct-AWQ
"""
import json
from pathlib import Path

import modal

app = modal.App("music-rec-icl")
image = modal.Image.debian_slim(python_version="3.11").pip_install("vllm==0.8.5", "transformers==4.51.3", "hf_transfer").env(
    {"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/cache"}
)
vol = modal.Volume.from_name("music-rec-hf-cache", create_if_missing=True)

SYSTEM = (
    "You are an expert on music and on how individual listeners' tastes work. You will see one "
    "listener's ratings of music releases on a 0-9 scale (9 = an all-time favourite, 0 = hated), "
    "then one release they have not rated. Using what you know about the music and what their "
    "ratings reveal about their taste, predict the rating they would give. Answer with a single digit."
)


def chat_prompt(tok, shots: list[str], target: str) -> str:
    user = "The listener's ratings:\n" + "\n".join(shots) + f"\n\nPredict their rating for: {target}"
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def plain_prompt(shots: list[str], target: str) -> str:
    return (
        "One listener's ratings of music releases, on a 0-9 scale (9 = an all-time favourite, 0 = hated).\n\n"
        + "\n".join(shots)
        + f"\n{target}:"
    )


@app.function(image=image, gpu=["L40S", "A100-80GB", "H100"], volumes={"/cache": vol}, timeout=3600)
def predict(jobs: list[dict], model: str, variants: tuple = ("chat", "plain")) -> dict:
    """jobs: [{"key": ..., "shots": ["Artist - Title (year kind): 7", ...], "targets": [{"id":..., "text":...}]}]

    Returns {variant: {key: {id: [expected 1-10 rating, probability mass on digits]}}}.
    """
    import math

    from vllm import LLM, SamplingParams

    llm = LLM(model=model, enable_prefix_caching=True, max_model_len=24000, gpu_memory_utilization=0.92)
    vol.commit()
    tok = llm.get_tokenizer()
    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
    out: dict = {v: {} for v in variants}
    for job in jobs:
        for v in variants:
            prompts = [
                chat_prompt(tok, job["shots"], t["text"]) if v == "chat" else plain_prompt(job["shots"], t["text"])
                for t in job["targets"]
            ]
            res = llm.generate(prompts, sp, use_tqdm=False)
            preds = {}
            for t, r in zip(job["targets"], res):
                p = [0.0] * 10
                for lp in r.outputs[0].logprobs[0].values():
                    s = (lp.decoded_token or "").strip()
                    if len(s) == 1 and s.isdigit():
                        p[int(s)] += math.exp(lp.logprob)
                mass = sum(p)
                preds[str(t["id"])] = [sum(d * q for d, q in enumerate(p)) / mass + 1 if mass > 0 else None, mass]
            out[v][job["key"]] = preds
    return out


@app.local_entrypoint()
def main(folds: str, model: str = "Qwen/Qwen2.5-32B-Instruct-AWQ", out: str = "", seed: int = 0):
    import csv
    import random

    def text(r):
        return f"{r['artist_latin']} - {r['title']} ({r['year']} {r['kind']})"

    jobs = []
    for f in sorted(Path(folds).glob("fold*_train.csv")):
        k = f.name.split("_")[0]
        train = list(csv.DictReader(f.open()))
        random.Random(seed).shuffle(train)
        shots = [f"{text(r)}: {min(9, max(0, round(float(r['rating'])) - 1))}" for r in train]
        test = list(csv.DictReader((f.parent / f"{k}_test.csv").open()))
        jobs.append({"key": k, "shots": shots, "targets": [{"id": r["rym_id"], "text": text(r)} for r in test]})
    res = predict.remote(jobs, model)
    dest = Path(out or folds) / f"icl_{model.split('/')[-1]}.json"
    dest.write_text(json.dumps(res))
    print("wrote", dest)
