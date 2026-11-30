"""Embed 30-second previews with a pretrained music model (CLAP).

Embeddings are cached per track in one .npz per model so they are computed once
and shared across every user.
"""
from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .load import ROOT

AUDIO = ROOT / "data" / "cache" / "previews"
EMB = ROOT / "data" / "embeddings"
SR = 48_000
MODEL = "laion/larger_clap_music"


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def decode(path: Path, sr: int = SR) -> np.ndarray | None:
    """mp3 -> mono float32 at `sr` via ffmpeg."""
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"],
        capture_output=True,
    )
    if p.returncode != 0 or len(p.stdout) < sr * 4 * 3:  # under 3 s is junk
        return None
    return np.frombuffer(p.stdout, dtype=np.float32)


class Store:
    """track id -> vector, persisted as a single .npz."""

    def __init__(self, name: str = "clap_music"):
        EMB.mkdir(parents=True, exist_ok=True)
        self.path = EMB / f"{name}.npz"
        if self.path.exists():
            z = np.load(self.path)
            self.ids, self.vecs = list(z["ids"]), list(z["vecs"])
        else:
            self.ids, self.vecs = [], []
        self._index = {int(i): n for n, i in enumerate(self.ids)}

    def __contains__(self, tid: int) -> bool:
        return int(tid) in self._index

    def get(self, tid: int) -> np.ndarray | None:
        n = self._index.get(int(tid))
        return None if n is None else self.vecs[n]

    def add(self, tid: int, v: np.ndarray) -> None:
        self._index[int(tid)] = len(self.ids)
        self.ids.append(int(tid))
        self.vecs.append(v.astype(np.float16))

    def save(self) -> None:
        np.savez(self.path, ids=np.array(self.ids, dtype=np.int64), vecs=np.stack(self.vecs))


class Clap:
    def __init__(self, model: str = MODEL):
        from transformers import ClapModel, ClapProcessor

        self.dev = device()
        self.model = ClapModel.from_pretrained(model).eval().to(self.dev)
        self.proc = ClapProcessor.from_pretrained(model)

    @torch.no_grad()
    def audio(self, waves: list[np.ndarray]) -> np.ndarray:
        x = self.proc(audios=waves, sampling_rate=SR, return_tensors="pt").to(self.dev)
        e = self.model.get_audio_features(**x)
        return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()

    @torch.no_grad()
    def text(self, prompts: list[str]) -> np.ndarray:
        x = self.proc(text=prompts, return_tensors="pt", padding=True).to(self.dev)
        e = self.model.get_text_features(**x)
        return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()


_clap: Clap | None = None


def get_clap() -> Clap:
    """One model per process: reloading it for every batch leaks GPU memory until the OS kills the job."""
    global _clap
    if _clap is None:
        _clap = Clap()
    return _clap


def embed_tracks(track_ids: list[int], store: Store | None = None, batch: int = 16, delete_audio: bool = False) -> Store:
    """Embed every track id that has a preview on disk and is not already in the store."""
    store = store or Store()
    todo = [t for t in dict.fromkeys(track_ids) if t not in store and (AUDIO / f"{t}.mp3").exists()]
    if not todo:
        return store
    clap = get_clap()
    with ThreadPoolExecutor(6) as ex:
        for i in range(0, len(todo), batch):
            chunk = todo[i : i + batch]
            waves = list(ex.map(lambda t: decode(AUDIO / f"{t}.mp3"), chunk))
            good = [(t, w) for t, w in zip(chunk, waves) if w is not None]
            if good:
                vecs = clap.audio([w for _, w in good])
                for (t, _), v in zip(good, vecs):
                    store.add(t, v)
            if delete_audio:
                for t in chunk:
                    (AUDIO / f"{t}.mp3").unlink(missing_ok=True)
            if (i // batch) % 50 == 0:
                store.save()
                print(f"embedded {i + len(chunk)}/{len(todo)}", flush=True)
    store.save()
    return store
