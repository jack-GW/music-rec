"""Turn video/narration.json into one audio file per line.

Default engine is Kokoro, an open neural speech model that runs on the laptop's CPU:
    python -m venv .venv-tts && .venv-tts/bin/pip install kokoro-onnx soundfile faster-whisper
    (model files kokoro-v1.0.onnx and voices-v1.0.bin from the kokoro-onnx GitHub release go in data/cache/kokoro/)
    .venv-tts/bin/python video/synthesize.py [--voice af_heart] [--speed 1.0] [--check]
`--engine say` falls back to the Mac's built-in speech (`--voice Daniel --rate 172`).
`--check` transcribes every line back with Whisper and reports any that do not match the script
(`--check-only` does that for the audio already there).
`--sampler a,b,c` writes video/audio/sampler.wav, the same two lines in each of those voices, and exits.

Writes video/audio/<key>.wav and video/audio/durations.json, which video/explainer.py reads for its timing.
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--engine", default="kokoro", choices=["kokoro", "say"])
ap.add_argument("--voice", default=None)
ap.add_argument("--speed", type=float, default=1.0)
ap.add_argument("--rate", type=int, default=172)
ap.add_argument("--check", action="store_true")
ap.add_argument("--check-only", action="store_true", help="transcribe the existing audio without regenerating it")
ap.add_argument("--sampler", default=None)
args = ap.parse_args()

here = Path(__file__).parent
out = here / "audio"
out.mkdir(exist_ok=True)
lines = json.loads((here / "narration.json").read_text())
MODELS = here.parent / "data" / "cache" / "kokoro"
SR = 44100


def trim(x: np.ndarray, sr: int, keep: float = 0.05) -> np.ndarray:
    """Drop the silence a speech model leaves at either end, keeping a short margin."""
    loud = np.flatnonzero(np.abs(x) > 0.01)
    if not len(loud):
        return x
    m = int(keep * sr)
    return x[max(0, loud[0] - m): loud[-1] + m]


def write(path: Path, x: np.ndarray, sr: int) -> float:
    import soundfile as sf
    tmp = path.with_suffix(".tmp.wav")
    sf.write(tmp, x, sr)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-ar", str(SR), "-ac", "1", str(path)], check=True)
    tmp.unlink()
    return round(len(x) / sr, 2)


def kokoro():
    from kokoro_onnx import Kokoro
    return Kokoro(str(MODELS / "kokoro-v1.0.onnx"), str(MODELS / "voices-v1.0.bin"))


def speak(k, text: str, voice: str) -> tuple[np.ndarray, int]:
    x, sr = k.create(text, voice=voice, speed=args.speed, lang="en-gb" if voice[0] == "b" else "en-us")
    return trim(np.asarray(x, dtype=np.float32), sr), sr


if args.sampler:
    k = kokoro()
    text = lines["question"] + " " + lines["lesson"]
    parts, sr = [], 24000
    for v in args.sampler.split(","):
        x, sr = speak(k, text, v)
        parts += [x / np.abs(x).max() * 0.89, np.zeros(int(0.9 * sr), np.float32)]
    d = write(out / "sampler.wav", np.concatenate(parts), sr)
    print(f"sampler: {args.sampler} in that order, {d:.0f} s")
    raise SystemExit

durations = {}
if args.check_only:
    pass
elif args.engine == "kokoro":
    voice = args.voice or "af_heart"
    k = kokoro()
    clips = {key: speak(k, text, voice) for key, text in lines.items()}
    gain = 0.89 / max(np.abs(x).max() for x, _ in clips.values())  # one gain for every line, so levels stay consistent
    for key, (x, sr) in clips.items():
        durations[key] = write(out / f"{key}.wav", x * gain, sr)
else:
    voice = args.voice or "Daniel"
    for key, text in lines.items():
        aiff, wav = out / f"{key}.aiff", out / f"{key}.wav"
        subprocess.run(["say", "-v", voice, "-r", str(args.rate), "-o", str(aiff), text], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(aiff), "-ar", str(SR), "-ac", "1", str(wav)], check=True)
        aiff.unlink()
        d = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(wav)], capture_output=True, text=True, check=True)
        durations[key] = round(float(d.stdout), 2)
if durations:
    (out / "durations.json").write_text(json.dumps(durations, indent=1))
    print(f"{len(durations)} lines, {sum(durations.values()):.1f} s of speech, {args.engine} voice {voice}")

if args.check or args.check_only:
    from faster_whisper import WhisperModel
    asr = WhisperModel("small.en", device="cpu", compute_type="int8")

    def words(s: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", s.lower().replace("-", " "))

    bad = 0
    for key, text in lines.items():
        pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out / f"{key}.wav"), "-f", "f32le", "-ac", "1", "-ar", "16000", "-"], capture_output=True, check=True).stdout
        heard = " ".join(seg.text for seg in asr.transcribe(np.frombuffer(pcm, np.float32), beam_size=5)[0]).strip()
        if words(heard) != words(text):
            bad += 1
            print(f"  {key}:\n    script: {text}\n    heard:  {heard}")
    print(f"transcription check: {len(lines) - bad} of {len(lines)} lines came back word for word")
