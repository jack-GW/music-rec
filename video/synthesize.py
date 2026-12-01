"""Turn video/narration.json into one audio file per line, using the Mac's built-in speech.

Usage: python video/synthesize.py [--voice Daniel] [--rate 172]
Writes video/audio/<key>.wav and video/audio/durations.json. Install a premium voice in
System Settings > Accessibility > Spoken Content to get a far more natural result, then pass its name.
"""
import argparse
import json
import subprocess
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--voice", default="Daniel")
ap.add_argument("--rate", type=int, default=172)
args = ap.parse_args()

here = Path(__file__).parent
out = here / "audio"
out.mkdir(exist_ok=True)
lines = json.loads((here / "narration.json").read_text())
durations = {}
for key, text in lines.items():
    aiff, wav = out / f"{key}.aiff", out / f"{key}.wav"
    subprocess.run(["say", "-v", args.voice, "-r", str(args.rate), "-o", str(aiff), text], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(aiff), "-ar", "44100", "-ac", "1", str(wav)], check=True)
    aiff.unlink()
    d = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(wav)], capture_output=True, text=True, check=True)
    durations[key] = round(float(d.stdout), 2)
(out / "durations.json").write_text(json.dumps(durations, indent=1))
print(f"{len(durations)} lines, {sum(durations.values()):.1f} s of speech, voice {args.voice}")
