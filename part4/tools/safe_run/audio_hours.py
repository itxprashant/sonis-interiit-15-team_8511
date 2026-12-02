#!/usr/bin/env python3
"""Hours of audio in folders or file lists, for the hours_used column of data_manifest.csv.

  python3 audio_hours.py <folder or .txt list of paths> [...]      # one line per argument + a total
Counts .wav .flac .mp3 .ogg .m4a .opus files (recursively for folders). Uses soundfile when installed (any of the
Part 4 environments has it), else the standard library for .wav only. Unreadable files are counted and listed.
"""
import sys
import wave
from pathlib import Path

EXT = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus"}
try:
    import soundfile as sf
except ImportError:
    sf = None


def seconds(p: Path) -> float:
    if sf is not None:
        i = sf.info(str(p))
        return i.frames / i.samplerate
    with wave.open(str(p)) as w:
        return w.getnframes() / w.getframerate()


def files(arg: str):
    p = Path(arg)
    if p.is_dir():
        return [q for q in p.rglob("*") if q.suffix.lower() in EXT]
    return [Path(line.strip()) for line in p.read_text().splitlines() if line.strip()]


total = 0.0
for arg in sys.argv[1:]:
    secs, n, bad = 0.0, 0, []
    for f in files(arg):
        try:
            secs += seconds(f)
            n += 1
        except Exception:
            bad.append(str(f))
    total += secs
    print(f"{arg}: {n} files, {secs / 3600:.3f} h" + (f", {len(bad)} unreadable (first: {bad[0]})" if bad else ""))
print(f"TOTAL {total / 3600:.3f} h")
