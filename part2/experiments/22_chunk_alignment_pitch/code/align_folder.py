"""Chunk alignment WITHOUT the join (team decision, 2026-11-30): a copy of a listening folder whose chunked clips have each chunk's
loudness, spectrum and pitch nudged toward the clip's own average (train/pilots/join.align: <= 4 dB gain, <= 3 dB per
band EQ, <= 1 semitone pitch, pitch only when > 30 cents off). The bridge's silences are kept exactly: the clip is split
at its breaks (exact-zero runs, train/long/bridge_join.locate), only the chunks between them are processed (lengths
unchanged), and the zero runs are put back untouched, so every break stays at the same time. One-call clips are copied.

    PART=k PARTS=n python train/long/align_folder.py <src listen root> <dst listen root>
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from train.long.bridge_join import locate  # noqa: E402
from train.long.mark_breaks import texts_of  # noqa: E402
from train.pilots.join import align  # noqa: E402
from train.pilots.longform import MAX_W, split_text  # noqa: E402

TAG = "=== CHUNK ALIGNMENT"
PITCH = os.environ.get("ALIGN_PITCH", "0") == "1"   # team decision 2026-11-30: the phase-vocoder pitch shift sounded noisy -> off


def align_clip(x, sr, text):
    ch = split_text(text, MAX_W)
    if len(ch) == 1:
        return x, None
    br = locate(x, sr, ch)
    if br is None:
        return x, None
    b = [0] + [v for r in br for v in r] + [len(x)]
    segs = [x[b[2 * i]:b[2 * i + 1]] for i in range(len(ch))]
    al, applied = align(segs, sr, level=True, timbre=True, pitch=PITCH)
    out = []
    for i, s in enumerate(al):
        s = np.asarray(s, dtype=np.float32)[:len(segs[i])]
        if len(s) < len(segs[i]):
            s = np.pad(s, (0, len(segs[i]) - len(s)))
        out.append(s)
        if i < len(br):
            out.append(x[br[i][0]:br[i][1]])                  # the bridge's silence, untouched
    y = np.concatenate(out)
    peak = float(np.abs(y).max())
    if peak > 0.99:
        y *= 0.99 / peak
    return y, applied


def main(src, dst):
    src, dst = Path(src), Path(dst)
    part, parts = int(os.environ.get("PART", 0)), int(os.environ.get("PARTS", 1))
    folders = sorted(p.parent for p in src.rglob("text.txt"))[part::parts]
    if part == 0 and (src / "README.txt").exists():
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "README.txt").write_text(
            "ALIGNED copy (team decision, 2026-11-30) of " + src.name + ": in clips the bridge cut into chunks, each chunk's loudness, "
            "spectrum" + (" and pitch" if PITCH else "") + " were nudged toward the clip's own average (<= 4 dB gain, <= 3 dB per band" + (", <= 1 semitone" if PITCH else "; no pitch shift") + "); the "
            "bridge's silences and every break time are unchanged (no join). One-call clips are identical to the original. "
            "Per-clip changes: end of each text.txt.\n\n" + (src / "README.txt").read_text())
    n = 0
    for f in folders:
        d = dst / f.relative_to(src)
        d.mkdir(parents=True, exist_ok=True)
        t = (f / "text.txt").read_text().split("\n" + TAG)[0].rstrip("\n")
        tx = texts_of(t)
        lines = ["", f"{TAG} (loudness / spectrum{' / pitch' if PITCH else ''} per chunk; silences untouched) ==="]
        for w in sorted(f.glob("*.wav")):
            if "enrollment" in w.name:
                shutil.copy2(w, d / w.name)
                continue
            key = "raw" if "raw_text" in w.name else "norm"
            x, sr = sf.read(str(w), dtype="float32")
            y, applied = align_clip(x, sr, tx.get(key, ""))
            if applied is None:
                shutil.copy2(w, d / w.name)
                continue
            sf.write(d / w.name, y, sr)
            n += 1
            lines.append(f"  {w.name}: " + "; ".join(
                f"chunk {i + 1}: " + ", ".join(f"{k} {v:+g}" for k, v in a.items()) for i, a in enumerate(applied)))
        (d / "text.txt").write_text(t + "\n" + "\n".join(lines) + "\n")
    print(f"part {part}/{parts}: {len(folders)} folders, {n} clips aligned")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
