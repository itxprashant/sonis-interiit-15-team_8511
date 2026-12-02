"""Smooth-join (no level / timbre / pitch blending) every output clip of listening sentence folders (team decision, 2026-11-30).

    python train/long/join_folder.py <sentence folder> [...]   -> <folder>/join/<same file name>

Each clip is split at its bridge breaks (train/long/bridge_join.locate) and re-joined with train/pilots/join.join_chunks
(model padding trimmed, 10 ms fades, room tone in the pause; pause = the bridge's value). Text = the folder's normalised
text (text.txt). Clips whose text is one call (no break) are copied unchanged.
"""
import shutil
import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from train.long.bridge_join import locate  # noqa: E402
from train.long.mark_breaks import texts_of  # noqa: E402
from train.pilots.join import join_chunks  # noqa: E402
from train.pilots.longform import MAX_W, split_text  # noqa: E402


def main(folders):
    for f in map(Path, folders):
        text = texts_of((f / "text.txt").read_text())["norm"]
        ch = split_text(text, MAX_W)
        (f / "join").mkdir(exist_ok=True)
        for w in sorted(f.glob("*.wav")):
            if "enrollment" in w.name or "raw_text" in w.name:
                continue
            dst = f / "join" / w.name
            if len(ch) == 1:
                shutil.copy2(w, dst)
                continue
            x, sr = sf.read(str(w), dtype="float32")
            br = locate(x, sr, ch)
            if br is None:
                print(f"  {w.name}: breaks not located, skipped")
                continue
            b = [0] + [v for r in br for v in r] + [len(x)]
            y, _ = join_chunks([x[b[2 * i]:b[2 * i + 1]] for i in range(len(ch))], [p for _, p in ch], sr, seed=len(w.name))
            sf.write(dst, y, sr)
            print(f"  {w.name}: {len(ch)} chunks, {len(x) / sr:.1f} s -> {len(y) / sr:.1f} s")
        print(f"{f}: done ({len(ch)} chunks)")


if __name__ == "__main__":
    main(sys.argv[1:])
