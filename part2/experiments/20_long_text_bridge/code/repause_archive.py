"""Break silence 0.30 / 0.50 s -> 0.15 s (team decision, 2026-11-30 14:30): archive every generated clip whose text the bridge
cuts into more than one chunk (only those change; one-call clips are identical), so the generators redo exactly them.
Moves (never deletes) into an '__pause030' archive next to each folder; also the current final's test-set score parts
and the two listening folders. CPU.

    python train/long/repause_archive.py
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common import ROOT, safe  # noqa: E402
import os  # noqa: E402

import soundfile as sf  # noqa: E402

from train.pilots.longform import MAX_W, split_text  # noqa: E402

# TAG=pause030: first pass (0.50/0.30 -> anything). TAG=pause015all: second pass after the flat-0.15 s mistake: move
# only clips whose new split has a break that is not 0.15 s (full stop / between words), plus files a stopped job left
# unreadable or empty; comma-only clips made in between are already right.
TAG = os.environ.get("ARCH_TAG", "pause030")

FINAL = "P_G_beta075_g_lf"
GL = ROOT / "outputs" / "gold_listen"
TS = ROOT / "outputs" / "testsets"
RES = ROOT / "results" / "testsets"
LISTEN_ROOT = ROOT.parent


def chunked(text):
    ch = split_text(text, MAX_W)
    if TAG == "pause015all":
        return any(p not in (0.0, 0.15) for _, p in ch)
    return len(ch) > 1


def broken(path):
    try:
        return path.suffix == ".wav" and path.exists() and sf.info(str(path)).frames == 0
    except Exception:
        return True


def move(src, dst_dir):
    if src.exists():
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst_dir / src.name))
        return 1
    return 0


def main():
    its = json.loads((GL / "items.json").read_text())
    n = 0
    g = GL / "gen_dev24_lf"                                   # combined listening folder (raw + normalised)
    for it in its:
        for v in ("raw", "norm"):
            if chunked(it[v]) or broken(g / f"{safe(it['key'])}__{v}.wav"):
                for ext in (".wav", ".chunks.json"):
                    n += move(g / f"{safe(it['key'])}__{v}{ext}", GL / f"gen_dev24_lf__{TAG}")
    print(f"gen_dev24_lf: {n} files archived")
    by = {safe(it["key"]): it for it in its}                  # comparison clips (normalised only), every system
    for g in sorted(GL.glob("gen_dev24_lf__*")):
        if "__pause" in g.name:          # an archive folder, never a source
            continue
        n = 0
        for w in list(g.glob("*__norm.wav")):
            it = by.get(w.name[:-len("__norm.wav")])
            if it is not None and (chunked(it["norm"]) or broken(w)):
                n += move(w, g.with_name(g.name + "__" + TAG))
                n += move(w.with_name(w.name[:-len(".wav")] + ".chunks.json"), g.with_name(g.name + "__" + TAG))
        print(f"{g.name}: {n} files archived")
    for t in ("gold", "handwritten", "hard", "long_en_bho"):  # test sets, current final
        d = TS / t / FINAL
        n = 0
        for it in json.loads((TS / f"items_{t}.json").read_text()):
            if chunked(it["text"]) or broken(d / f"{safe(it['key'])}.wav"):
                n += move(d / f"{safe(it['key'])}.wav", TS / f"archive_{TAG}" / t / FINAL)
        print(f"testsets {t}: {n} clips archived")
    for sub in ("parts", "parts_itr"):
        n = sum(move(f, RES / f"parts_archive_{TAG}" / sub) for f in list((RES / sub).glob(f"*__{FINAL}__*.csv")))
        print(f"results/testsets/{sub}: {n} {FINAL} parts archived")
    for name, arch in (("part2_3_combined_listen", f"part2_3_combined_listen_archive/v2_{TAG}"),
                       ("part2_3_round3_listen_interim_25k", f"part2_3_round3_listen_archive/interim_25k_{TAG}")):
        src, dst = LISTEN_ROOT / name, LISTEN_ROOT / arch
        if src.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            print(f"{name} -> {arch}")


if __name__ == "__main__":
    main()
