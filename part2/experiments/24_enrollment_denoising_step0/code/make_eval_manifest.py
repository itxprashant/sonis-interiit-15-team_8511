"""Evaluation shards for the FINAL pipeline (team decision, 2026-11-30 23:10: step-0 denoising + joined prompt): the v4b evaluation set
(outputs/v4b/items.json, 720 items, 36 enrollees) with enroll_clean = stage0_denoise/enroll_clean/<file>; every
(enrollee, target language) pair in one shard.   python stage0_denoise/make_eval_manifest.py [n=24] -> work/shards/evalJD_<k>.json"""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

DE = Path(os.environ.get("DE", Path(__file__).resolve().parent))
P2C = DE.parent


def main(n):
    its = json.loads((P2C / "outputs/v4b/items.json").read_text())
    pairs = defaultdict(list)
    for it in its:
        it = dict(it, evalset="v4b", enroll_clean=str(DE / "enroll_clean" / Path(it["enroll"]).name))
        assert Path(it["enroll_clean"]).exists(), it["enroll_clean"]
        pairs[(it["speaker"], it["tgt"])].append(it)
    shards = [[] for _ in range(n)]
    for grp in sorted(pairs.values(), key=len, reverse=True):
        min(shards, key=len).extend(grp)
    out = DE / "work" / "shards"
    out.mkdir(parents=True, exist_ok=True)
    for k, s in enumerate(shards):
        (out / f"evalJD_{k}.json").write_text(json.dumps(s, ensure_ascii=False, indent=1))
    print(f"{len(its)} v4b items, {len(pairs)} pairs -> {n} shards of {min(map(len, shards))}-{max(map(len, shards))}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 24)
