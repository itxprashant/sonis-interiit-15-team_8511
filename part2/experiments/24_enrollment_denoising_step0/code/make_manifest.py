"""Item manifest + shards for the denoised-enrollment pipeline. Reads the project's eval items READ-ONLY
(outputs/v4b/items.json + outputs/dev24/items.json = 1,200 items from 36 enrollees) and writes work/shards/*.json.

    python make_manifest.py [n_shards=6] [--items-json local_copy.json]

Every item gets `enroll_clean` = denoise_enroll/enroll_clean/<enrollment file name> (written by stage0_denoise_enroll.py).
Shards keep every (enrollee, target language) pair together, so its donor is converted by Seed-VC only once; the split is
deterministic (seed 0). work/shards/pilot.json = 8 items (2 per target language) for a quick check. Only the standard library
is used, so it runs on a login node.
"""
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

DE = Path(os.environ.get("DE", Path(__file__).resolve().parent))
P2C = Path(os.environ.get("P2C", "${P2_WORK_DIR}"))   # read only


def load_items(items_json=None):
    if items_json:                                        # offline copy: {"items": [... with "evalset"]}
        return json.loads(Path(items_json).read_text(encoding="utf-8"))["items"]
    items = []
    for name in ("v4b", "dev24"):
        for it in json.loads((P2C / "outputs" / name / "items.json").read_text(encoding="utf-8")):
            it["evalset"] = name
            items.append(it)
    return items


def main(argv):
    items_json = argv[argv.index("--items-json") + 1] if "--items-json" in argv else None
    pos = [a for a in argv if not a.startswith("--") and a != items_json]
    n = int(pos[0]) if pos else 6
    d = load_items(items_json)
    assert len({it["key"] for it in d}) == len(d), "item keys collide across eval sets"
    for it in d:
        it["enroll_clean"] = str(DE / "enroll_clean" / Path(it["enroll"]).name)
    rng = random.Random(0)
    rng.shuffle(d)
    out = DE / "work" / "shards"
    out.mkdir(parents=True, exist_ok=True)
    pilot = []
    for tgt in ("hi", "ta", "en", "bho"):                 # 2 items per target language, different enrollees
        seen = set()
        for it in d:
            if it["tgt"] == tgt and it["speaker"] not in seen and len(seen) < 2:
                seen.add(it["speaker"])
                pilot.append(it)
    (out / "pilot.json").write_text(json.dumps(pilot, ensure_ascii=False, indent=1), encoding="utf-8")
    groups = {}
    for it in d:                                          # an (enrollee, language) pair stays in ONE shard
        groups.setdefault((it["speaker"], it["tgt"]), []).append(it)
    shards = [[] for _ in range(n)]
    for g in sorted(groups.values(), key=lambda g: -len(g)):
        min(shards, key=len).extend(g)
    for k, sh in enumerate(shards):
        rng.shuffle(sh)
        (out / f"shard_{k}.json").write_text(json.dumps(sh, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"shard_{k}: {len(sh)} items; tgt {dict(Counter(i['tgt'] for i in sh))}; enrollees "
              f"{len({i['speaker'] for i in sh})}")
    assert sum(map(len, shards)) == len(d)
    uniq = sorted({it["enroll"] for it in d})
    (DE / "work" / "enroll_paths.txt").write_text("\n".join(uniq) + "\n", encoding="utf-8")
    print(f"{len(d)} items, {len(uniq)} distinct enrollment files -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
