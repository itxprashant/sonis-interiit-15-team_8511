"""Hard distillation data: the train rows' meaning replaced by the teacher's top meaning (README "Added 1 Dec ~05:30").

    python -m frontend.experiments.short_sense_pair.relabel --teacher <scores_llm_train.jsonl> --data <contraction.jsonl> ...

Writes ``<name>_t.jsonl`` beside each data file: every train row the teacher scored gets ``sense`` = the teacher's top
meaning and ``sense_written`` = the meaning whose word was contracted; val rows are left as they are (choice by gold).
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--data", required=True, nargs="+")
    a = ap.parse_args()
    best: dict[str, tuple[float, str]] = {}
    for line in Path(a.teacher).open(encoding="utf-8"):
        r = json.loads(line)
        if r["id"] not in best or r["score"] > best[r["id"]][0]:
            best[r["id"]] = (r["score"], r["sense"])
    for p in map(Path, a.data):
        out = p.with_name(p.stem + "_t.jsonl")
        n = collections.Counter()
        with out.open("w", encoding="utf-8") as fh:
            for line in p.open(encoding="utf-8"):
                r = json.loads(line)
                if r["split"] == "train" and r["id"] in best:
                    r["sense_written"] = r["sense"]
                    r["sense"] = best[r["id"]][1]
                    n["changed" if r["sense"] != r["sense_written"] else "kept"] += 1
                else:
                    n[r["split"] + " as written"] += 1
                fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        print(out, dict(n))


if __name__ == "__main__":
    main()
