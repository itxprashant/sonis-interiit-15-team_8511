"""Add pulled answer runs to the answer folders without dropping anything already there (``merge.py`` rebuilds a
model's file from the runs it is given; this only adds or updates keys).

    python -m eval.experiments.questionnaire.langgen.merge_in lg1_sarvam lg1_gemma4_e4b lg1or_gemma4_31b ...
"""
from __future__ import annotations

import json
import sys

from shared.paths import OUTPUTS


def main(runs):
    base = OUTPUTS / "questionnaire"
    for run in runs:
        for d in sorted((base / "runs" / run / "out").iterdir()):
            f = d / "answers.jsonl"
            if not f.exists():
                continue
            out = base / "answers" / d.name / "answers.jsonl"
            out.parent.mkdir(parents=True, exist_ok=True)
            rows = {}
            if out.exists():
                with open(out, encoding="utf-8") as _fh:
                    for line in _fh:
                        x = json.loads(line)
                        rows[x["key"]] = x
            before = len(rows)
            new = 0
            with open(f, encoding="utf-8") as _fh:
                for line in _fh:
                    x = json.loads(line)
                    new += x["key"] not in rows
                    rows[x["key"]] = x
            tmp = out.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                for x in rows.values():
                    fh.write(json.dumps(x, ensure_ascii=False) + "\n")
            tmp.replace(out)
            print(f"{run} -> {d.name}: {before} + {new} new = {len(rows)}")


if __name__ == "__main__":
    main(sys.argv[1:])
