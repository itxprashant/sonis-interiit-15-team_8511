"""Merge pulled answer runs into one folder per model: outputs/questionnaire/answers/<model>/answers.jsonl.

    python -m eval.experiments.questionnaire.merge a1_qwen4b a2_qwen4b ...
"""
from __future__ import annotations

import json
import sys

from shared.paths import OUTPUTS


def main(runs):
    base = OUTPUTS / "questionnaire"
    merged = {}
    for run in runs:
        for d in (base / "runs" / run / "out").iterdir():
            f = d / "answers.jsonl"
            if f.exists():
                rows = merged.setdefault(d.name, {})
                with open(f, encoding="utf-8") as _fh:
                    for line in _fh:
                        x = json.loads(line)
                        rows[x["key"]] = x
    for model, rows in merged.items():
        out = base / "answers" / model
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "answers.jsonl", "w", encoding="utf-8") as f:
            for x in rows.values():
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(model, len(rows))


if __name__ == "__main__":
    main(sys.argv[1:])
