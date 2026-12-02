"""Check a gold overlay against the reading-language rules (dataset_generation/data/final_v7/lang_rule.py).

  python -m eval.curation.lang_rule --set test --file DECISIONS.jsonl     # spans whose lang differs from the rule, per kind
"""
from __future__ import annotations

import argparse
import collections

from dataset_generation.data.final_v7.lang_rule import NUMBER, check_rows


def main(argv=None):
    from pathlib import Path

    from eval.curation import labels_v7 as L
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True); ap.add_argument("--file", type=Path)
    ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args(argv)
    rows, _ = L.overlay(a.set, a.file, strict=False)
    total = sum(1 for r in rows for s in r["spans"] if s["leaf"] in NUMBER)
    bad = check_rows(rows)
    print(f"{a.set}: {len(bad)} of {total} number-fact spans differ from the rule", collections.Counter(b[7].split(" ")[0] + ":" + b[6] for b in bad))
    for b in bad[:a.show]: print("  ", b)


if __name__ == "__main__":
    main()
