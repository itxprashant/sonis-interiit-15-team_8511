"""C5 rows (cells.C5_CELLS) after reconcile + the spoken-as pass: keep a row only when every listed Indian word (cells.C5_HI / C5_TA)
came out native and every English contrast word (C5_EN, single words) that is PLAIN came out en.

    python -m dataset_generation.data.final_v7.c5_filter IN.jsonl [IN2.jsonl ...] --out OUT.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import sys

from dataset_generation.data.final_v7 import cells as C

NATIVE = {"hi-en": "hi", "ta-en": "ta"}


def check(row):
    """-> None (keep) or why"""
    nat = NATIVE.get(row.get("pair"))
    if nat is None: return "pair"
    ind = {C.norm(w) for w in (C.C5_HI if nat == "hi" else C.C5_TA)}
    eng = {C.norm(w) for w in C.C5_EN if " " not in w}
    seen = False
    for t, tag, lang in zip(row["tokens"], row["tags"], row["langs"]):
        n = C.norm(t)
        if n in ind:
            seen = True
            if lang != nat: return "indian_word_not_native"
        elif n in eng and tag == "PLAIN" and lang != "en":
            return "english_word_not_en"
    return None if seen else "no_listed_word"


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("inputs", nargs="+"); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cnt, kept = collections.Counter(), []
    for f in a.inputs:
        for line in open(f, encoding="utf-8"):
            if not line.strip(): continue
            r = json.loads(line); why = check(r)
            cnt[why or "kept"] += 1
            if why is None: kept.append(r)
    with open(a.out, "w", encoding="utf-8") as fo:
        for r in kept: fo.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps(dict(cnt)), file=sys.stderr)


if __name__ == "__main__":
    main()
