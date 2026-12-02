"""How are ranges joined by a word labelled in the tagger's training data (gemma_v1, split train)?

    python -m eval.experiments.tagger_error_analysis.train_ranges

Needs ``shared.paths.GEMMA_V1`` (37 MB, gitignored; copy from the cluster ``workdir/member_b/rime-train/out/train/``). A pattern is
number span + ``se | to | से | முதல்`` + number span of a compatible class (the same class, or one side CARDINAL).
"""
from __future__ import annotations

import collections as C
import gzip
import json
import re

from shared.paths import GEMMA_V1

NUMBER = {"MONEY", "RANGE", "MEASURE", "DATETIME", "CARDINAL", "ORDINAL", "FRACTION"}
JOIN = re.compile(r"(?i)^(se|to|से|முதல்)$")
DIGIT = re.compile(r"[\d०-९௦-௯½¼¾]")


def main():
    kinds, to, shapes, rows = C.Counter(), C.Counter(), C.Counter(), 0
    with gzip.open(GEMMA_V1, "rt", encoding="utf-8") as _fh:
        for line in _fh:
            r = json.loads(line)
            if r["split"] != "train": continue
            rows += 1; t, g, l = r["tokens"], r["tags"], r["langs"]
            i = 0
            while i < len(t):                                    # RANGE spans as the trainer cuts them (same tag and language)
                j = i + 1
                while j < len(t) and g[j] == g[i] and l[j] == l[i]: j += 1
                if g[i] == "RANGE":
                    s = t[i:j]
                    shapes["joined by a word" if any(JOIN.match(x.strip(".,")) for x in s) or "லிருந்து" in " ".join(s) else "other (symbol, score, loose)"] += 1
                i = j
            for k in range(1, len(t) - 1):
                w = t[k].strip(".,")
                if not JOIN.match(w): continue
                a = k - 1 if DIGIT.search(t[k - 1]) else (k - 2 if k >= 2 and DIGIT.search(t[k - 2]) and g[k - 1] in NUMBER else None)
                if a is None or not DIGIT.search(t[k + 1]) or g[a] not in NUMBER or g[k + 1] not in NUMBER: continue
                if g[a] != g[k + 1] and "CARDINAL" not in (g[a], g[k + 1]): continue
                kind = ("one RANGE span" if g[a] == g[k] == g[k + 1] == "RANGE" else "two facts with a PLAIN joiner" if g[k] == "PLAIN" and "RANGE" not in (g[a], g[k + 1])
                        else "joiner inside another span" if g[k] not in ("PLAIN", "RANGE") else "partly RANGE")
                kinds[r["pair"], kind] += 1
                if w.lower() == "to": to[r["pair"], l[k]] += 1
    n = sum(kinds.values())
    print(f"train rows {rows}; RANGE spans {sum(shapes.values())}: {dict(shapes)}")
    print(f"word-joined number patterns: {n}")
    for kind in sorted({k[1] for k in kinds}, key=lambda x: -sum(v for k, v in kinds.items() if k[1] == x)):
        v = {p: kinds[p, kind] for p in ("hi-en", "ta-en")}
        print(f"  {kind}: {sum(v.values())} ({100 * sum(v.values()) / n:.1f} %)  hi-en {v['hi-en']}, ta-en {v['ta-en']}")
    print('language label of "to" in these patterns:', {f"{p} {lg}": c for (p, lg), c in sorted(to.items())})


if __name__ == "__main__":
    main()
