"""Mine acronym-vs-word statistics from the tagging pool and the 425-row token gold.

For every all-caps token (2-6 letters) we count how often it occurs in caps and how often its lowercase form occurs:
``OTP`` 584 caps / 6 lower is an acronym; ``HAI`` 113 / 4533 is a shouted word. The ratio is a feature for the tagger
(LETTERS vs PLAIN) and the prior for the reading scorer. Output (tracked, small): acronym_stats.tsv.

    python frontend/data/build_acronym_stats.py           # needs dataset_generation/data/tagging_pool/
"""
from __future__ import annotations

import collections
import json
import re

from shared.paths import FRONTEND_DATA, TAGGING_POOL, TOKEN_GOLD

OUT = FRONTEND_DATA / "acronym_stats.tsv"
MIN_CAPS = 3


def main() -> None:
    caps, low = collections.Counter(), collections.Counter()
    src = collections.defaultdict(collections.Counter)
    n = 0
    with open(TAGGING_POOL / "pool.jsonl", encoding="utf-8") as handle:
        for line in handle:
            r = json.loads(line)
            n += 1
            for w in re.findall(r"[A-Za-z]+", r.get("text", "")):
                if re.fullmatch(r"[A-Z]{2,6}", w):
                    caps[w] += 1
                    src[w][r.get("source", "?")] += 1
                elif w.islower():
                    low[w] += 1
    gold_letters = collections.Counter()
    with open(TOKEN_GOLD / "gold" / "eval_set.jsonl", encoding="utf-8") as handle:
        for line in handle:
            it = json.loads(line)
            for t, lab in zip(it["tokens"], it["gold"]):
                if lab == "LETTERS":
                    gold_letters[t.strip(".").upper()] += 1
    rows = []
    for w, c in caps.items():
        if c < MIN_CAPS and w not in gold_letters:
            continue
        lo = low.get(w.lower(), 0)
        rows.append((w, c, lo, round(c / (c + lo), 3), gold_letters.get(w, 0), "|".join(s for s, _ in src[w].most_common(2))))
    rows.sort(key=lambda r: (-r[1], r[0]))
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(f"# token\tcaps\tlower\tcaps_ratio\tgold_letters\ttop_sources   (from {n} pool rows)\n")
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")
    print(f"wrote {OUT} ({len(rows)} tokens from {n} rows)")


if __name__ == "__main__":
    main()
