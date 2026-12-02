"""Spot check of the romanised spellings: sample word decisions, see if IndicXlit's top 8 contains the written word."""
import glob
import json
import os
import random

from frontend.common.indicxlit import load

random.seed(3); xl = load(os.environ["XLIT_DIR"], "cpu")
for lang in ("hi", "ta"):
    rows = []
    for f in glob.glob(f"sents_{lang}*.jsonl"):
        with open(f, encoding="utf-8") as _fh:
            for i, l in enumerate(_fh):
                if i % 150 == 0: rows.append(json.loads(l))
    random.shuffle(rows); dec = [(r["source"], w, ro) for r in rows[:400] for _, w, ro in random.sample(r["targets"], 1)]
    rom = sorted({ro for _, _, ro in dec}); C = dict(zip(rom, xl.nbest(rom, lang, 8)))
    top1 = sum(C[ro][0][0] == w for _, w, ro in dec); top8 = sum(w in [c for c, _ in C[ro]] for _, w, ro in dec)
    print(f"== {lang}: {len(dec)} sampled decisions; written word is IndicXlit first choice {100*top1/len(dec):.0f}%, in top 8 {100*top8/len(dec):.0f}%")
    bad = [(s, w, ro, C[ro][0][0]) for s, w, ro in dec if w not in [c for c, _ in C[ro]]]
    print("NOT in top 8:", " | ".join(f"{w}←{ro} (xlit {x})" for s, w, ro, x in bad))
    print("three full sentences:")
    for r in rows[:3]:
        t = list(r["tokens"]); m = {i: ro for i, _, ro in r["targets"]}
        print("  ", r["source"], "|", " ".join(t)); print("     →", " ".join(m.get(i, x) for i, x in enumerate(t)))
