"""Audit frontend/data/short_forms.tsv on the Gemma-labelled real rows: per row, how often it expands a PLAIN token
of its language, how often the same spelling has another tag or language, and sample contexts to judge by hand.
python -m frontend.experiments.rule_audit.short_forms_audit"""
from __future__ import annotations

import collections
import gzip
import json
import random

from frontend.common import short_forms as S
from shared.paths import GEMMA_TRAIN, OUTPUTS

OUT = OUTPUTS / "rule_audit" / "short_forms"


def key_of(tok, lang):
    exact, family = S.load()
    low = S._split(tok)[1].lower()
    for k in (low, low.rstrip(".")):
        if (k, lang) in exact:
            return k
    for rx, la, *_ in family:
        if la == lang and rx.match(low.rstrip(".")):
            return "re:" + rx.pattern
    return None


def main(samples: int = 6):
    rng = random.Random(4)
    fired, held = collections.Counter(), collections.Counter()
    other = collections.defaultdict(collections.Counter)
    ex, seen = collections.defaultdict(list), collections.Counter()
    exact, _ = S.load()
    spell = {k for k, _ in exact}
    with gzip.open(GEMMA_TRAIN, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["source"].startswith("claude_synth"):
                continue
            t, g, la = r["tokens"], r["tags"], r["langs"]
            for i in range(len(t)):
                k = key_of(t[i], la[i])
                if k is None:
                    low = S._split(t[i])[1].lower().rstrip(".")
                    if low in spell or low + "." in spell:
                        other[low][f"lang {la[i]}"] += 1
                    continue
                if g[i] != "PLAIN":
                    other[k.rstrip(".")][g[i]] += 1
                    continue
                e = S.expand(t, i, la[i])
                if e is None:
                    held[(k, la[i])] += 1
                    continue
                kk = (k, la[i]); fired[kk] += 1; seen[kk] += 1
                c = f"{r['source']} | " + " ".join(t[max(0, i - 5):i]) + f" [[{t[i]} → {e}]] " + " ".join(t[i + 1:i + 5])
                if len(ex[kk]) < samples: ex[kk].append(c)
                elif rng.random() < samples / seen[kk]: ex[kk][rng.randrange(samples)] = c
    OUT.mkdir(parents=True, exist_ok=True)
    L = ["# Short-form audit (real rows, Gemma tags/langs)", "",
         "fires = PLAIN tokens of the row's language it expands · held = cue_or_num rows whose context failed (kept as written)",
         "· elsewhere = same spelling with another tag or language (not expanded).", "",
         "| short | lang | fires | held | elsewhere |", "|---|---|---|---|---|"]
    keys = sorted(set(fired) | set(held), key=lambda k: -(fired[k] + held[k]))
    for k in keys:
        o = ", ".join(f"{a} {b}" for a, b in other[k[0].rstrip(".")].most_common(3))
        L.append(f"| {k[0]} | {k[1]} | {fired[k]} | {held[k]} | {o} |")
    never = sorted({(s, l) for s, l in exact} - {k for k in keys})
    L += ["", f"Rows never seen as PLAIN in the real data ({len(never)}): " + ", ".join(f"{s}/{l}" for s, l in never), "",
          "## Samples"]
    for k in sorted(fired, key=lambda x: -fired[x]):
        L.append(f"\n### {k[0]} ({k[1]}) ×{fired[k]}")
        L += [f"- {e}" for e in ex[k]]
    (OUT / "audit.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:7 + len(keys) + 3]))
    print("total expansions:", sum(fired.values()))


if __name__ == "__main__":
    main()
