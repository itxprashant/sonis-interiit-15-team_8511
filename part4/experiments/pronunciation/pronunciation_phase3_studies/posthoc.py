#!/usr/bin/env python3
"""POST-HOC (not pre-registered; written 2026-11-28 after studies.py results were seen).

Question: 3a chose the ear at recipe R0 (worst 10%, min 3). 3b then found the single worst sound (worst/min1) wins
dev for every main ear. Does the ear ranking change when every ear uses worst/min1?
Paired difference vs IndicConformer, same audio, cluster bootstrap (1000, seed 0) exactly as in studies.py.

Caveat printed with the result: D2 and T2 audio is MMS-TTS. The Tamil MMS-1b ear is from the same model family,
so a gain on spoken errors there may partly be a same-family match rather than better hearing.
  .venv/bin/python posthoc.py  -> results/posthoc.txt
"""
from studies import EARS, NAME, OUT, Clustered, clip_scores, load_ear, manifests

REC = [("worst", 0.0, 1), ("10%", 0.10, 3)]
SETS = [("D1", "all", "k1"), ("D2", "all", "k1"), ("T1", "fleurs", "k1"), ("T1", "human", "k1"),
        ("T2", "all", "k1"), ("T2", "all", "k3")]
lines = [__doc__.strip(), ""]
M = manifests()
for lang in ("Hindi", "Tamil"):
    ears = {e: load_ear(e, lang) for e in EARS[lang]}
    tabs = {}
    for st in ("D1", "D2", "T1", "T2"):
        man = M[st][M[st].language == lang][["clip_id", "src", "cluster", "var", "sub", "edit_types"]]
        for ear, E in ears.items():
            for nm, fr, mn in REC:
                sc, _ = clip_scores(E, st, fr, mn)
                man = man.assign(**{f"{ear}|{nm}": man.clip_id.map(sc)})
        for sub in man["sub"].unique():
            tabs[(st, sub)] = Clustered(man[man["sub"] == sub])
    lines.append(f"== {lang}: one-error AUC per ear, recipe worst/min1 (R0 in brackets) ==")
    lines.append(f"  {'ear':18}" + "".join(f"{s + ' ' + sub[:3] + ' ' + k:>18}" for s, sub, k in SETS))
    for ear in ears:
        lines.append(f"  {NAME[ear]:18}" + "".join(
            f"{tabs[(s, sub)].measure(f'{ear}|worst', k):>10.3f} ({tabs[(s, sub)].measure(f'{ear}|10%', k):.3f})"
            for s, sub, k in SETS))
    lines.append(f"  Paired difference vs IndicConformer at worst/min1, 95% CI:")
    for ear in ears:
        if ear == "ic":
            continue
        parts = []
        for s, sub, k in SETS:
            pt, lo, hi = tabs[(s, sub)].ci(f"{ear}|worst", k, other="ic|worst")
            parts.append(f"{s} {sub[:3]} {k}: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        lines.append(f"  {NAME[ear]:18} " + ";  ".join(parts))
    lines.append("")
lines.append("Caveat: D2/T2 are MMS-TTS audio; for Tamil the MMS-1b ear shares the model family (possible advantage).")
(OUT / "posthoc.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
