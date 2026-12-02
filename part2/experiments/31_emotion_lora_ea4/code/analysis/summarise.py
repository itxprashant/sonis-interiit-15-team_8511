"""Summary tables from results/per_clip.csv: per system x generator, the 54 emotional and 18 neutral-tag pairs; paired
bootstrap over pairs (1,000 replicates, seed 0, percentile 95 % CI) for each system minus zero-shot OmniVoice on the same
pairs, and a_gop minus c3 for the same delta and mode.  python summarise.py per_clip.csv"""
import csv, sys
from collections import defaultdict
import numpy as np

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
by = defaultdict(dict)
for r in rows:
    by[(r["system"], r["generator"])][r["key"]] = r


def val(r, m):
    if m == "judge_requested":
        return float(r[f"judge_{r['emotion']}"])
    if m == "e2v_requested":
        return float(r[f"e2v_{r['emotion']}"])
    if m == "e2v_hit":
        return float(r["e2v_top"] == r["emotion"])
    return float(r[m])


MEAS = ("wavlm_sv", "ecapa", "cer", "judge_requested", "e2v_requested", "e2v_hit")


def boot(diff, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), (n, len(diff)))
    m = diff[idx].mean(1)
    return diff.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


print("| system | generator | rows | n | WavLM-SV | ECAPA | CER | judge, requested emotion | emotion2vec+, requested emotion | emotion2vec+ top = requested |")
print("|---|---|---|---|---|---|---|---|---|---|")
for (s, g), d in sorted(by.items(), key=lambda x: (x[0][1] != "zero_shot", x[0])):
    for part, keep in (("emotional", lambda r: r["emotion"] != "neutral"), ("neutral tag", lambda r: r["emotion"] == "neutral")):
        rr = [r for r in d.values() if keep(r)]
        cells = []
        for m in MEAS:
            if part == "neutral tag" and m in ("judge_requested", "e2v_requested", "e2v_hit"):
                cells.append("-")
                continue
            cells.append(f"{np.mean([val(r, m) for r in rr]):.3f}")
        print(f"| {s} | {g} | {part} | {len(rr)} | " + " | ".join(cells) + " |")
print()
base = by[("plain_omnivoice", "zero_shot")]
print("Paired differences on the 54 emotional pairs, mean [95 % CI]:")
print("| comparison | " + " | ".join(MEAS) + " |")
print("|---|" + "---|" * len(MEAS))
for (s, g), d in sorted(by.items()):
    if g == "zero_shot":
        continue
    keys = sorted(k for k in d if d[k]["emotion"] != "neutral" and k in base)
    cells = []
    for m in MEAS:
        mean, lo, hi = boot(np.array([val(d[k], m) - val(base[k], m) for k in keys]))
        cells.append(f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"| {s} on {g} - zero-shot | " + " | ".join(cells) + " |")
print()
print("Paired differences on the 18 neutral-tag pairs (system read with the neutral tag minus zero-shot), mean [95 % CI]:")
print("| comparison | wavlm_sv | ecapa | cer |")
print("|---|---|---|---|")
for (s, g), d in sorted(by.items()):
    if g == "zero_shot" or s[-2:] in ("g1", "g2"):           # guidance does not change a neutral-tag reading
        continue
    keys = sorted(k for k in d if d[k]["emotion"] == "neutral" and k in base)
    cells = []
    for m in ("wavlm_sv", "ecapa", "cer"):
        mean, lo, hi = boot(np.array([val(d[k], m) - val(base[k], m) for k in keys]))
        cells.append(f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"| {s} on {g} - zero-shot (n={len(keys)}) | " + " | ".join(cells) + " |")
print()
print("Per language, the 18 emotional pairs of each target language: judge / emotion2vec+ top = requested:")
print("| system | generator | en | hi | ta |")
print("|---|---|---|---|---|")
for (s, g), d in sorted(by.items(), key=lambda x: (x[0][1] != "zero_shot", x[0])):
    if s[-2:] in ("g1", "g2"):
        continue
    cells = []
    for lang in ("en", "hi", "ta"):
        rr = [r for r in d.values() if r["emotion"] != "neutral" and r["lang"] == lang]
        cells.append(f"{np.mean([val(r, 'judge_requested') for r in rr]):.3f} / {np.mean([val(r, 'e2v_hit') for r in rr]):.2f}")
    print(f"| {s} | {g} | " + " | ".join(cells) + " |")
print()
print("Same delta and mode on the shipped generator (a_gop) minus on c3, mean [95 % CI]:")
print("| comparison | " + " | ".join(MEAS) + " |")
print("|---|" + "---|" * len(MEAS))
for s in sorted({s for s, g in by if g == "a_gop"}):
    if (s, "c3") not in by:
        continue
    a, c = by[(s, "a_gop")], by[(s, "c3")]
    for part, keep in (("emotional", lambda e: e != "neutral"), ("neutral tag", lambda e: e == "neutral")):
        keys = sorted(k for k in a if keep(a[k]["emotion"]) and k in c)
        cells = []
        for m in MEAS:
            if part == "neutral tag" and m in ("judge_requested", "e2v_requested", "e2v_hit"):
                cells.append("-")
                continue
            mean, lo, hi = boot(np.array([val(a[k], m) - val(c[k], m) for k in keys]))
            cells.append(f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print(f"| {s}: a_gop - c3 ({part}, n={len(keys)}) | " + " | ".join(cells) + " |")
