"""Round-3 final checkpoints vs the current final model PER LANGUAGE PAIR (team decision, 2026-11-30 22:25: "we can keep different
weights for different input and output languages"). CPU.

Data: results/eval_v4b/details_<system>.csv (v4b, 720 items = 36 enrollees x 4 target languages; 60 items per
(enrollment language, target language) pair, 180 per target language). Reference = P_G_beta075_g (current final).
Measures: sim (WavLM-SV to the enrollment, PS metric), cer (Whisper-large-v3, PS normalisation), cer_main (per-language
main ASR; bho = indic-transcribe-core), utmos, p4_naturalness / p4_pronunciation / p4_speaker_similarity (hi / ta only).
Paired difference candidate - reference over the same items, 95 % bootstrap CI (2,000 resamples of items, seed 0).
Rule fixed before looking (2026-11-30 21:35): a candidate qualifies for a cell if it is significantly better on at least
one main measure (sim, cer, p4_naturalness, p4_pronunciation, bho cer_main) and significantly worse on none of them.

    python train/long/r3_per_pair.py   -> results/round3/per_pair.csv, per_target.csv, PER_PAIR.md
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "eval_v4b"
OUT = ROOT / "results" / (os.environ.get("PP_OUT") or "round3")
REF = os.environ.get("PP_REF") or "P_G_beta075_g"
CANDS = os.environ["PP_CANDS"].split(",") if os.environ.get("PP_CANDS") else ["R3_c1_conv_55k", "R3_c2_conv_long_50k", "R3_c3_strong_long_50k", "R3_c4_orig_long_55k",
         "R3_c5_conv_long_base_50k", "R3_c6_conv_long_nogop_55k"]
NICE = {REF: "current final", "R3_c1_conv_55k": "c1 conversational 55k", "R3_c2_conv_long_50k": "c2 conv+long 50k",
        "R3_c3_strong_long_50k": "c3 strong-conv+long 50k", "R3_c4_orig_long_55k": "c4 original-mix+long 55k",
        "R3_c5_conv_long_base_50k": "c5 conv+long from base 50k", "R3_c6_conv_long_nogop_55k": "c6 conv+long no-GOP 55k",
        "P_JD_lf": "denoise + joined prompt (old weights)", "P_JD3_lf": "FINAL: denoise + joined prompt + c3 50k"}
MEAS = ["sim", "cer", "cer_main", "utmos", "p4_naturalness", "p4_pronunciation", "p4_speaker_similarity"]
HIGHER = {"sim": True, "cer": False, "cer_main": False, "utmos": True, "p4_naturalness": True, "p4_pronunciation": True,
          "p4_speaker_similarity": True}
MAIN = ["sim", "cer", "p4_naturalness", "p4_pronunciation"]
rng = np.random.default_rng(0)


def boot(d, n=2000):
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 5:
        return np.nan, np.nan, np.nan, len(d)
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), len(d)


def table(groups):
    ref = pd.read_csv(RES / f"details_{REF}.csv").set_index("key")
    rows = []
    for c in CANDS:
        cd = pd.read_csv(RES / f"details_{c}.csv").set_index("key")
        j = ref.join(cd, lsuffix="_r", rsuffix="_c", how="inner")
        for g, sub in j.groupby([f"{x}_r" for x in groups]):
            g = g if isinstance(g, tuple) else (g,)
            row = {"candidate": c, **{x: v for x, v in zip(groups, g)}, "n": len(sub)}
            better = worse = 0
            for m in MEAS:
                if f"{m}_r" not in sub or sub[f"{m}_r"].isna().all() or sub[f"{m}_c"].isna().all():
                    continue
                mu, lo, hi, n = boot(sub[f"{m}_c"] - sub[f"{m}_r"])
                if not np.isfinite(mu):
                    continue
                good = (lo > 0) if HIGHER[m] else (hi < 0)
                bad = (hi < 0) if HIGHER[m] else (lo > 0)
                row[f"{m}_ref"] = sub[f"{m}_r"].mean()
                row[f"{m}_d"], row[f"{m}_lo"], row[f"{m}_hi"] = mu, lo, hi
                row[f"{m}_sig"] = "better" if good else ("worse" if bad else "")
                is_main = m in MAIN or (m == "cer_main" and g[-1] == "bho")
                if is_main:
                    better += good
                    worse += bad
            row["main_better"], row["main_worse"] = better, worse
            row["qualifies"] = better > 0 and worse == 0
            rows.append(row)
    return pd.DataFrame(rows)


def md(df, groups, title):
    out = [f"## {title}", ""]
    for g, sub in df.groupby(groups):
        g = g if isinstance(g, tuple) else (g,)
        out.append(f"### {' -> '.join(map(str, g))} (n = {int(sub.n.iloc[0])} items)")
        out.append("")
        out.append("| candidate | WavLM-SV | Whisper CER | main-ASR CER | UTMOS | P4 natural | P4 pron | P4 speaker | qualifies |")
        out.append("|---|---|---|---|---|---|---|---|---|")
        r0 = sub.iloc[0]
        out.append("| current final (value) | " + " | ".join(
            f"{r0.get(f'{m}_ref'):.3f}" if pd.notna(r0.get(f"{m}_ref")) else "-" for m in MEAS) + " | |")
        for _, r in sub.iterrows():
            cells = []
            for m in MEAS:
                if pd.isna(r.get(f"{m}_d")):
                    cells.append("-")
                    continue
                s = r[f"{m}_sig"]
                cells.append(f"{r[f'{m}_d']:+.3f}" + (" **better**" if s == "better" else (" *worse*" if s == "worse" else "")))
            out.append(f"| {NICE[r.candidate]} | " + " | ".join(cells) + f" | {'YES' if r.qualifies else ''} |")
        out.append("")
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pp, pt = table(["src", "tgt"]), table(["tgt"])
    pp.to_csv(OUT / "per_pair.csv", index=False)
    pt.to_csv(OUT / "per_target.csv", index=False)
    lines = ["# Round-3 final checkpoints vs the current final model, per language", "",
             "v4b 720 items; differences = candidate - current final on the same items, 95 % bootstrap CI over items; "
             "**better** / *worse* = CI excludes 0 (CER: lower is better). Predicted measures only, no listening test. "
             "qualifies = significantly better on >= 1 main measure (WavLM-SV, Whisper CER, P4 naturalness, P4 pronunciation; "
             "bho: also main-ASR CER) and significantly worse on none. Many cells x candidates are tested: expect about one "
             "false 'better' per 20 tests per measure.", ""]
    lines += md(pt, ["tgt"], "Per target (output) language")
    lines += md(pp, ["src", "tgt"], "Per (enrollment language, target language) pair")
    q = pp[pp.qualifies]
    lines += ["## Cells where a candidate qualifies", ""]
    lines += [f"- {r.src} -> {r.tgt}: {NICE[r.candidate]} (better on {r.main_better} main measure(s))" for _, r in q.iterrows()] or ["- none"]
    qt = pt[pt.qualifies]
    lines += ["", "Per target language:"] + ([f"- {r.tgt}: {NICE[r.candidate]}" for _, r in qt.iterrows()] or ["- none"])
    (OUT / "PER_PAIR.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-(len(q) + len(qt) + 6):]))


if __name__ == "__main__":
    main()
