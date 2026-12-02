"""Headline table of v4b in the team's format (2026-11-28):
  Hindi, Tamil  -> our Part 4 metrics (naturalness E52, speaker similarity campp_ecapa, pronunciation GOP), each with
                   the MEAN OVER HINDI AND TAMIL (equal weight)
  Bhojpuri, English -> the PS metrics (WavLM-SV cosine, Whisper-large-v3 CER)
plus a secondary table of the other metrics. Means only (the table stage does the bootstrap CIs).

  python train/eval/quick_summary.py [systems...]   -> results/eval_v4b/summary_now.{csv,md}
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

from common import ROOT  # noqa: E402

import os  # noqa: E402
D = ROOT / "results" / f"eval_{os.environ.get('EVALSET', 'v4b')}"
P4 = [("p4_naturalness", "naturalness"), ("p4_speaker_similarity", "speaker sim"), ("p4_pronunciation", "GOP")]
PS = [("sim", "WavLM-SV"), ("cer", "Whisper CER")]
EXTRA = [("cer_main", "CER main ASR"), ("ecapa", "ECAPA"), ("utmos", "UTMOSv2"), ("vlid_bho", "Vaani-LID P(bho)")]
DEFAULT = ["S0_zs", "S1_indictts", "S2_cb_base", "S2b_cb_base_blend", "S3_svc_new", "S10_r1_full", "S8_nov11",
           "S4_rand_rand", "S5_rand_nn", "S6_nn_rand", "S7_nn_nn", "S7j_nn_nn_join", "S9_gop_nn", "VG"]


def m(d, lg, c):
    if c not in d:
        return None
    g = d.loc[d.tgt == lg, c]
    return g.mean() if g.notna().any() else None


def f(x):
    return "—" if x is None or pd.isna(x) else f"{x:.3f}"


def main():
    systems = sys.argv[1:] or DEFAULT
    rows = []
    for s in systems:
        p = D / f"details_{s}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        r = {"system": s}
        for c, _ in P4:
            hi, ta = m(d, "hi", c), m(d, "ta", c)
            r[f"{c}_hi"], r[f"{c}_ta"] = hi, ta
            r[f"{c}_mean_hi_ta"] = (hi + ta) / 2 if hi is not None and ta is not None else None
        for lg in ("bho", "en"):
            for c, _ in PS:
                r[f"{c}_{lg}"] = m(d, lg, c)
        for lg in ("hi", "ta", "bho", "en"):
            for c, _ in EXTRA:
                r[f"{c}_{lg}"] = m(d, lg, c)
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(D / "summary_now.csv", index=False)
    md = ["### Headline: Part 4 metrics on Hindi / Tamil (mean = hi+ta, equal weight); PS metrics on Bhojpuri / English",
          "", "Higher is better except CER. Predicted metrics only; no human listening test.", "",
          "| system | " + " | ".join(f"{n} hi | {n} ta | **{n} mean**" for _, n in P4)
          + " | bho WavLM-SV | bho Whisper CER | en WavLM-SV | en Whisper CER |",
          "|---|" + "---|" * (3 * len(P4) + 4)]
    for r in rows:
        cells = []
        for c, _ in P4:
            cells += [f(r[f"{c}_hi"]), f(r[f"{c}_ta"]), f"**{f(r[f'{c}_mean_hi_ta'])}**"]
        cells += [f(r["sim_bho"]), f(r["cer_bho"]), f(r["sim_en"]), f(r["cer_en"])]
        md.append(f"| {r['system']} | " + " | ".join(cells) + " |")
    md += ["", "### Secondary metrics (per language)", "",
           "| system | " + " | ".join(f"{n} {lg}" for _, n in EXTRA[:3] for lg in ("hi", "ta", "bho", "en"))
           + " | Vaani-LID P(bho) |", "|---|" + "---|" * (12 + 1)]
    for r in rows:
        cells = [f(r[f"{c}_{lg}"]) for c, _ in EXTRA[:3] for lg in ("hi", "ta", "bho", "en")] + [f(r["vlid_bho_bho"])]
        md.append(f"| {r['system']} | " + " | ".join(cells) + " |")
    (D / "summary_now.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
