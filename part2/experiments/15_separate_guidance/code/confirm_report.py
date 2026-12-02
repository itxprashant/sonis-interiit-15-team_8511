"""Confirmation of the pilot winners on v4b (720 items; team-approved 2026-11-29: "also test guidance + blend-back").

  python train/pilots/confirm_report.py      -> results/pilots/confirm_v4b.md (+ confirm_v4b.csv, one row per cell)

Paired PS bootstrap (Appendix A, 1000 replicates, CI = positions 24/974) of each candidate minus each reference on the
same items. Measures: Part 4 naturalness / speaker similarity / pronunciation on Hindi and Tamil (judging metrics);
PS WavLM-SV and Whisper CER on Bhojpuri and English (+ the main-ASR CER on Bhojpuri where present).
All are predicted metrics; no listening test was run.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

from common import ROOT  # noqa: E402
from train.eval.eval_cbt import ps_bootstrap  # noqa: E402

RES = ROOT / "results" / "eval_v4b"
IND = ROOT.parent / "part2_codebook_indep" / "results" / "eval_v4b"
PIL = ROOT / "results" / "pilots"
NAME = {
    "S0_zs": "zero-shot cascade (untrained OmniVoice, untrained Seed-VC)",
    "S7_nn_nn": "proposed system (trained Seed-VC + trained OmniVoice, blend 0.5)",
    "I1_indep_cur": "codebook-independent OmniVoice (current bank, blend 0.5)",
    "P_B_beta075": "proposed system + adapter blend-back 0.75",
    "P_I_beta075": "codebook-independent + adapter blend-back 0.75",
    "P_B_beta075_g": "proposed system + blend-back 0.75 + separate guidance (voice 3, donor 0.5)",
    "P_I_beta075_g": "codebook-independent + blend-back 0.75 + separate guidance (voice 3, donor 0.5)",
    "S9_gop_nn": "GOP-loss OmniVoice (trained Seed-VC, blend 0.5)",
    "P_G_beta075": "GOP-loss OmniVoice + adapter blend-back 0.75",
    "P_G_beta075_g": "GOP-loss + blend-back 0.75 + separate guidance (voice 3, donor 0.5)",
}
CANDS = ["S9_gop_nn", "P_G_beta075", "P_G_beta075_g", "P_B_beta075", "P_I_beta075", "P_B_beta075_g", "P_I_beta075_g"]
REFS = {"S9_gop_nn": ["S7_nn_nn", "I1_indep_cur"],
        "P_G_beta075": ["S9_gop_nn", "P_B_beta075", "P_I_beta075", "S0_zs"],
        "P_G_beta075_g": ["P_G_beta075", "S9_gop_nn", "S0_zs"],
        "P_B_beta075": ["S7_nn_nn", "S0_zs"], "P_I_beta075": ["I1_indep_cur", "S7_nn_nn", "S0_zs"],
        "P_B_beta075_g": ["P_B_beta075", "S7_nn_nn", "S0_zs"],
        "P_I_beta075_g": ["P_I_beta075", "I1_indep_cur", "S7_nn_nn", "S0_zs"],
        }
# End-term guidelines (2026-11-29): Part 2 is scored with WavLM-SV (2 pts) and Whisper CER (1.5 pts) on every Part 2
# language, so those two are reported for hi / ta as well, next to the Part 4 judging metrics.
CELLS = [("hi", "p4_naturalness", "Part 4 naturalness"), ("hi", "p4_speaker_similarity", "Part 4 speaker similarity"),
         ("hi", "p4_pronunciation", "Part 4 pronunciation"), ("hi", "sim", "WavLM-SV"), ("hi", "cer", "Whisper CER"),
         ("ta", "p4_naturalness", "Part 4 naturalness"), ("ta", "p4_speaker_similarity", "Part 4 speaker similarity"),
         ("ta", "p4_pronunciation", "Part 4 pronunciation"), ("ta", "sim", "WavLM-SV"), ("ta", "cer", "Whisper CER"),
         ("bho", "sim", "WavLM-SV"), ("bho", "cer", "Whisper CER"), ("bho", "cer_main", "main-ASR CER"),
         ("en", "sim", "WavLM-SV"), ("en", "cer", "Whisper CER")]
LOWER = {"cer", "cer_main"}


def load(s):
    for d in (RES, IND):
        f = d / f"details_{s}.csv"
        if f.exists():
            return pd.read_csv(f)
    return None


def main():
    det = {s: load(s) for s in NAME}
    rows = []
    for c in CANDS:
        if det[c] is None:
            continue
        for r in REFS[c]:
            if det[r] is None:
                continue
            for tgt, m, mname in CELLS:
                a = det[c][det[c].tgt == tgt].set_index("key")
                b = det[r][det[r].tgt == tgt].set_index("key")
                if m not in a or m not in b:
                    continue
                d = (a[m] - b[m]).dropna()
                if d.empty:
                    continue
                mean, lo, hi, n = ps_bootstrap(d.to_dict(), f"{tgt}:{m}")
                better = (hi < 0) if m in LOWER else (lo > 0)
                worse = (lo > 0) if m in LOWER else (hi < 0)
                rows.append({"candidate": c, "reference": r, "tgt": tgt, "measure": m, "measure_name": mname,
                             "cand": float(a[m].mean()), "ref": float(b[m].mean()), "diff": mean, "lo": lo, "hi": hi,
                             "n": n, "verdict": "better" if better else ("worse" if worse else "n.s.")})
    df = pd.DataFrame(rows)
    PIL.mkdir(parents=True, exist_ok=True)
    df.to_csv(PIL / "confirm_v4b.csv", index=False)
    md = ["# Confirmation of the inference pilot winners on the main evaluation set (v4b, 720 items)", "",
          "Paired PS bootstrap (Appendix A, 1000 replicates, 95% CI). Hindi / Tamil: Part 4 metrics (judging metrics); "
          "Bhojpuri / English: PS metrics. All predicted metrics; no listening test was run. "
          "'better'/'worse' = the CI excludes 0 in that direction (CER: lower is better).", ""]
    # headline: Part 4 mean over hi + ta, PS on bho / en, per system
    md += ["## Headline (means)", "",
           "| system | P4 naturalness (hi+ta) | P4 speaker sim (hi+ta) | P4 pronunciation (hi+ta) | Bhojpuri WavLM-SV | "
           "Bhojpuri Whisper CER | Bhojpuri main-ASR CER | English WavLM-SV | English Whisper CER | "
           "WavLM-SV (4 langs) | Whisper CER (4 langs) | n |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, d in det.items():
        if d is None:
            continue
        h = d[d.tgt.isin(["hi", "ta"])]

        def m2(col):
            return h.groupby("tgt")[col].mean().mean() if col in h else float("nan")

        def one(t, col):
            x = d[d.tgt == t]
            return x[col].mean() if col in x else float("nan")
        md.append(f"| {NAME[s]} | {m2('p4_naturalness'):.3f} | {m2('p4_speaker_similarity'):.3f} | "
                  f"{m2('p4_pronunciation'):.3f} | {one('bho', 'sim'):.3f} | {one('bho', 'cer'):.3f} | "
                  f"{one('bho', 'cer_main'):.3f} | {one('en', 'sim'):.3f} | {one('en', 'cer'):.3f} | "
                  f"{d.groupby('tgt').sim.mean().mean():.3f} | {d.groupby('tgt').cer.mean().mean():.3f} | {len(d)} |")
    for c in CANDS:
        sub = df[df.candidate == c] if not df.empty else df
        if sub.empty:
            md += ["", f"## {NAME[c]}", "", "no scores (not run, or did not pass its dev-set bar)"]
            continue
        md += ["", f"## {NAME[c]}", ""]
        for r, g in sub.groupby("reference", sort=False):
            md += [f"vs {NAME[r]}:", "", "| language | measure | candidate | reference | diff [95% CI] | n | verdict |",
                   "|---|---|---|---|---|---|---|"]
            for _, x in g.iterrows():
                md.append(f"| {x.tgt} | {x.measure_name} | {x.cand:.3f} | {x.ref:.3f} | {x['diff']:+.3f} "
                          f"[{x.lo:+.3f}, {x.hi:+.3f}] | {x.n} | {x.verdict} |")
            md.append("")
    (PIL / "confirm_v4b.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
