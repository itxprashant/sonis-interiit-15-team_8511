"""Round-3 comparison report (CPU): every R3_* system vs the current final system, under the final inference recipe.

  python train/long/r3_report.py   -> results/round3/REPORT.md, results/round3/paired.csv

v4b (720 items): Part 4 naturalness / speaker similarity / pronunciation (hi + ta), UTMOSv2 (predicted MOS), WavLM-SV and
Whisper CER (PS tools, all 4 languages), Bhojpuri main-ASR CER; paired PS bootstrap (Appendix A) vs P_G_beta075_g.
Gold long sentences (results/gold_listen/skip_compare_details_r3.csv, if present): digit recall and CER vs the frozen
v2. All predicted measures; no listening test was run.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

from common import ROOT  # noqa: E402
from train.eval.eval_cbt import ps_bootstrap  # noqa: E402

RES = ROOT / "results" / "eval_v4b"
OUT = ROOT / "results" / "round3"
REF = "P_G_beta075_g"
CELLS = [(t, m) for t in ("hi", "ta") for m in ("p4_naturalness", "p4_speaker_similarity", "p4_pronunciation",
                                                 "utmos", "sim", "cer")] + \
        [("bho", "sim"), ("bho", "cer"), ("bho", "cer_main"), ("bho", "utmos"), ("en", "sim"), ("en", "cer"),
         ("en", "utmos")]
LOWER = {"cer", "cer_main"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sysj = json.loads((ROOT / "train" / "pilots" / "systems_pilot.json").read_text())["systems"]
    names = [REF] + sorted(s for s in sysj if s.startswith("R3_") and (RES / f"details_{s}.csv").exists())
    det = {s: pd.read_csv(RES / f"details_{s}.csv") for s in names}
    md = ["# Round 3: more conversational + longer training targets (all under the final inference recipe)", "",
          f"Reference = {REF} (current final model, round 2). v4b, 720 items. Part 4 columns = mean over hi + ta; "
          "WavLM-SV / Whisper CER / UTMOS = mean over the 4 languages. Predicted measures only; no listening test.", "",
          "| system | P4 natural | P4 speaker sim | P4 pron | UTMOS | WavLM-SV | Whisper CER | Bho Whisper CER | n |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s, d in det.items():
        h = d[d.tgt.isin(["hi", "ta"])]

        def m2(c):
            return h.groupby("tgt")[c].mean().mean() if c in h else float("nan")

        def m4(c):
            return d.groupby("tgt")[c].mean().mean() if c in d else float("nan")
        md.append(f"| {s} | {m2('p4_naturalness'):.3f} | {m2('p4_speaker_similarity'):.3f} | "
                  f"{m2('p4_pronunciation'):.3f} | {m4('utmos'):.3f} | {m4('sim'):.3f} | {m4('cer'):.3f} | "
                  f"{d[d.tgt == 'bho'].cer.mean():.3f} | {len(d)} |")
    rows = []
    ref = det[REF]
    for s in names[1:]:
        for tgt, m in CELLS:
            a = det[s][det[s].tgt == tgt].set_index("key")
            b = ref[ref.tgt == tgt].set_index("key")
            if m not in a or m not in b:
                continue
            x = (a[m] - b[m]).dropna()
            if len(x) < 5:
                continue
            mean, lo, hi, n = ps_bootstrap(x.to_dict(), f"{tgt}:{m}")
            better = (hi < 0) if m in LOWER else (lo > 0)
            worse = (lo > 0) if m in LOWER else (hi < 0)
            rows.append({"system": s, "tgt": tgt, "measure": m, "diff": mean, "lo": lo, "hi": hi, "n": n,
                         "verdict": "better" if better else ("worse" if worse else "n.s.")})
    pr = pd.DataFrame(rows)
    pr.to_csv(OUT / "paired.csv", index=False)
    if len(pr):
        md += ["", f"## Paired vs {REF} (better / worse = 95% CI excludes 0)", ""]
        for s, g in pr.groupby("system", sort=False):
            md.append(f"- **{s}**: " + "; ".join(f"{r.tgt} {r.measure} {r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] "
                                                 f"{r.verdict}" for _, r in g.iterrows()))
    gl = ROOT / "results" / "gold_listen" / "skip_compare_details_r3.csv"
    if gl.exists():
        g = pd.read_csv(gl)
        dg, lg = g[g.in_digit_set.astype(bool)], g[g.group == "longest"]
        md += ["", "## Gold long sentences (normalised text; final inference recipe incl. chunking)", "",
               "| version | digit recall | all digits heard | CER long set | n |", "|---|---|---|---|---|"]
        for v in sorted(g.version.unique()):
            x, y = dg[dg.version == v], lg[lg.version == v]
            md.append(f"| {v} | {x.digit_recall.mean():.3f} | {(x.digit_recall >= 1).mean():.3f} | "
                      f"{y.cer.mean():.3f} | {len(x)} / {len(y)} |")
        for v in sorted(set(g.version) - {"v2_chunks"}):
            for setname, sub, m in (("digit set", dg, "digit_recall"), ("long set", lg, "cer")):
                piv = sub.pivot_table(index="key", columns="version", values=m)
                if v in piv and "v2_chunks" in piv:
                    x = (piv[v] - piv["v2_chunks"]).dropna()
                    mean, lo, hi, n = ps_bootstrap(x.to_dict(), f"gold-{v}-{m}")
                    md.append(f"- {v} minus current final (v2), {m} ({setname}): {mean:+.3f} [{lo:+.3f}, {hi:+.3f}] "
                              f"(n={n})")
    (OUT / "REPORT.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
