"""Cascade ablation on eval set v4 (3x3): table for artifact.md + per-system means and paired CIs (CPU, seconds).

  python train/eval/cascade_table.py

Systems (results/eval_omni_v4/<name>/details.csv, one row per item and prompt):
  1 zero-shot OmniVoice          base / zs
  2 zero-shot cascade            base / mix          (pvc_mix, prompts converted by base Seed-VC)
  3 OmniVoice trained            a_full_s40000 / mix
  4 Seed-VC trained (B-ws|B-it)  base / mix_ws, base / mix_it
  5 both trained (B-ws|B-it)     a_full_s40000 / mix_ws, a_full_s40000 / mix_it
  6 / 7 EZ-VC instead of Seed-VC base / mix_ez, a_full_s40000 / mix_ez
  8 emotion prompts, zero-shot   base / mix_emo      (native part = Rasa clips of the sentence's emotion)
  9 / 10 emotion arm (soft prompts only, trained on emotion prompts): a_emo_final / mix, a_emo_final / mix_emo
  11 / 12 emotion prompts converted by trained Seed-VC: base / mix_emo_ws|it, a_emo_final / mix_emo_ws|it
  13 emotion prompts converted by EZ-VC (pretrained on Indian languages): base / mix_emo_ez, a_emo_final / mix_emo_ez
     8 vs 2 = the prompt change alone; 10 vs 8 = the training; 10 vs 3 = this arm vs round 1's LoRA arm
Writes results/eval_omni_v4/cascade_table.{csv,md}: per target language (hi / ta / en) every metric; 3 x 3 grids
(enrollment x target language) of CER, ECAPA, LID and leakage per system; paired differences vs system 2 overall and
per target language (95 % bootstrap CIs). Missing systems are skipped.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import RESULTS  # noqa: E402

R = RESULTS / "eval_omni_v4"
SYSTEMS = [("1 zero-shot OmniVoice", "base/zs"), ("2 zero-shot cascade", "base/mix"),
           ("3 OmniVoice trained", "a_full_s40000/mix"), ("4 Seed-VC trained (B-ws)", "base/mix_ws"),
           ("4 Seed-VC trained (B-it)", "base/mix_it"), ("5 both trained (B-ws)", "a_full_s40000/mix_ws"),
           ("5 both trained (B-it)", "a_full_s40000/mix_it"),
           ("6 zero-shot cascade, EZ-VC", "base/mix_ez"), ("7 OmniVoice trained + EZ-VC", "a_full_s40000/mix_ez"),
           ("8 zero-shot cascade, emotion prompts", "base/mix_emo"),
           ("9 prompt-only emo arm, plain pvc_mix", "a_emo_final/mix"),
           ("10 prompt-only emo arm + emotion prompts", "a_emo_final/mix_emo"),
           ("11 emotion prompts, Seed-VC trained (B-ws)", "base/mix_emo_ws"),
           ("11 emotion prompts, Seed-VC trained (B-it)", "base/mix_emo_it"),
           ("12 emo arm + emotion prompts, Seed-VC trained (B-ws)", "a_emo_final/mix_emo_ws"),
           ("12 emo arm + emotion prompts, Seed-VC trained (B-it)", "a_emo_final/mix_emo_it"),
           ("13 emotion prompts, EZ-VC", "base/mix_emo_ez"),
           ("13 emo arm + emotion prompts, EZ-VC", "a_emo_final/mix_emo_ez")]
M = ["cer", "ecapa", "sim", "ecapa_nat", "lid_tgt"]


def boot(x, n=2000):
    m = x[np.random.default_rng(0).integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    parts = [pd.read_csv(p) for p in sorted(R.glob("*/details*.csv"))]
    if not parts:
        raise SystemExit(f"no results under {R}")
    d = pd.concat(parts).drop_duplicates(["system", "key"])
    have = [(lab, s) for lab, s in SYSTEMS if s in set(d.system)]
    d["cell"] = np.where(d.src == d.tgt, "same-language", "cross-lingual")
    rows = []
    for lab, s in have:
        g = d[d.system == s]
        rows.append({"system": lab, "slice": "all", "n": len(g), **g[M].mean().to_dict()})
        for col in ["tgt", "cell"]:
            for v, gg in g.groupby(col):
                rows.append({"system": lab, "slice": f"{col}={v}", "n": len(gg), **gg[M].mean().to_dict()})
    means = pd.DataFrame(rows)
    w = {m: d.pivot_table(index="key", columns="system", values=m) for m in M}
    base = "base/mix"
    diffs = []
    for lab, s in have:
        if s == base or base not in set(d.system):
            continue
        r = {"system": lab, "vs": "2 zero-shot cascade"}
        for m in M:
            x = (w[m][s] - w[m][base]).dropna().values
            mu, lo, hi = boot(x)
            r[m] = f"{mu:+.4f} [{lo:+.4f}, {hi:+.4f}]"
        diffs.append(r)
    diffs = pd.DataFrame(diffs)
    means.to_csv(R / "cascade_table.csv", index=False)
    diffs.to_csv(R / "cascade_paired.csv", index=False)
    md = []
    # 1) per target language, every metric (the PS scores each target language separately, then averages)
    for tl, name in [("hi", "Hindi"), ("ta", "Tamil"), ("en", "Indian English")]:
        t = means[means.slice == f"tgt={tl}"].set_index("system")[["n"] + M].round(4)
        if len(t):
            md += [f"### Target {name} (all enrollment languages)", t.to_markdown(), ""]
    # 2) 3 x 3 grids, enrollment language (rows) x target language (columns), per system and key metric
    for m, lab in [("cer", "CER"), ("ecapa", "ECAPA to enrollment"), ("lid_tgt", "MMS-LID p(target)"),
                   ("ecapa_nat", "ECAPA to native voice")]:
        md.append(f"### {lab}: enrollment (rows) x target (columns)")
        for lab_s, s_ in have:
            g = d[d.system == s_].pivot_table(index="src", columns="tgt", values=m, aggfunc="mean")
            g = g.reindex(index=["hi", "ta", "en"], columns=["hi", "ta", "en"]).round(3)
            md += [f"**{lab_s}**", g.to_markdown(), ""]
    # 3) paired differences vs system 2, overall and per target language
    md.append("### Paired difference vs 2 (zero-shot cascade), 95 % CI")
    md.append(diffs.to_markdown(index=False))
    for tl in ["hi", "ta", "en"]:
        keys = set(d[d.tgt == tl].key)
        rows_ = []
        for lab_s, s_ in have:
            if s_ == base or base not in set(d.system):
                continue
            r = {"system": lab_s}
            for m in ["cer", "ecapa", "lid_tgt"]:
                x = (w[m][s_] - w[m][base]).dropna()
                x = x[x.index.isin(keys)].values
                mu, lo, hi = boot(x)
                r[m] = f"{mu:+.4f} [{lo:+.4f}, {hi:+.4f}]"
            rows_.append(r)
        if rows_:
            md += ["", f"target {tl}:", pd.DataFrame(rows_).to_markdown(index=False)]
    (R / "cascade_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
