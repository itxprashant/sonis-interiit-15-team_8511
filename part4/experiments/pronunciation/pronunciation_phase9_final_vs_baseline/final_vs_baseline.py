#!/usr/bin/env python3
"""Final system vs the declared baseline, from the stored GOPs of phase 2 (no new scoring).

Written 28 Nov 2026 AFTER the system was frozen, for the report table "every measure next to its baseline".
It chooses nothing: it only re-reports, with CIs, the systems already fixed.

  Final system      Hindi: IndicConformer, single worst sound;  Tamil: MMS-1b letters, single worst sound
  Declared baseline IndicConformer CTC GOP, mean of sigmoid(GOP) over every checked sound (baselines/pron_indicconformer_gop)
  Controlled        same model, our aggregation replaced by the baseline's mean (the aggregation alone);
                    for Tamil also the model alone (MMS-1b vs IndicConformer, both single worst sound)

Measures as in ../pronunciation_phase3_studies/studies.py (same functions, same bootstrap: 1,000, seed 0, clusters =
sentences / clips / items / speakers; differences use identical draws). Word ID uses the minimal-pair margin, which
does not depend on the aggregation, so in Hindi the final system and the baseline give the same word-ID answers.
  ../TTSCOMP/pronunciation/.venv/bin/python final_vs_baseline.py   -> results/final_vs_baseline.{txt,csv}
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pronunciation_phase3_studies"))
from studies import Clustered, clip_scores, load_ear, manifests, wid_ci, wid_diff, wordid_table  # noqa: E402

import pandas as pd  # noqa: E402

FINAL = {"Hindi": "ic", "Tamil": "mms"}
NAME = {"ic": "IndicConformer", "mms": "MMS-1b letters"}
SETS = [("D2", "all", "k1", "dev: MMS-TTS spoken errors, 1"), ("T1", "fleurs", "k1", "test: FLEURS, error in text"),
        ("T1", "human", "k1", "test: our speakers, error in text"), ("T2", "all", "k1", "test: MMS-TTS spoken errors, 1"),
        ("T2", "all", "k3", "test: MMS-TTS spoken errors, 3")]
out, rec = [__doc__.strip(), ""], []
M = manifests()
for lang in ("Hindi", "Tamil"):
    fin = FINAL[lang]
    ears = {e: load_ear(e, lang) for e in {fin, "ic"}}
    cols = {"final": (fin, 0.0, 1), "baseline": ("ic", 1.0, 1), "final_model_mean": (fin, 1.0, 1), "ic_worst": ("ic", 0.0, 1)}
    tabs = {}
    for st in ("D2", "T1", "T2"):
        man = M[st][M[st].language == lang][["clip_id", "src", "cluster", "var", "sub", "edit_types"]]
        for c, (e, fr, mn) in cols.items():
            sc, _ = clip_scores(ears[e], st, fr, mn)
            man = man.assign(**{c: man.clip_id.map(sc)})
        for sub in man["sub"].unique():
            tabs[(st, sub)] = Clustered(man[man["sub"] == sub])
    out.append(f"== {lang}: final = {NAME[fin]}, single worst sound;  baseline = IndicConformer, mean ==")
    out.append("  one-error AUC (k3 = three errors), 95% CI")
    for st, sub, k, desc in SETS:
        t = tabs[(st, sub)]
        f, b = t.ci("final", k), t.ci("baseline", k)
        d = t.ci("final", k, other="baseline")
        agg = t.ci("final", k, other="final_model_mean")
        line = (f"  {st} {sub:6} {k}  {desc:36} final {f[0]:.3f} [{f[1]:.3f}, {f[2]:.3f}]  baseline {b[0]:.3f} "
                f"[{b[1]:.3f}, {b[2]:.3f}]  diff {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]  aggregation alone {agg[0]:+.3f} [{agg[1]:+.3f}, {agg[2]:+.3f}]")
        row = dict(language=lang, measure="one-error AUC" if k == "k1" else "three-error AUC", set=f"{st} {sub}",
                   final=f[0], final_lo=f[1], final_hi=f[2], baseline=b[0], baseline_lo=b[1], baseline_hi=b[2],
                   diff=d[0], diff_lo=d[1], diff_hi=d[2], aggregation_alone=agg[0], agg_lo=agg[1], agg_hi=agg[2])
        if fin != "ic":
            mdl = t.ci("final", k, other="ic_worst")
            line += f"  model alone {mdl[0]:+.3f} [{mdl[1]:+.3f}, {mdl[2]:+.3f}]"
            row.update(model_alone=mdl[0], model_lo=mdl[1], model_hi=mdl[2])
        out.append(line)
        rec.append(row)
    wf, wb = wordid_table(ears[fin], lang, fin), wordid_table(ears["ic"], lang, "ic")
    out.append("  word ID accuracy (margin; ties count as wrong), 95% CI")
    for st in wf:
        f, b = wid_ci(wf[st]), wid_ci(wb[st])
        d = wid_diff(wf[st], wb[st])
        leak = "  (IndicConformer trained on Kathbath: baseline LEAKED)" if st in ("KH", "T5") else ""
        out.append(f"  {st:3} n={len(wf[st]):5}  final {f[0]:.3f} [{f[1]:.3f}, {f[2]:.3f}]  baseline {b[0]:.3f} "
                   f"[{b[1]:.3f}, {b[2]:.3f}]  diff {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]{leak}")
        rec.append(dict(language=lang, measure="word ID accuracy", set=st, final=f[0], final_lo=f[1], final_hi=f[2],
                        baseline=b[0], baseline_lo=b[1], baseline_hi=b[2], diff=d[0], diff_lo=d[1], diff_hi=d[2]))
    out.append("")
out.append("Caveat: D2/T2 audio is MMS-TTS; the Tamil MMS-1b model is the same family. The Tamil model choice was post-hoc.")
(HERE / "results/final_vs_baseline.txt").write_text("\n".join(out) + "\n")
pd.DataFrame(rec).round(4).to_csv(HERE / "results/final_vs_baseline.csv", index=False)
print("\n".join(out))
