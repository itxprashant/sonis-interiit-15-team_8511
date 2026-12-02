#!/usr/bin/env python3
"""Appendix A (end-term protocol) 95% bootstrap CIs for the Kathbath pronunciation results:
current scorer vs P6 vs Option C. Table arithmetic on stored scores only: no model, no audio.

BOOTSTRAP UNIT (defined before any number was computed)
    Clip measures (one-error AUC, three-error AUC, paired win rate), Hindi and Tamil, TEST split (210 clips each):
        item = a Kathbath clip id (column `src` of data/manifest.csv). A clip contributes its correct-text score
        (variant k0) and its one-error (k1) and three-error (k3) variants, so resampling clips keeps each clip's
        cases together. A replicate draws 210 clip ids with replacement; a clip drawn c times counts c times in
        both the "correct" and the "error" side of the AUC and in the paired win rate.
    Word identification (Hindi 2,101 primary items, Tamil 458 items):
        item = a word-ID item id (the index column of p6_wid_*_ens_rows.csv). Per-contrast-type accuracy uses the
        same item draws (the type's mean over the drawn items of that type).

APPENDIX A DRAWS (reused unchanged from the repo, not reimplemented)
    naturalness.common.bootstrap_draws(seed, measure, n) -> 1,000 x n indices, SHA-256 of
    "seed|bootstrap|measure|r|j" mod n; naturalness.common.ci_from_replicates -> sorted replicate values at
    zero-based positions 24 and 974. Convention as in the other Part 4 scripts (e.g. exp_e19_arena_train.py,
    exp_e38_tiered.py): seed = 0 (int); `selection` (the `measure` string) names the population being resampled,
    here f"p6/{lang}/clip" (n = 210 clips) and f"p6/{lang}/wid" (n = number of word-ID items). Every scorer and
    every measure of a population uses the SAME draws, so paired differences are computed replicate by replicate
    on the same draws (as e38/e41 do for their differences).

OLD INTERVALS (for comparison): speaker-cluster bootstrap, 2,000 draws, percentile 2.5 / 97.5
    (p6_eval.boot / p6_eval.boot_acc), as published in METHOD.md sections 3-5 and 8.

POINT ESTIMATES MUST REPRODUCE the published ones (checked against results/p6_optionc_summary.csv); otherwise the
script stops without writing any table.

Outputs: results/p6_appendixA_ci.csv, results/p6_appendixA_paired.csv.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE / "results"
sys.path.insert(0, str(HERE))
REPO = Path(os.environ.get("TTSCOMP_ROOT", HERE.parent.parent))
sys.path.insert(0, str(REPO))
from naturalness.common import bootstrap_draws, ci_from_replicates  # noqa: E402  (Appendix A, unchanged)
from p6_eval import boot, boot_acc, kb_frame, wauc  # noqa: E402  (old speaker-cluster bootstrap + point metrics)

SEED = 0
LANGS = {"hi": "Hindi", "ta": "Tamil"}
SCORERS = ["current", "p6", "optionc"]
DIFFS = [("p6", "current"), ("optionc", "current"), ("optionc", "p6")]
STORED = {"hi": "p6_final_hi_ensemble_conformer_rows.csv", "ta": "p6_final_ta_rows.csv"}
PUBLISHED = {  # (lang, scorer, measure) -> published point estimate (METHOD.md)
    ("hi", "current", "k1"): .738, ("hi", "p6", "k1"): .962, ("hi", "optionc", "k1"): .982,
    ("ta", "current", "k1"): .666, ("ta", "p6", "k1"): .928, ("ta", "optionc", "k1"): .868,
    ("hi", "current", "wid"): .895, ("hi", "p6", "wid"): .922, ("hi", "optionc", "wid"): .940,
    ("ta", "current", "wid"): .841, ("ta", "p6", "wid"): .832, ("ta", "optionc", "wid"): .841,
}
CLIP_M = {"k1": "one-error AUC", "k3": "three-error AUC", "pk1": "paired win rate"}


def clip_arrays(tag):
    """TEST clips, ordered by sorted clip id; per scorer arrays of k0 / k1 / k3 scores and paired win vectors."""
    st = pd.read_csv(R / STORED[tag]).set_index("row_id")
    oc = pd.read_csv(R / f"p6_optionc_kb_{tag}.csv").set_index("row_id")
    sc = {"current": st.current, "p6": st.p6_choice, "optionc": oc.optionc.fillna(float(oc.optionc.median()))}
    fr = kb_frame(tag, sc)
    fr = fr[fr.split == "test"]
    clips = np.array(sorted(fr.src.unique()))
    arr = {}
    for nm in SCORERS:
        d = {}
        for v in ("k0", "k1", "k3"):
            d[v] = fr[fr.variant == v].set_index("src")[nm].reindex(clips).values.astype(float)
        arr[nm] = d
    return fr, clips, arr


def clip_stats(a, c):
    """AUCs and paired win rate for count vector c (a clip drawn c times weighs c)."""
    out = {}
    for v in ("1", "3"):
        out["k" + v] = wauc(a["k0"], a["k" + v], c, c)
        w = (a["k0"] > a["k" + v]) + 0.5 * (a["k0"] == a["k" + v])
        out["pk" + v] = float((w * c).sum() / c.sum())
    return out


def fmt(e, lo, hi):
    return f"{e:.3f} [{lo:.3f}, {hi:.3f}]"


def main():
    rows, prow = [], []
    problems = []
    for tag, lang in LANGS.items():
        # ---------------------------------------------------------------- clip measures
        fr, clips, arr = clip_arrays(tag)
        n = len(clips)
        assert n == 210, n
        draws = bootstrap_draws(SEED, f"p6/{tag}/clip", n)
        full = np.ones(n)
        est = {nm: clip_stats(arr[nm], full) for nm in SCORERS}
        reps = {nm: {m: [] for m in CLIP_M} for nm in SCORERS}
        for dr in draws:
            cnt = np.bincount(dr, minlength=n).astype(float)
            for nm in SCORERS:
                s = clip_stats(arr[nm], cnt)
                for m in CLIP_M:
                    reps[nm][m].append(s[m])
        old = boot(fr, SCORERS, split="test", ref="current")
        old_p = boot(fr, SCORERS, split="test", ref="p6")
        for m, mname in CLIP_M.items():
            for nm in SCORERS:
                lo, hi = ci_from_replicates(reps[nm][m])
                o = old[nm][m]
                rows.append(dict(language=lang, scorer=nm, measure=mname, n_items=n, unit="clip id",
                                 estimate=est[nm][m], lo=lo, hi=hi, old_lo=o["lo"], old_hi=o["hi"],
                                 width=hi - lo, old_width=o["hi"] - o["lo"]))
            for a, b in DIFFS:
                dv = np.array(reps[a][m]) - np.array(reps[b][m])
                lo, hi = ci_from_replicates(dv)
                src = old if b == "current" else old_p
                o = src[a][m]
                prow.append(dict(language=lang, comparison=f"{a} - {b}", measure=mname, n_items=n,
                                 diff=est[a][m] - est[b][m], lo=lo, hi=hi, old_lo=o["dlo"], old_hi=o["dhi"]))
        for nm in SCORERS:
            p = PUBLISHED[(tag, nm, "k1")]
            if abs(round(est[nm]["k1"], 3) - p) > 0.0006:
                problems.append(f"{lang} {nm} one-error AUC {est[nm]['k1']:.4f} != published {p}")
        # cross-check against the stored old table
        sm = pd.read_csv(R / "p6_optionc_summary.csv")
        sm = sm[(sm.kind == "clip") & (sm.lang == tag) & (sm.split == "test")]
        for r in sm.itertuples():
            key = {"k1": "k1", "k3": "k3", "pk1": "pk1"}[r.metric]
            if abs(est[r.scorer][key] - r.est) > 1e-9:
                problems.append(f"{lang} {r.scorer} {r.metric}: {est[r.scorer][key]} != stored {r.est}")

        # ---------------------------------------------------------------- word identification
        ens = pd.read_csv(R / f"p6_wid_{tag}_ens_rows.csv", index_col=0).sort_index()
        oc = pd.read_csv(R / f"p6_optionc_wid_{tag}.csv").set_index("item")
        assert ens.index.isin(oc.index).all()
        df = ens.copy()
        df["current"] = df.current.astype(bool)
        df["p6"] = df.ens.astype(bool)
        df["optionc"] = (oc.loc[df.index, "margin"] > 0).values
        N = len(df)
        draws = bootstrap_draws(SEED, f"p6/{tag}/wid", N)
        v = {nm: df[nm].values.astype(float) for nm in SCORERS}
        types = sorted(df.type.unique())
        tmask = {t: (df.type.values == t) for t in types}
        meas = {"accuracy": None, **{f"accuracy {t}": tmask[t] for t in types}}

        def stat(vec, idx, mask):
            if mask is None:
                return vec[idx].mean()
            sel = mask[idx]
            return vec[idx][sel].mean() if sel.any() else np.nan

        # old speaker-cluster intervals
        oldw = boot_acc(df.assign(speaker=df.speaker.astype(str)), SCORERS, ref="current")
        oldw_p = boot_acc(df.assign(speaker=df.speaker.astype(str)), SCORERS, ref="p6")
        for mname, mask in meas.items():
            rp = {nm: np.array([stat(v[nm], dr, mask) for dr in draws]) for nm in SCORERS}
            for nm in SCORERS:
                e = v[nm].mean() if mask is None else v[nm][mask].mean()
                lo, hi = ci_from_replicates(rp[nm][~np.isnan(rp[nm])])
                o = oldw[nm] if mask is None else None
                rows.append(dict(language=lang, scorer=nm, measure=f"word-ID {mname}",
                                 n_items=N if mask is None else int(mask.sum()), unit="word-ID item id",
                                 estimate=e, lo=lo, hi=hi,
                                 old_lo=o["lo"] if o else np.nan, old_hi=o["hi"] if o else np.nan,
                                 width=hi - lo, old_width=(o["hi"] - o["lo"]) if o else np.nan))
            for a, b in DIFFS:
                dv = rp[a] - rp[b]
                ok = ~np.isnan(dv)
                lo, hi = ci_from_replicates(dv[ok])
                ea = v[a].mean() if mask is None else v[a][mask].mean()
                eb = v[b].mean() if mask is None else v[b][mask].mean()
                o = (oldw if b == "current" else oldw_p)[a] if mask is None else None
                prow.append(dict(language=lang, comparison=f"{a} - {b}", measure=f"word-ID {mname}",
                                 n_items=N if mask is None else int(mask.sum()), diff=ea - eb, lo=lo, hi=hi,
                                 old_lo=o["dlo"] if o else np.nan, old_hi=o["dhi"] if o else np.nan))
        for nm in SCORERS:
            p = PUBLISHED[(tag, nm, "wid")]
            if abs(round(v[nm].mean(), 3) - p) > 0.0006:
                problems.append(f"{lang} {nm} word-ID accuracy {v[nm].mean():.4f} != published {p}")
        print(f"{lang}: clip draws n={n}, word-ID draws n={N}", flush=True)

    if problems:
        print("POINT ESTIMATES DO NOT REPRODUCE, nothing written:")
        print("\n".join(problems))
        sys.exit(1)
    out = pd.DataFrame(rows)
    pr = pd.DataFrame(prow)
    out.to_csv(R / "p6_appendixA_ci.csv", index=False, float_format="%.6f")
    pr.to_csv(R / "p6_appendixA_paired.csv", index=False, float_format="%.6f")
    print("point estimates reproduce the published values")
    for r in out[~out.measure.str.contains("word-ID accuracy ")].itertuples():
        print(f"{r.language:6s} {r.scorer:8s} {r.measure:22s} {fmt(r.estimate, r.lo, r.hi)}   "
              f"old [{r.old_lo:.3f}, {r.old_hi:.3f}]")
    for r in pr[~pr.measure.str.contains("word-ID accuracy ")].itertuples():
        print(f"{r.language:6s} {r.comparison:18s} {r.measure:22s} {r.diff:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]  "
              f"old [{r.old_lo:+.3f}, {r.old_hi:+.3f}]")


if __name__ == "__main__":
    main()
