#!/usr/bin/env python3
"""Phase 3 of docs/pronunciation_roadmap.md: the studies, all on the stored phase-2 outputs (no model runs).

Rules fixed BEFORE looking at any phase-2 number (written 2026-11-28 ~03:45, before the analysis was run):

  Recipe R0 (the frozen system): clip score = mean of the lowest max(3, ceil(10% of N)) sigmoid(GOP).
  A clip with no checked sound gets the median of its set and language (as the package's neutral fallback).

  3a EAR. Ears: Hindi xnpx (current) / ic / vak; Tamil mms (current) / ic / vak; all with recipe R0, so only
     the ear differs. Pick the ear with the best D2 one-error AUC (dev, spoken errors). Overrule: if that ear's
     T4 word ID is below the current ear's with a 95% CI excluding 0, keep the current ear. Everything else
     (T1, T2, KH / T5) is reported, never used to choose.
  3b PERCENTAGE. Grid: worst sound; worst 5, 10, 15, 20, 30, 50 %; mean; each with a minimum of 1, 3, 5 sounds.
     Dev objective, per ear and language: mean of D1 and D2 one-error AUC. Ties (within 0.0005) go to R0.
     The dev winner is reported on test (T1 FLEURS, T2) against R0 with paired 95% CIs.
  3c CATEGORIES. One-error AUC per contrast type of the error (k0 clips vs k1 clips with that type) and word ID
     per pair type, per ear and language, recipe R0.
  3d CONTROLLED. Current ear: R0 vs plain mean (aggregation ablation); robust word matching vs the old prefix
     swap (items the old swap could not find count as `unclear`, i.e. wrong). The "minus PS-contrast rivals"
     ablation needs a CTC re-run and is not in this script.

Measures: one-error AUC = P(score of a correct clip > score of a clip with one error), across clips (ties 1/2);
three-error AUC likewise; paired = same sentence or clip, correct above erroneous. Word ID: correct if the
margin points to the spoken word; a margin of exactly 0 (the two texts identical to the model) counts as wrong
and the tie rate is reported. 95% CIs: bootstrap, 1,000 resamples, seed 0, over sentences (FLEURS: all clips of
a sentence together), clips (human sets), items (T4) or speakers (Kathbath). Differences use identical draws.
IndicConformer was trained on Kathbath: its KH / T5 word ID is marked LEAKED.

  .venv/bin/python studies.py        -> results/summary.txt, results/*.csv, results/sweep.png
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent.parent
DUMP = R / "pronunciation_phase2_dump/results"
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
EARS = {"Hindi": ["xnpx", "ic", "vak"], "Tamil": ["mms", "ic", "vak"]}
CURRENT = {"Hindi": "xnpx", "Tamil": "mms"}
NAME = {"xnpx": "xnpx phonemes", "mms": "MMS-1b letters", "ic": "IndicConformer", "vak": "Vakyansh letters"}
PARAMS_M = {"xnpx": 315, "mms": 965, "ic": 600, "vak": 95}
FRACS = [("worst", 0.0), ("5%", 0.05), ("10%", 0.10), ("15%", 0.15), ("20%", 0.20), ("30%", 0.30), ("50%", 0.50), ("mean", 1.0)]
MINS = [1, 3, 5]
R0 = ("10%", 3)
B = 1000
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


# ---------------------------------------------------------------- data
def manifests():
    m = {}
    d1 = pd.read_csv(R / "pronunciation_data_v2/data/d1_manifest.csv", dtype=str, keep_default_na=False)
    m["D1"] = d1.assign(sub="all", cluster=d1.group, var=d1.variant)
    d2 = pd.read_csv(R / "pronunciation_data_v2/data/d2_manifest.csv", dtype=str, keep_default_na=False)
    m["D2"] = d2.assign(sub="all", cluster=d2.group, var=d2.audio_variant, edit_types=d2.edit_types)
    t1 = pd.read_csv(R / "pronunciation_baseline_unseen/data/manifest.csv", dtype=str, keep_default_na=False)
    fl = t1.set.str.endswith("fleurs")
    m["T1"] = t1.assign(sub=np.where(fl, "fleurs", "human"), cluster=np.where(fl, t1.group, t1.src), var=t1.variant)
    t2 = pd.read_csv(R / "pronunciation_audio_errors/data/manifest.csv", dtype=str, keep_default_na=False)
    m["T2"] = t2.assign(sub="all", cluster=t2.src, var=t2.audio_variant)
    return m


def load_ear(ear, lang):
    f = DUMP / f"{ear}_{lang}_sounds.csv.gz"
    if not f.exists():
        return None
    s = pd.read_csv(f, usecols=["set", "clip_id", "gop"])
    s["conf"] = 1.0 / (1.0 + np.exp(-s.gop.astype(np.float64)))
    rows = pd.read_csv(DUMP / f"{ear}_{lang}_rows.csv", dtype={"word_method": str, "intended": str})
    conf = {k: np.sort(g.conf.to_numpy()) for k, g in s.groupby(["set", "clip_id"], sort=False)}
    wid = DUMP / f"{ear}_{lang}_wordid.csv"
    wid = pd.read_csv(wid) if wid.exists() else None
    return dict(conf=conf, rows=rows, wid=wid)


def agg(c, frac, mn):
    if frac >= 1.0:
        return float(c.mean())
    k = max(mn, int(math.ceil(frac * len(c)))) if frac > 0 else mn
    return float(c[:min(k, len(c))].mean())


def clip_scores(E, st, frac, mn):
    """Series clip_id -> score for set st; neutral fallback (set median) for clips with no checked sound."""
    r = E["rows"][E["rows"].set == st]
    v = {cid: (agg(E["conf"][(st, cid)], frac, mn) if (st, cid) in E["conf"] else np.nan) for cid in r.clip_id}
    s = pd.Series(v, dtype=float)
    return s.fillna(s.median()), int(s.isna().sum())


# ---------------------------------------------------------------- measures
def auc(a, b):
    a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[None, :]
    if a.size == 0 or b.size == 0:
        return np.nan
    return float((a > b).mean() + 0.5 * (a == b).mean())


class Clustered:
    """Clip-level table (cluster, var, score columns) with fixed bootstrap draws over clusters."""

    def __init__(self, df, seed=0):
        self.df = df.reset_index(drop=True)
        cl = self.df.cluster.to_numpy()
        self.groups = [np.flatnonzero(cl == c) for c in pd.unique(cl)]
        rng = np.random.default_rng(seed)
        self.draws = [np.concatenate([self.groups[i] for i in rng.integers(0, len(self.groups), len(self.groups))])
                      for _ in range(B)]

    def measure(self, col, k="k1", idx=None, types=None):
        d = self.df if idx is None else self.df.iloc[idx]
        a = d.loc[d["var"] == "k0", col]
        e = d[d["var"] == k]
        if types is not None:
            e = e[e.edit_types == types]
        return auc(a, e[col])

    def ci(self, col, k="k1", other=None, types=None):
        pt = self.measure(col, k, types=types) - (self.measure(other, k, types=types) if other else 0)
        bs = [self.measure(col, k, d, types) - (self.measure(other, k, d, types) if other else 0) for d in self.draws]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        return pt, lo, hi

    def paired(self, col, k="k1"):
        w = self.df.pivot_table(index="src", columns="var", values=col)
        if k not in w:
            return np.nan
        w = w[["k0", k]].dropna()
        return float((w.k0 > w[k]).mean() + 0.5 * (w.k0 == w[k]).mean())


def wordid_table(E, lang, ear):
    """Per-item correctness for T4 (item cluster) and KH / T5 (speaker cluster)."""
    out = {}
    if E is not None:
        r = E["rows"][E["rows"].set == "T4"]
        if len(r):
            t4 = pd.read_csv(R / "pronunciation_data_v2/data/t4_manifest.csv", dtype=str, keep_default_na=False)
            d = r.merge(t4[["clip_id", "item", "said", "type"]], on="clip_id")
            m = d.margin.astype(float)
            d["correct"] = ((m > 0) & (d.said == "target")) | ((m < 0) & (d.said == "contrast"))
            d["tie"] = m == 0
            out["T4"] = d.assign(cluster=d["item"])[["cluster", "type", "correct", "tie"]]
    kh = None
    if lang == "Hindi":
        items = pd.read_csv(R / "pronunciation_wordid_kathbath/data/items.csv")
        if ear == "xnpx":                       # xnpx KH margins come from the earlier word-ID experiment
            kh = pd.read_csv(R / "pronunciation_wordid_kathbath/results/decisions_phoneme.csv").set_index("item")
            kh = kh.loc[items.index[items.primary]].reset_index()
        elif E is not None and E["wid"] is not None:
            kh = E["wid"][E["wid"].set == "KH"]
    else:
        items = pd.read_csv(R / "pronunciation_data_v2/data/t5_items.csv")
        if E is not None and E["wid"] is not None:
            kh = E["wid"][E["wid"].set == "T5"]
    if kh is not None and len(kh):
        it = items.loc[kh["item"].to_numpy()]
        out["KH" if lang == "Hindi" else "T5"] = pd.DataFrame(dict(
            cluster=it.speaker.to_numpy(), type=it.type.to_numpy(),
            correct=(kh.margin.to_numpy() > 0), tie=(kh.margin.to_numpy() == 0)))
    return out


def wid_ci(d, seed=0):
    cl = d.cluster.to_numpy()
    groups = [np.flatnonzero(cl == c) for c in pd.unique(cl)]
    rng = np.random.default_rng(seed)
    acc = d.correct.to_numpy()
    bs = [acc[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])].mean() for _ in range(B)]
    return acc.mean(), *np.percentile(bs, [2.5, 97.5])


def wid_diff(da, db, seed=0):
    """Paired difference of accuracy (same items in the same order)."""
    cl = da.cluster.to_numpy()
    groups = [np.flatnonzero(cl == c) for c in pd.unique(cl)]
    rng = np.random.default_rng(seed)
    x = da.correct.to_numpy().astype(float) - db.correct.to_numpy().astype(float)
    bs = [x[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])].mean() for _ in range(B)]
    return x.mean(), *np.percentile(bs, [2.5, 97.5])


# ---------------------------------------------------------------- main
def main():
    M = manifests()
    rec_sweep, rec_cat, rec_a = [], [], []
    for lang in ("Hindi", "Tamil"):
        say("=" * 100)
        say(f"{lang.upper()}")
        say("=" * 100)
        ears = {e: load_ear(e, lang) for e in EARS[lang]}
        missing = [e for e, v in ears.items() if v is None]
        ears = {e: v for e, v in ears.items() if v is not None}
        if missing:
            say(f"  NOT YET DUMPED (left out): {', '.join(missing)}")
        cur = CURRENT[lang]

        # clip-level tables per set with one score column per (ear, recipe)
        tabs, nfall = {}, {}
        for st in ("D1", "D2", "T1", "T2"):
            man = M[st][M[st].language == lang][["clip_id", "src", "cluster", "var", "sub", "edit_types"]]
            for ear, E in ears.items():
                for fname, frac in FRACS:
                    for mn in MINS:
                        if fname == "mean" and mn != 1:
                            continue
                        sc, nf = clip_scores(E, st, frac, mn)
                        man = man.assign(**{f"{ear}|{fname}|{mn}": man.clip_id.map(sc)})
                        nfall[(ear, st)] = nf
            for sub in sorted(man["sub"].unique()):
                tabs[(st, sub)] = Clustered(man[man["sub"] == sub])
        for (ear, st), nf in sorted(nfall.items()):
            if nf:
                say(f"  note: {ear} {st}: {nf} clips with no checked sound got the neutral fallback")
        col0 = lambda ear: f"{ear}|{R0[0]}|{R0[1]}"
        colmean = lambda ear: f"{ear}|mean|1"

        # ---- reproduction check against the earlier experiments (same audio, same recipe)
        say("\nReproduction check (must equal the earlier experiments):")
        ref = {("Hindi", "T2", "xnpx", "R0"): 0.550, ("Hindi", "T2", "ic", "mean"): 0.581,
               ("Tamil", "T2", "mms", "R0"): 0.565, ("Tamil", "T2", "ic", "mean"): 0.542,
               ("Hindi", "T1", "xnpx", "R0"): 0.669, ("Hindi", "T1", "ic", "mean"): 0.800,
               ("Tamil", "T1", "mms", "R0"): 0.656, ("Tamil", "T1", "ic", "mean"): 0.834}
        for (lg, st, ear, rc), want in ref.items():
            if lg != lang or ear not in ears:
                continue
            sub = "fleurs" if st == "T1" else "all"
            got = tabs[(st, sub)].measure(col0(ear) if rc == "R0" else colmean(ear))
            say(f"  {st} {sub:6} {ear:5} {rc:4}: {got:.3f} (earlier {want:.3f})  {'OK' if abs(got - want) < 0.0015 else 'MISMATCH'}")

        # ---- 3a ear choice
        say("\n3a. WHICH EAR? Recipe R0 (worst 10%, min 3) for every ear. Choose on D2 (dev); the rest is reported.")
        hdr = f"  {'ear':18}{'D1 dev':>9}{'D2 dev':>9}{'T1 fleurs':>11}{'T1 human':>10}{'T2':>8}{'T2 k3':>8}{'T4 wordID':>11}{'Kathbath wID':>14}"
        say(hdr)
        wids = {e: wordid_table(ears.get(e), lang, e) for e in EARS[lang]}
        for ear in ears:
            c = col0(ear)
            kh = wids[ear].get("KH" if lang == "Hindi" else "T5")
            t4 = wids[ear].get("T4")
            khs = f"{kh.correct.mean():.3f}" + ("*" if ear == "ic" else " ") if kh is not None else "-"
            vals = [tabs[("D1", "all")].measure(c), tabs[("D2", "all")].measure(c), tabs[("T1", "fleurs")].measure(c),
                    tabs[("T1", "human")].measure(c), tabs[("T2", "all")].measure(c), tabs[("T2", "all")].measure(c, "k3")]
            say(f"  {NAME[ear]:18}" + "".join(f"{v:9.3f}" if i < 2 else (f"{v:11.3f}" if i == 2 else (f"{v:10.3f}" if i == 3 else f"{v:8.3f}"))
                                         for i, v in enumerate(vals))
                + (f"{t4.correct.mean():11.3f}" if t4 is not None else f"{'-':>11}") + f"{khs:>14}")
            rec_a.append(dict(language=lang, ear=ear, D1=vals[0], D2=vals[1], T1_fleurs=vals[2], T1_human=vals[3],
                              T2=vals[4], T2_k3=vals[5], T4_wordid=t4.correct.mean() if t4 is not None else np.nan,
                              kathbath_wordid=kh.correct.mean() if kh is not None else np.nan, params_M=PARAMS_M[ear]))
        say("  (* IndicConformer was trained on Kathbath: leaked)")
        best = max(ears, key=lambda e: tabs[("D2", "all")].measure(col0(e)))
        choice, why = best, f"best D2 one-error AUC"
        say(f"\n  Differences vs the current ear ({NAME[cur]}), 95% CI:" if cur in ears else "")
        for ear in ears:
            if ear == cur or cur not in ears:
                continue
            parts = []
            for st, sub, k in (("D2", "all", "k1"), ("T1", "fleurs", "k1"), ("T2", "all", "k1"), ("T2", "all", "k3")):
                pt, lo, hi = tabs[(st, sub)].ci(col0(ear), k, other=col0(cur))
                parts.append(f"{st}{'' if k == 'k1' else ' k3'} {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            if "T4" in wids[ear] and "T4" in wids[cur]:
                pt, lo, hi = wid_diff(wids[ear]["T4"], wids[cur]["T4"])
                parts.append(f"T4 wID {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                if ear == best and hi < 0:
                    choice, why = cur, f"{NAME[best]} wins D2 but loses T4 word ID (CI excludes 0): overruled"
            say(f"  {NAME[ear]:18} " + ";  ".join(parts))
        if cur in ears and best != cur:
            pt, lo, hi = tabs[("D2", "all")].ci(col0(best), other=col0(cur))
            if lo <= 0:
                why += f" (note: its D2 lead {pt:+.3f} has a CI [{lo:+.3f}, {hi:+.3f}] that includes 0)"
        say(f"\n  DECISION 3a ({lang}): {NAME[choice]} -- {why}.")
        if len(ears) < len(EARS[lang]):
            say("  (PROVISIONAL: not every ear is dumped yet)")

        # ---- 3b sweep
        say("\n3b. WHICH PERCENTAGE? Dev objective = mean(D1, D2) one-error AUC; test = T1 FLEURS and T2.")
        for ear in ears:
            res = []
            for fname, _ in FRACS:
                for mn in MINS:
                    if fname == "mean" and mn != 1:
                        continue
                    c = f"{ear}|{fname}|{mn}"
                    d1, d2 = tabs[("D1", "all")].measure(c), tabs[("D2", "all")].measure(c)
                    t1, t2 = tabs[("T1", "fleurs")].measure(c), tabs[("T2", "all")].measure(c)
                    t1h, t2k3 = tabs[("T1", "human")].measure(c), tabs[("T2", "all")].measure(c, "k3")
                    res.append(dict(language=lang, ear=ear, frac=fname, min=mn, D1=d1, D2=d2, dev=(d1 + d2) / 2, T1=t1, T2=t2,
                                    T1_human=t1h, T2_k3=t2k3))
            res = pd.DataFrame(res)
            rec_sweep.append(res)
            r0 = res[(res.frac == R0[0]) & (res["min"] == R0[1])].iloc[0]
            top = res.loc[res.dev.idxmax()]
            win = r0 if top.dev - r0.dev <= 0.0005 else top
            say(f"  {NAME[ear]}: dev winner {win.frac}/min{win['min']} (dev {win.dev:.3f} = D1 {win.D1:.3f} / D2 {win.D2:.3f}; "
                f"R0 dev {r0.dev:.3f} = D1 {r0.D1:.3f} / D2 {r0.D2:.3f})")
            if (win.frac, win["min"]) != R0:
                cw = f"{ear}|{win.frac}|{win['min']}"
                for st, sub, k in (("T1", "fleurs", "k1"), ("T1", "human", "k1"), ("T2", "all", "k1"), ("T2", "all", "k3")):
                    pt, lo, hi = tabs[(st, sub)].ci(cw, k, other=col0(ear))
                    say(f"      on test {st} {sub} {k}: {win.frac}/min{win['min']} - R0 = {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            say("      " + "  ".join(f"{r.frac}/m{getattr(r, 'min')}:{r.dev:.3f}" for r in res.itertuples() if r.min == 3 or r.frac == "mean"))

        # ---- 3c categories
        say("\n3c. ERRORS BY CATEGORY (recipe R0). One-error AUC by the type of the error; word ID by pair type.")
        for ear in ears:
            for st, sub in (("D2", "all"), ("T2", "all"), ("T1", "fleurs")):
                t = tabs[(st, sub)]
                types = sorted(x for x in t.df[t.df["var"] == "k1"].edit_types.unique() if x)
                cells = []
                for ty in types:
                    n = int(((t.df["var"] == "k1") & (t.df.edit_types == ty)).sum())
                    v = t.measure(col0(ear), types=ty)
                    rec_cat.append(dict(language=lang, ear=ear, set=st, measure="AUC k1", type=ty, n=n, value=v))
                    cells.append(f"{ty} {v:.2f} (n={n})")
                say(f"  {NAME[ear]:18} {st:3} " + "; ".join(cells))
            for st, d in wids[ear].items():
                cells = []
                for ty, g in d.groupby("type"):
                    rec_cat.append(dict(language=lang, ear=ear, set=st, measure="word ID", type=ty, n=len(g), value=g.correct.mean()))
                    cells.append(f"{ty} {g.correct.mean():.2f} (n={len(g)})")
                say(f"  {NAME[ear]:18} {st:3} word ID: " + "; ".join(cells) + f"; ties {d.tie.mean():.1%}")

        # ---- 3d controlled comparisons
        if cur in ears:
            say(f"\n3d. CONTROLLED COMPARISONS, same ear ({NAME[cur]}), same audio.")
            for st, sub, k in (("D2", "all", "k1"), ("T2", "all", "k1"), ("T2", "all", "k3"), ("T1", "fleurs", "k1"), ("T1", "human", "k1")):
                pt, lo, hi = tabs[(st, sub)].ci(col0(cur), k, other=colmean(cur))
                say(f"  worst-10% minus plain mean, {st} {sub} {k}: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            r = ears[cur]["rows"]
            for st in ("T4", "D3"):
                x = r[(r.set == st) & r.word_method.notna() & (r.word_method != "")]
                if not len(x):
                    continue
                old_ok = x.word_method.isin(["exact", "prefix"])
                say(f"  word matching, {st}: {len(x)} pair rows; found by the old prefix swap {old_ok.mean():.1%}; "
                    f"methods {x.word_method.value_counts().to_dict()}")
            if "T4" in wids[cur]:
                d = wids[cur]["T4"]
                r4 = r[r.set == "T4"].merge(pd.read_csv(R / "pronunciation_data_v2/data/t4_manifest.csv", dtype=str,
                                                        keep_default_na=False)[["clip_id", "item"]], on="clip_id")
                old = d.correct.to_numpy() & r4.word_method.isin(["exact", "prefix"]).to_numpy()
                pt, lo, hi = wid_diff(d, d.assign(correct=old))
                say(f"  T4 word ID, robust matching {d.correct.mean():.3f} vs old prefix swap {old.mean():.3f}: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            say("  Not here: 'minus PS-contrast rivals' (needs a CTC re-run with all-letter rivals).")

        for ear in ears:
            for st, d in wids[ear].items():
                m, lo, hi = wid_ci(d)
                say(f"  word ID {NAME[ear]:18} {st}: {m:.3f} [{lo:.3f}, {hi:.3f}] (n={len(d)}){'  LEAKED' if ear == 'ic' and st in ('KH', 'T5') else ''}")
        say("")

    pd.DataFrame(rec_a).to_csv(OUT / "ear_choice.csv", index=False)
    pd.concat(rec_sweep).to_csv(OUT / "sweep.csv", index=False)
    pd.DataFrame(rec_cat).to_csv(OUT / "categories.csv", index=False)
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("wrote results/summary.txt, ear_choice.csv, sweep.csv, categories.csv")


if __name__ == "__main__":
    main()
