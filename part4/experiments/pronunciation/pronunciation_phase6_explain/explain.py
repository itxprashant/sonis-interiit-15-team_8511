#!/usr/bin/env python3
"""Phase 6 of docs/pronunciation_roadmap.md: are the explanation flags right? Measured on stored phase-2 dumps.

Flags are rebuilt with the package rule (pronunciation/models.py): sounds with GOP < -2 (EXPLAIN_GOP), worst first,
at most 3 (EXPLAIN_TOP), not within 2 positions of either end (EDGE; the end side uses the last DUMPED position,
which is at most as long as the symbol string, so the edge rule here is slightly stricter than the package).
Where the error is: the word(s) that differ between the clean text and the erroneous text.
  D2/T2 (error in the AUDIO, MMS-TTS spoke the erroneous text; the scored text is clean)  <- primary
  D1/T1 (error written into the TEXT, audio is clean)                                      <- secondary
Measures, on clips with known errors (k1 = one error, k3 = three):
  coverage  share of erroneous clips with at least one flag
  Hit@1     the top flag is in an error word (all erroneous clips; no flag = miss)
  Hit@3     an error word is among the flags
  Hit@1-no-threshold  the single worst sound (no GOP threshold) is in an error word: localisation alone, fair
            across ears whose GOP scales differ (added after the first run, which showed very different flag rates)
  chance    random-sound baseline: share of the clip's checked sounds that lie in error words (per clip, averaged);
            also 1/words and 3/words as in the roadmap
  contrast  among Hit@1 clips with one error: the top flag's contrast type equals the edit type
            (chance = 1 / number of contrast types checked in that word)
  false alarms  on correct audio with correct text (k0 of D2/T2/T1): share of clips with >= 1 flag, flags per clip
Time accuracy is NOT measured: the flagged time span comes from the same CTC alignment used to locate the word, so
it would only check itself. An independent check needs a separate aligner or hand-marked times.
95% CIs: bootstrap over sentences (1000, seed 0).
  .venv/bin/python explain.py  -> results/summary.txt, results/per_clip.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent.parent
DUMP = R / "pronunciation_phase2_dump/results"
OUT = Path(__file__).resolve().parent / "results"
sys.path.insert(0, str(R / "TTSCOMP"))
from pronunciation.gop_core import base_text  # noqa: E402

GOP_T, TOP, EDGE, B = -2.0, 3, 2, 1000
EARS = {"Hindi": ["xnpx", "ic", "vak"], "Tamil": ["mms", "ic", "vak"]}
NAME = {"xnpx": "xnpx phonemes", "mms": "MMS-1b letters", "ic": "IndicConformer", "vak": "Vakyansh letters"}


def diff_words(a, b):
    wa, wb = base_text(a).split(), base_text(b).split()
    if len(wa) != len(wb):
        return None
    return [i for i, (x, y) in enumerate(zip(wa, wb)) if x != y]


def truth():
    """clip rows: set, clip_id, language, cluster, var, edit_types, err (list of word indexes)."""
    out = []
    d1 = pd.read_csv(R / "pronunciation_data_v2/data/d1_manifest.csv", dtype=str, keep_default_na=False)
    t1 = pd.read_csv(R / "pronunciation_baseline_unseen/data/manifest.csv", dtype=str, keep_default_na=False)
    for st, m, var, clu in (("D1", d1, "variant", "group"), ("T1", t1, "variant", "group")):
        k0 = m[m[var] == "k0"].set_index("src").text
        for r in m.itertuples(index=False):
            v = getattr(r, var)
            err = [] if v == "k0" else diff_words(k0[r.src], r.text)
            sub = "human" if st == "T1" and not r.set.endswith("fleurs") else "fleurs" if st == "T1" else "all"
            out.append(dict(set=st, sub=sub, clip_id=r.clip_id, language=r.language,
                            cluster=getattr(r, clu) if sub != "human" else r.src, var=v, edit_types=r.edit_types, err=err))
    d2 = pd.read_csv(R / "pronunciation_data_v2/data/d2_manifest.csv", dtype=str, keep_default_na=False)
    sen = pd.read_csv(R / "pronunciation_data_v2/data/d2_sentences.csv", dtype=str, keep_default_na=False).set_index("src")
    bad = 0
    for r in d2.itertuples(index=False):
        v = r.audio_variant
        err = [] if v == "k0" else [int(x) for x in r.error_words.split()]
        if v != "k0":
            chk = diff_words(sen.loc[r.src, "k0"], sen.loc[r.src, v])
            bad += chk is None or sorted(set(chk)) != sorted(set(err))
        out.append(dict(set="D2", sub="all", clip_id=r.clip_id, language=r.language, cluster=r.group, var=v,
                        edit_types=r.edit_types, err=sorted(set(err))))
    t2 = pd.read_csv(R / "pronunciation_audio_errors/data/manifest.csv", dtype=str, keep_default_na=False)
    t1fl = t1[t1.set.str.endswith("fleurs")].set_index(["src", "variant"]).text
    for r in t2.itertuples(index=False):
        v = r.audio_variant
        err = [] if v == "k0" else diff_words(r.text, t1fl[(r.src, v)])
        out.append(dict(set="T2", sub="all", clip_id=r.clip_id, language=r.language, cluster=r.src, var=v,
                        edit_types=r.edit_types, err=err))
    return pd.DataFrame(out), bad


def flags_of(g):
    lo, hi = EDGE, g.pos.max() - EDGE
    f = g[(g.gop < GOP_T) & (g.pos >= lo) & (g.pos <= hi)].sort_values("gop").head(TOP)
    return f


def per_clip(T, ear, lang):
    s = pd.read_csv(DUMP / f"{ear}_{lang}_sounds.csv.gz", usecols=["set", "clip_id", "pos", "word_idx", "type", "gop"])
    s = s[s.set.isin(["D1", "D2", "T1", "T2"])]
    rows = []
    groups = dict(tuple(s.groupby(["set", "clip_id"], sort=False)))
    for r in T[T.language == lang].itertuples(index=False):
        g = groups.get((r.set, r.clip_id))
        if g is None or r.err is None:
            continue
        f = flags_of(g)
        err = set(r.err)
        nw = int(g.word_idx.max()) + 1
        d = dict(set=r.set, sub=r.sub, clip_id=r.clip_id, cluster=r.cluster, var=r.var, ear=ear, n_flags=len(f),
                 n_words=nw)
        if r.var != "k0":
            ins = g.word_idx.isin(err)
            fw = f.word_idx.tolist()
            w0 = g[(g.pos >= EDGE) & (g.pos <= g.pos.max() - EDGE)].sort_values("gop").word_idx.head(1).tolist()
            d.update(hit1_rank=bool(w0) and w0[0] in err, hit1=bool(fw) and fw[0] in err, hit3=any(w in err for w in fw),
                     chance_sound=float(ins.mean()), chance_w1=min(1, len(err) / nw), chance_w3=min(1, 3 * len(err) / nw))
            if r.var == "k1" and d["hit1"]:
                types = g[g.word_idx.isin(err)].type.unique()
                d.update(right_type=f.iloc[0].type == r.edit_types, chance_type=1 / len(types))
        rows.append(d)
    return pd.DataFrame(rows)


def boot(df, col, seed=0):
    d = df.dropna(subset=[col])
    if d.empty:
        return np.nan, np.nan, np.nan
    m = d.groupby("cluster")[col].agg(["sum", "count"])
    s, c = m["sum"].to_numpy(float), m["count"].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(m), (B, len(m)))
    bs = s[idx].sum(1) / c[idx].sum(1)
    return s.sum() / c.sum(), *np.percentile(bs, [2.5, 97.5])


def fmt(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]" if not np.isnan(t[0]) else "-"


def main():
    T, bad = truth()
    L = [__doc__.strip(), "", f"Check: D2 error_words agree with the text diff on all erroneous rows: {'yes' if bad == 0 else f'NO ({bad} rows)'}",
         f"Erroneous rows whose error word could not be located (dropped): {int(T.err.isna().sum())}", ""]
    allc = []
    for lang in ("Hindi", "Tamil"):
        L += ["=" * 100, lang.upper(), "=" * 100]
        for ear in EARS[lang]:
            P = per_clip(T, ear, lang)
            allc.append(P.assign(language=lang))
            L.append(f"\n{NAME[ear]}")
            for st, sub in (("D2", "all"), ("T2", "all"), ("D1", "all"), ("T1", "fleurs"), ("T1", "human")):
                for k in ("k1", "k3"):
                    e = P[(P.set == st) & (P["sub"] == sub) & (P["var"] == k)]
                    if e.empty:
                        continue
                    cov = boot(e.assign(c=(e.n_flags > 0).astype(float)), "c")
                    L.append(f"  {st} {sub:6} {k} n={len(e):4}  coverage {cov[0]:.2f}  Hit@1 {fmt(boot(e.assign(h=e.hit1.astype(float)), 'h'))}"
                             f"  Hit@3 {fmt(boot(e.assign(h=e.hit3.astype(float)), 'h'))}"
                             f"  Hit@1-no-threshold {fmt(boot(e.assign(h=e.hit1_rank.astype(float)), 'h'))}"
                             f"  chance(sound) {e.chance_sound.mean():.3f}  chance(1/w) {e.chance_w1.mean():.3f}  (3/w) {e.chance_w3.mean():.3f}")
                    if k == "k1" and "right_type" in e:
                        rt = e.dropna(subset=["right_type"])
                        if len(rt):
                            L.append(f"  {'':12}   right contrast | Hit@1: {fmt(boot(rt.assign(h=rt.right_type.astype(float)), 'h'))}"
                                     f" (n={len(rt)}), chance {rt.chance_type.mean():.3f}")
            for st, sub in (("D2", "all"), ("T2", "all"), ("T1", "fleurs"), ("T1", "human")):
                c = P[(P.set == st) & (P["sub"] == sub) & (P["var"] == "k0")]
                if len(c):
                    L.append(f"  false alarms, clean {st} {sub:6} n={len(c):4}: clips with a flag {(c.n_flags > 0).mean():.3f}, "
                             f"flags per clip {c.n_flags.mean():.2f}")
    pd.concat(allc).to_csv(OUT / "per_clip.csv", index=False)
    (OUT / "summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
