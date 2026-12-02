#!/usr/bin/env python3
"""Four-way comparison on our experiments (written 29 Nov 2026; re-reports, chooses nothing).

  current   frozen option C: Hindi IndicConformer, Tamil MMS-1b letters; single worst sound (worst1)
  old       earlier system: Hindi xnpx phonemes, Tamil MMS-1b letters; worst 10% (min 3 sounds)
  IC base   declared baseline: IndicConformer CTC GOP, mean of sigmoid(GOP) (baselines/pron_indicconformer_gop)
  MMS base  midterm baseline: MMS-1b-all ASR round trip, 1 - CER; word in transcript (baselines/pron_mms_roundtrip),
            scored here with that module's own normalize / cer / predict_word on transcripts from transcribe.py

GOP methods come from the stored phase-2 GOPs (../pronunciation_phase2_dump/results). Measures and bootstrap exactly
as ../pronunciation_phase3_studies/studies.py (1,000, seed 0; clusters = sentences / clips / items / speakers):
  one-error AUC on D2 (dev, MMS-TTS spoken errors), T1 FLEURS and T1 our speakers (errors written into the text),
  T2 (MMS-TTS spoken errors, 1 and 3 errors); word ID accuracy on T4 (TTS speaks the word or its partner; 'unclear'
  and ties count as wrong) and on real Kathbath speech (KH Hindi, T5 Tamil; GOP methods only);
  human > TTS on our Part 4 set (D3): share of (text, TTS system) pairs where the human clip scores higher (ties 1/2),
  95% CI over texts. A proxy for listener agreement, assuming listeners rate the human highest.
  ../TTSCOMP/pronunciation/.venv/bin/python compare.py   -> results/four_way.{txt,csv}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R / "pronunciation_phase3_studies"))
sys.path.insert(0, str(R / "TTSCOMP"))
from studies import B, Clustered, clip_scores, load_ear, manifests, wid_ci, wordid_table  # noqa: E402
from baselines.pron_mms_roundtrip import cer, normalize, predict_word  # noqa: E402

GOP = {"Hindi": {"current": ("ic", 0.0, 1), "old": ("xnpx", 0.10, 3), "IC base": ("ic", 1.0, 1)},
       "Tamil": {"current": ("mms", 0.0, 1), "old": ("mms", 0.10, 3), "IC base": ("ic", 1.0, 1)}}
METHODS = ["current", "old", "IC base", "MMS base"]
TR = pd.read_csv(HERE / "results/transcripts.csv", dtype=str, keep_default_na=False) if (HERE / "results/transcripts.csv").exists() else None


def rt_scores(man, st):
    if TR is None:
        return pd.Series(np.nan, index=man.index)
    t = TR[TR.set == st].set_index(["language", "audio_path"]).transcript
    out = []
    for r in man.itertuples(index=False):
        tr = t.get((r.language, r.audio_path))
        out.append(np.nan if tr is None or str(tr).startswith("__ERROR__") else max(0.0, 1.0 - cer(normalize(tr), normalize(r.text))))
    return pd.Series(out, index=man.index)


def fmt(x):
    return "   n/a           " if x is None or np.isnan(x[0]) else f"{x[0]:.3f} [{x[1]:.2f}, {x[2]:.2f}]"


M = manifests()
M["D3"] = pd.read_csv(R / "pronunciation_data_v2/data/d3_manifest.csv", dtype=str, keep_default_na=False)
T4 = pd.read_csv(R / "pronunciation_data_v2/data/t4_manifest.csv", dtype=str, keep_default_na=False)
out, rec = [__doc__.strip(), ""], []
for lang in ("Hindi", "Tamil"):
    ears = {e: load_ear(e, lang) for e in {v[0] for v in GOP[lang].values()}}
    res = {}
    # one-error AUCs
    for st, sub, k, label in (("D2", "all", "k1", "D2 dev, spoken error"), ("T1", "fleurs", "k1", "T1 FLEURS, text error"),
                              ("T1", "human", "k1", "T1 our speakers, text error"), ("T2", "all", "k1", "T2 spoken error, 1"),
                              ("T2", "all", "k3", "T2 spoken errors, 3")):
        full = M[st][M[st].language == lang]
        man = full[full["sub"] == sub][["clip_id", "src", "cluster", "var", "sub", "edit_types", "language", "audio_path", "text"]].copy()
        for name, (e, fr, mn) in GOP[lang].items():
            sc, _ = clip_scores(ears[e], st, fr, mn)
            man[name] = man.clip_id.map(sc)
        man["MMS base"] = rt_scores(man, st)
        t = Clustered(man)
        res[label] = {m: (t.ci(m, k) if man[m].notna().all() else None) for m in METHODS}
    # word ID T4
    t4 = T4[T4.language == lang]
    for name, (e, _, _) in list(GOP[lang].items()):
        res.setdefault("T4 word ID (TTS)", {})[name] = wid_ci(wordid_table(ears[e], lang, e)["T4"])
    if TR is not None:
        t = TR[TR.set == "T4"].set_index(["language", "audio_path"]).transcript
        d = t4.assign(pw=[predict_word(t.get((r.language, r.audio_path), ""), r.target_word, r.contrast) for r in t4.itertuples()])
        d["correct"] = np.where(d.said == "target", d.pw == d.target_word, d.pw == d.contrast)
        res["T4 word ID (TTS)"]["MMS base"] = wid_ci(d.assign(cluster=d["item"])[["cluster", "correct"]])
        res["T4 word ID (TTS)"]["MMS base unclear"] = float((d.pw == "unclear").mean())
    kh = "KH" if lang == "Hindi" else "T5"
    for name, (e, _, _) in GOP[lang].items():
        w = wordid_table(ears[e], lang, e)
        res.setdefault(f"{kh} word ID (real speech)", {})[name] = wid_ci(w[kh]) if kh in w else None
    res[f"{kh} word ID (real speech)"]["MMS base"] = None
    # D3 human > TTS
    d3 = M["D3"][M["D3"].language == lang].copy()
    for name, (e, fr, mn) in GOP[lang].items():
        sc, _ = clip_scores(ears[e], "D3", fr, mn)
        d3[name] = d3.clip_id.map(sc)
    d3["MMS base"] = rt_scores(d3, "D3")
    texts = d3.text_id.unique()
    rng = np.random.default_rng(0)
    draws = [rng.choice(texts, len(texts)) for _ in range(B)]
    lab = "D3 human > TTS (same text)"
    res[lab] = {}
    for m in METHODS:
        if d3[m].isna().any():
            res[lab][m] = None
            continue
        w = d3.pivot_table(index="text_id", columns="system_id", values=m)
        tts = [c for c in w.columns if c != "human"]
        per = pd.Series({tx: np.mean([(w.loc[tx, "human"] > w.loc[tx, c]) + 0.5 * (w.loc[tx, "human"] == w.loc[tx, c]) for c in tts]) for tx in w.index})
        bs = [per.loc[dr].mean() for dr in draws]
        res[lab][m] = (per.mean(), *np.percentile(bs, [2.5, 97.5]))
    name_of = {"current": "IC worst1" if lang == "Hindi" else "MMS worst1", "old": "xnpx worst10" if lang == "Hindi" else "MMS worst10"}
    out.append(f"== {lang}: current = {name_of['current']}, old = {name_of['old']}, IC base = IC mean, MMS base = ASR round trip")
    out.append(f"  {'measure':30}" + "".join(f"{m:>22}" for m in METHODS))
    for label, v in res.items():
        out.append(f"  {label:30}" + "".join(f"{fmt(v.get(m)):>22}" for m in METHODS))
        for m in METHODS:
            x = v.get(m)
            rec.append(dict(language=lang, measure=label, method=m, value=None if x is None else x[0],
                            lo=None if x is None else x[1], hi=None if x is None else x[2]))
    if "MMS base unclear" in res["T4 word ID (TTS)"]:
        out.append(f"  (MMS base answers 'unclear' on {res['T4 word ID (TTS)']['MMS base unclear']:.0%} of T4 items; counted wrong, as the PS scores it)")
    out.append("")
(HERE / "results/four_way.txt").write_text("\n".join(out) + "\n")
pd.DataFrame(rec).round(4).to_csv(HERE / "results/four_way.csv", index=False)
print("\n".join(out[out.index("") + 1:]))
