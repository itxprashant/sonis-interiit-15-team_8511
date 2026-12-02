#!/usr/bin/env python3
"""RESULTS.md of the emotion-arm listening folder (results/listen_softprompt_emotion_omni), from per-clip scores only.

  python viz/report_softprompt_emotion.py

Sources (all per clip): the showcase scores in results/listen_softprompt_emotion_omni/showcase_details/, and the v4
scores in results/eval_omni_v4/{base,a_emo_final}/details*.csv (full 360-item runs and the 5-per-direction listening
runs). Means with 95 % percentile-bootstrap CIs (common.boot, 1000 resamples) where n >= 20; paired differences on
the same items. Objective metrics only.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import RESULTS, boot  # noqa: E402
from viz.listen_softprompt_emotion import SYSTEMS  # noqa: E402

OUT = RESULTS / "listen_softprompt_emotion_omni"
LAB = {s: f"{k} {lab}" for k, (lab, s) in enumerate(SYSTEMS, 1)}
ORDER = {s: k for k, (_, s) in enumerate(SYSTEMS)}
M = ["cer", "sim", "ecapa", "ecapa_nat", "lid_tgt"]
EMOS = ["neutral", "happy", "sad", "angry", "fearful", "surprised", "disgusted"]
PAIRS = [("a_emo_final/mix_emo", "base/mix_emo", "training (soft prompts), emotion prompts, base Seed-VC"),
         ("a_emo_final/mix_emo_ws", "base/mix_emo_ws", "training, emotion prompts, B-ws"),
         ("a_emo_final/mix_emo_it", "base/mix_emo_it", "training, emotion prompts, B-it"),
         ("a_emo_final/mix_emo_ez", "base/mix_emo_ez", "training, emotion prompts, EZ-VC"),
         ("base/mix_emo", "base/zs", "zero-shot cascade (emotion prompts) vs no cascade"),
         ("a_emo_final/mix_emo", "a_emo_final/mix", "emotion prompts vs plain pvc_mix, trained model")]


def load(paths):
    d = pd.concat([pd.read_csv(p) for p in paths])
    return d.drop_duplicates(["system", "key"], keep="last")


def cell(x, ci):
    m = x.mean()
    if ci and len(x) >= 20:
        _, lo, hi = boot(x)
        return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"
    return f"{m:.3f}"


def table(d, by, ci=True):
    rows = []
    for keys, g in d.groupby(by, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        r = dict(zip(by, keys))
        r["n"] = len(g)
        for m in M:
            if m in g:
                r[m] = cell(g[m].dropna(), ci and m in ("cer", "sim", "ecapa"))
        rows.append(r)
    t = pd.DataFrame(rows)
    if "system" in t:
        t["system"] = t["system"].map(lambda s: LAB.get(s, s))
    return md(t)


def md(t):
    cols = list(t.columns)
    return ("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
            + "".join("| " + " | ".join(str(r[c]) for c in cols) + " |\n" for _, r in t.iterrows()))


def paired(d, title):
    rows = []
    for a, b, what in PAIRS:
        A, B = d[d.system == a].set_index("key"), d[d.system == b].set_index("key")
        k = A.index.intersection(B.index)
        if not len(k):
            continue
        for t in ["hi", "ta", "en", "all"]:
            kk = k if t == "all" else k[A.loc[k, "tgt"] == t]
            if not len(kk):
                continue
            r = {"comparison": f"{LAB.get(a, a)} − {LAB.get(b, b)}", "what": what, "tgt": t, "n": len(kk)}
            for m in ["cer", "sim", "ecapa", "ecapa_nat"]:
                diff = (A.loc[kk, m] - B.loc[kk, m]).dropna()
                r[f"Δ{m}"] = cell(diff, True)
            rows.append(r)
    return f"### {title}\n\nNegative ΔCER / Δecapa_nat and positive Δsim / Δecapa are improvements.\n\n" + md(pd.DataFrame(rows))


def main():
    sc = load(sorted((OUT / "showcase_details").glob("details_*.csv")))
    sc = sc.sort_values(["system", "tgt"], key=lambda s: s.map(ORDER) if s.name == "system" else s)
    ev = load(sorted((RESULTS / "eval_omni_v4").glob("*/details*.csv")))
    ev = ev[ev.system.isin(LAB)]
    full = ev[ev.system.map(ev.groupby("system").size()) == 360].copy()
    from train.eval.listen_items import listen_items
    import json
    from common import ASSETS
    keys = {it["key"] for it in listen_items(json.loads((ASSETS / "v4" / "items.json").read_text()))}
    lis = ev[ev.key.isin(keys)].copy()
    for d in (full, lis):
        d.sort_values(["system", "tgt"], key=lambda s: s.map(ORDER) if s.name == "system" else s, inplace=True)

    out = ["# Soft-prompt OmniVoice, emotion-matched native prompts — results", "",
           "Emotion arm: OmniVoice with per-language deep soft prompts only (model frozen), trained 72k steps "
           "(`runs/a_emo/checkpoint-72000`, resumed from step 8000 after the folder move) on pvc prompts whose native part is "
           "Rasa speech in the emotion of the target sentence. Systems are numbered as on the listening page.", "",
           "**Metrics** (all objective; **no human listening test has been run**): CER = whisper-large-v3, language forced, "
           "PS normalisation (NFC → lowercase → strip punctuation → collapse whitespace); sim = WavLM-base-plus-sv cosine "
           "to the enrollment (PS speaker metric); ecapa = spkrec-ecapa-voxceleb cosine to the enrollment; ecapa_nat = "
           "ECAPA cosine to the native voice in the prompt (Rasa voice for the emotion prompts; leakage, lower is better); "
           "lid_tgt = MMS-LID-4017 posterior of the target language. Means, [95 % bootstrap CI] where n ≥ 20.", "",
           "**What these numbers cannot show:** whether the emotion is heard. No metric here measures emotion; the "
           "showcase exists to be listened to. Emotion labels of v4 sentences are text-only Qwen3-4B-Instruct-2507 guesses "
           "(68 % / 54 % accurate on Rasa Hindi / Tamil); the showcase uses the Rasa actors' own labels.", "",
           "Sources (per clip): `showcase_details/details_*.csv` (showcase); `../eval_omni_v4/{base,a_emo_final}/details*.csv` (v4).", ""]

    out += ["## 1. Emotion showcase (28 Rasa acted sentences: hi/ta × 7 emotions × female/male enrollee)", "",
            "Per system × target language (n = 14 each):", "", table(sc, ["system", "tgt"], ci=False),
            "Per system, both languages (n = 28):", "", table(sc, ["system"]),
            paired(sc, "Paired differences on the showcase items"), ""]
    piv = sc.pivot_table(index="system", columns="emotion", values="cer", aggfunc="mean", sort=False)
    piv = piv[[e for e in EMOS if e in piv.columns]].round(3).reset_index()
    piv["system"] = piv.system.map(LAB)
    out += ["### CER by emotion (n = 4 per cell: 2 languages × 2 enrollees — indicative only)", "", md(piv)]
    piv = sc.pivot_table(index="system", columns="emotion", values="ecapa", aggfunc="mean", sort=False)
    piv = piv[[e for e in EMOS if e in piv.columns]].round(3).reset_index()
    piv["system"] = piv.system.map(LAB)
    out += ["### ECAPA to the enrollment by emotion (n = 4 per cell)", "", md(piv)]

    out += ["## 2. Eval set v4, all 360 items (12 speakers × hi/ta/en targets × 10 sentences)", "",
            f"Systems scored on all 360: {', '.join(LAB[s] for s in full.system.unique())}. English targets have no Rasa "
            "voice, so their 'emotion' prompts are the plain Svarah prompts.", "",
            "Per system × target language (n = 120 each):", "", table(full, ["system", "tgt"]),
            paired(full, "Paired differences, all 360 items"), ""]
    if "emotion" in full:
        e = full[full.tgt != "en"].assign(label=lambda x: np.where(x.emotion.fillna("neutral") == "neutral",
                                                                   "neutral (Qwen)", "non-neutral (Qwen)"))
        out += ["### Hindi / Tamil targets split by the sentence's Qwen emotion label", "",
                table(e, ["system", "label"]), ""]

    out += ["## 3. Listening subset of v4 (45 items: 5 per direction), every system on the page", "",
            "Includes the systems not run on all 360 (zero-shot OmniVoice, EZ-VC). n = 15 per target language: "
            "indicative only.", "", table(lis, ["system", "tgt"], ci=False), table(lis, ["system"]),
            paired(lis, "Paired differences on the 45 listening items")]

    worst = sc.sort_values("cer", ascending=False).head(6)
    out += ["## 4. Highest-CER showcase outputs (target text vs what Whisper heard)", ""]
    out += [f"- {LAB[r.system]}, {r.key} ({r.emotion}): CER {r.cer:.3f}  \n  text: {r.text}  \n  heard: {r.hyp}"
            for _, r in worst.iterrows()]
    (OUT / "RESULTS.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"-> {OUT / 'RESULTS.md'} (showcase {len(sc)} rows, v4 full {len(full)}, listening {len(lis)})")


if __name__ == "__main__":
    main()
