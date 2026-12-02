#!/usr/bin/env python3
"""Why is Hindi word ID weak on TTS audio (T4 0.595)? Written 29 Nov 2026, after the freeze; changes nothing.

T4 Hindi: 100 items, each a FLEURS test sentence spoken by MMS-TTS twice: with the sentence's own word (target) and
with its real-word PS-contrast partner. margin = LL(sentence with target) - LL(sentence with partner), from the
stored phase-2 rows (positive = the scorer answers target).
  1. Was the TTS input / audio actually different for the two versions? (identical input = unanswerable item)
  2. Accuracy by contrast type and by what the TTS said.
  3. Does the partner audio move the margin toward the partner (margin(target audio) > margin(partner audio))?
  ../TTSCOMP/pronunciation/.venv/bin/python t4_hindi_diag.py   -> results/summary.txt, results/t4_hindi_diag.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from transformers import VitsTokenizer

HERE = Path(__file__).resolve().parent
R = HERE.parent
(HERE / "results").mkdir(exist_ok=True)
t4 = pd.read_csv(R / "pronunciation_data_v2/data/t4_manifest.csv", dtype=str, keep_default_na=False)
items = pd.read_csv(R / "pronunciation_data_v2/data/t4_items.csv", dtype=str, keep_default_na=False).set_index("item")
tok = VitsTokenizer.from_pretrained("facebook/mms-tts-hin", revision="1d83b223ec78e30b944f7d96bd117eb3d7023303")
h = t4[t4.language == "Hindi"].copy()
for e in ("ic", "xnpx"):
    r = pd.read_csv(R / f"pronunciation_phase2_dump/results/{e}_Hindi_rows.csv")
    r = r[r.set == "T4"].set_index("clip_id").margin.astype(float)
    h[f"m_{e}"] = h.clip_id.map(r)
    h[f"ok_{e}"] = np.where(h.said == "target", h[f"m_{e}"] > 0, h[f"m_{e}"] < 0)
same_in, same_au = {}, {}
for it, g in h.groupby("item"):
    i = items.loc[it]
    same_in[it] = tok(i.text).input_ids == tok(i.text_partner).input_ids
    w1, _ = sf.read(R / "pronunciation_data_v2/data" / g[g.said == "target"].audio_path.iloc[0])
    w2, _ = sf.read(R / "pronunciation_data_v2/data" / g[g.said == "contrast"].audio_path.iloc[0])
    same_au[it] = len(w1) == len(w2) and np.allclose(w1, w2)
out = [__doc__.strip(), "",
       f"1. items with identical TTS input: {sum(same_in.values())} of {len(same_in)}; identical audio: {sum(same_au.values())}"]
for e in ("ic", "xnpx"):
    out.append(f"\n== {e}")
    out.append("2. accuracy by type and by what the TTS said:\n" +
               h.groupby(["type", "said"])[f"ok_{e}"].mean().unstack().round(2).to_string())
    w = h.pivot_table(index=["item", "type"], columns="said", values=f"m_{e}").reset_index()
    w["d"] = w["target"] - w["contrast"]
    out.append(f"3. partner audio moves the margin toward the partner in {(w.d > 0).mean():.0%} of items; by type: "
               f"{w.groupby('type').d.apply(lambda s: round(float((s > 0).mean()), 2)).to_dict()}; median margin "
               f"target audio {w.target.median():.1f} / partner audio {w.contrast.median():.1f}; accuracy "
               f"{h.groupby('said')[f'ok_{e}'].mean().round(2).to_dict()}")
(HERE / "results/summary.txt").write_text("\n".join(out) + "\n")
h.to_csv(HERE / "results/t4_hindi_diag.csv", index=False)
print("\n".join(out))
