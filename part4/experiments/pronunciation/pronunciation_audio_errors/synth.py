#!/usr/bin/env python3
"""Mispronounced AUDIO with the text held fixed: the Part 4 situation (TTS says the word wrong, the
intended text is right). Design fixed before scoring:

  Sentences: 150 per language from the FLEURS test rows of ../pronunciation_baseline_unseen
             (chosen by SHA-256 of the clip id, not by content), with their true text (k0) and the
             same written-in errors (k1: 1 PS-contrast error, k3: 3 errors; seed 0).
  Audio:     MMS-TTS speaks k0, k1 and k3 (facebook/mms-tts-hin @ 1d83b223, mms-tts-tam @ e9cf59da,
             character input, so the written error is spoken). Same noise seed for the three versions
             of a sentence: same voice and prosody, only the error differs.
  Scoring:   every audio against the TRUE text (k0). The text never changes, so a scorer can only
             separate the versions by listening.
Writes data/audio/*.wav (16 kHz) and data/manifest.csv (Part 4 input format + src, audio_variant, edit_types).
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly

N = 150
TTS = {"Hindi": ("facebook/mms-tts-hin", "1d83b223ec78e30b944f7d96bd117eb3d7023303"),
       "Tamil": ("facebook/mms-tts-tam", "e9cf59dae34f0f51e3b1842876a658e4516f9fe4")}
D = Path("data")

src = pd.read_csv("../pronunciation_baseline_unseen/data/manifest.csv", dtype=str, keep_default_na=False)
src = src[src.set.isin(["H1_fleurs", "T1_fleurs"])]
w = src.pivot_table(index=["src", "language"], columns="variant", values=["text", "edit_types"], aggfunc="first")
w = pd.DataFrame({"src": [i[0] for i in w.index], "language": [i[1] for i in w.index],
                  "k0": w[("text", "k0")].values, "k1": w[("text", "k1")].values, "k3": w[("text", "k3")].values,
                  "e1": w[("edit_types", "k1")].values, "e3": w[("edit_types", "k3")].values})
w = w[w.k1.notna() & w.k3.notna()]
w["h"] = [hashlib.sha256(s.encode()).hexdigest() for s in w.src]

from transformers import VitsModel, VitsTokenizer  # noqa: E402

rows = []
for lang, (mid, rev) in TTS.items():
    tok = VitsTokenizer.from_pretrained(mid, revision=rev)
    model = VitsModel.from_pretrained(mid, revision=rev).eval()
    pick = w[w.language == lang].sort_values("h").head(N)
    for n, r in enumerate(pick.itertuples(index=False), 1):
        seed = int(r.h[:8], 16)
        for v in ("k0", "k1", "k3"):
            text = getattr(r, v)
            p = D / f"audio/{r.src}__{v}.wav"
            if not p.exists():
                torch.manual_seed(seed)
                with torch.inference_mode():
                    wav = model(**tok(text, return_tensors="pt")).waveform[0].numpy()
                wav = resample_poly(wav, 16000, model.config.sampling_rate).astype(np.float32)
                sf.write(p, wav, 16000, subtype="PCM_16")
            rows.append(dict(clip_id=f"{r.src}__audio_{v}", audio_path=f"audio/{r.src}__{v}.wav", language=lang,
                             text=r.k0, reference_audio_path="", target_word="", contrast="", src=r.src,
                             audio_variant=v, edit_types={"k0": "", "k1": r.e1, "k3": r.e3}[v]))
        if n % 25 == 0:
            print(f"{lang}: {n}/{len(pick)} sentences", flush=True)
pd.DataFrame(rows).to_csv(D / "manifest.csv", index=False)
print("wrote", len(rows), "rows")
