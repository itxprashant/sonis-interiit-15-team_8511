#!/usr/bin/env python3
"""Speak the D2 and T4 texts with MMS-TTS (facebook/mms-tts-hin @ 1d83b223, mms-tts-tam @ e9cf59da; character
input, so a written error is spoken). All versions of one sentence use the same noise seed: same voice and
prosody, only the error differs. Every audio is later scored against the TRUE text.

  D2 -> data/d2_manifest.csv  (clip per sentence x {k0, k1, k3}; text = k0; error word positions kept)
  T4 -> data/t4_manifest.csv  (Part 4 rows: text = true sentence, target_word = spoken word, contrast = partner;
                               audio says the target (answer = target) or the partner (answer = contrast))
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import VitsModel, VitsTokenizer

TTS = {"Hindi": ("facebook/mms-tts-hin", "1d83b223ec78e30b944f7d96bd117eb3d7023303"),
       "Tamil": ("facebook/mms-tts-tam", "e9cf59dae34f0f51e3b1842876a658e4516f9fe4")}
D = Path("data")
(D / "tts").mkdir(parents=True, exist_ok=True)
models = {}


def speak(lang, text, seed, path):
    if path.exists():
        return
    if lang not in models:
        mid, rev = TTS[lang]
        models[lang] = (VitsTokenizer.from_pretrained(mid, revision=rev), VitsModel.from_pretrained(mid, revision=rev).eval())
    tok, model = models[lang]
    torch.manual_seed(seed)
    with torch.inference_mode():
        wav = model(**tok(text, return_tensors="pt")).waveform[0].numpy()
    wav = resample_poly(wav, 16000, model.config.sampling_rate).astype(np.float32)
    sf.write(path, wav, 16000, subtype="PCM_16")


seed_of = lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)

d2 = pd.read_csv(D / "d2_sentences.csv", dtype=str, keep_default_na=False)
rows = []
for n, r in enumerate(d2.itertuples(index=False), 1):
    for v in ("k0", "k1", "k3"):
        p = D / f"tts/{r.src}__{v}.wav"
        speak(r.language, getattr(r, v), seed_of(r.src), p)
        rows.append(dict(clip_id=f"{r.src}__audio_{v}", audio_path=f"tts/{r.src}__{v}.wav", language=r.language,
                         text=r.k0, reference_audio_path="", target_word="", contrast="", src=r.src, group=r.group,
                         audio_variant=v, edit_types={"k0": "", "k1": r.e1, "k3": r.e3}[v],
                         error_words={"k0": "", "k1": r.w1, "k3": r.w3}[v]))
    if n % 50 == 0:
        print(f"D2 {n}/{len(d2)} sentences", flush=True)
pd.DataFrame(rows).to_csv(D / "d2_manifest.csv", index=False)

t4 = pd.read_csv(D / "t4_items.csv", dtype=str, keep_default_na=False)
rows = []
for n, r in enumerate(t4.itertuples(index=False), 1):
    for said, text in (("target", r.text), ("contrast", r.text_partner)):
        p = D / f"tts/{r.item}__{said}.wav"
        speak(r.language, text, seed_of(r.item), p)
        rows.append(dict(clip_id=f"{r.item}__{said}", audio_path=f"tts/{r.item}__{said}.wav", language=r.language,
                         text=r.text, reference_audio_path="", target_word=r.spoken, contrast=r.partner,
                         item=r.item, said=said, answer=r.spoken if said == "target" else r.partner, type=r.type))
    if n % 50 == 0:
        print(f"T4 {n}/{len(t4)} items", flush=True)
pd.DataFrame(rows).to_csv(D / "t4_manifest.csv", index=False)
print("done")
