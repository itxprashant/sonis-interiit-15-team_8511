#!/usr/bin/env python3
"""Delivery test data with known ground truth. Design fixed before any measurement (28 Nov 2026).

Sentences: FLEURS (google/fleurs @ 70bb2e84, CC-BY-4.0) Hindi and Tamil, real read speech. DEV = validation split,
TEST = test split; 60 sentences per language per split, picked by SHA-256 of the FLEURS id among clips whose
text is pure script (no digits / Latin), does not end in '?', and lasts 3-15 s.

  P  pace, real speech: each sentence time-scaled with Praat overlap-add (pitch kept) to speed s in
     {0.80, 0.90, 1.00, 1.12, 1.25} (s = 1 also passes through Praat, so all versions share the processing), then
     padded: leading and trailing silence 0.2-1.0 s and one inserted pause 0.3-0.8 s at the quietest 10 ms of the
     middle third (sizes from the sentence's seed). Truth: speed s, relative to the same sentence.
  Q  question by pitch, real speech: each sentence resynthesised with Praat (Manipulation, overlap-add) with its
     final 300 ms of voiced speech bent by r semitones on a linear ramp, r in {0 (control), +2, +4, +6, -3}.
     Words, voice and timing identical; only the final pitch differs. Truth: r > 0 is a question-like final rise.
  T  pace, TTS: MMS-TTS (facebook/mms-tts-hin @ 1d83b223, mms-tts-tam @ e9cf59da) speaks 40 TEST sentences per
     language at speaking_rate in {0.75, 0.90, 1.00, 1.15, 1.30}, same noise seed for all rates of a sentence.
     (MMS-TTS cannot be used for questions: its vocabulary has no punctuation, so '?' and '.' give identical input.)
Writes data/<set>/*.wav (16 kHz) and data/manifest.csv.
"""
import hashlib
import os
import io
import math
from pathlib import Path

import numpy as np
import pandas as pd
import parselmouth
import pyarrow.parquet as pq
import soundfile as sf
from parselmouth.praat import call
from scipy.signal import resample_poly

from delivery_core import syllables

SR = 16000
FLEURS = Path(os.environ.get("FLEURS_DIR", Path(__file__).resolve().parents[2] / "regen_data/fleurs/parquet-data"))  # set FLEURS_DIR in the repo
FL = {"Hindi": "hi_in", "Tamil": "ta_in"}
SPEEDS = [0.80, 0.90, 1.00, 1.12, 1.25]
RISES = [0, 2, 4, 6, -3]
TTS_RATES = [0.75, 0.90, 1.00, 1.15, 1.30]
TTS = {"Hindi": ("facebook/mms-tts-hin", "1d83b223ec78e30b944f7d96bd117eb3d7023303"),
       "Tamil": ("facebook/mms-tts-tam", "e9cf59dae34f0f51e3b1842876a658e4516f9fe4")}
D = Path(__file__).resolve().parent / "data"
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()


def wav16(b):
    w, sr = sf.read(io.BytesIO(b), dtype="float64", always_2d=True)
    w = w.mean(1)
    if sr != SR:
        g = math.gcd(sr, SR)
        w = resample_poly(w, SR // g, sr // g)
    return w


def pick(lang, split, n):
    t = pq.read_table(FLEURS / FL[lang] / f"{split}-00000-of-00001.parquet").to_pandas()
    t = t.drop_duplicates("id")
    t = t[[syllables(x, lang)[1] == 0 and not str(r).strip().endswith("?") and 3 * 16000 <= ns <= 15 * 16000
           for x, r, ns in zip(t.transcription, t.raw_transcription, t.num_samples)]]
    t = t.assign(h=[sha(f"{lang}|{split}|{i}") for i in t.id]).sort_values("h").head(n)
    return t


def snd(y):
    return parselmouth.Sound(np.asarray(y, np.float64), sampling_frequency=SR)


def stretch_and_pad(y, s, h):
    out = call(snd(y), "Lengthen (overlap-add)", 75, 600, 1.0 / s).values[0]
    rng = np.random.default_rng(int(h[:8], 16))
    lead, trail, gap = rng.uniform(0.2, 1.0), rng.uniform(0.2, 1.0), rng.uniform(0.3, 0.8)
    n = len(out)
    a, b = n // 3, 2 * n // 3
    hop = SR // 100
    e = [np.mean(out[i:i + hop] ** 2) for i in range(a, b - hop, hop)]
    cut = a + hop * int(np.argmin(e))
    z = lambda sec: np.zeros(int(sec * SR))
    return np.concatenate([z(lead), out[:cut], z(gap), out[cut:], z(trail)])


def bend(y, r):
    s = snd(y)
    manip = call(s, "To Manipulation", 0.01, 75, 600)
    tier = call(manip, "Extract pitch tier")
    n = call(tier, "Get number of points")
    pts = [(call(tier, "Get time from index", i), call(tier, "Get value at index", i)) for i in range(1, n + 1)]
    if r != 0 and pts:
        T = pts[-1][0]
        t0 = T - 0.30
        call(tier, "Remove points between", t0, T + 1.0)
        for t, f in pts:
            if t >= t0:
                call(tier, "Add point", t, f * 2 ** (r / 12 * (t - t0) / 0.30))
    call([tier, manip], "Replace pitch tier")
    return call(manip, "Get resynthesis (overlap-add)").values[0]


def write(rel, y):
    p = D / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    y = np.asarray(y, np.float64)
    y = y / max(1.0, np.abs(y).max() / 0.99)
    sf.write(p, y.astype(np.float32), SR, subtype="PCM_16")


rows = []
for lang in FL:
    for split, role in (("validation", "dev"), ("test", "test")):
        for r in pick(lang, split, 60).itertuples(index=False):
            y = wav16(r.audio["bytes"])
            src = f"{FL[lang][:2]}_{split[:4]}_{r.id}"
            for s in SPEEDS:
                rel = f"P/{src}__s{s:.2f}.wav"
                if not (D / rel).exists():
                    write(rel, stretch_and_pad(y, s, r.h))
                rows.append(dict(set="P", role=role, language=lang, src=src, audio_path=rel, text=r.transcription,
                                 truth=s, variant=f"s{s:.2f}"))
            for q in RISES:
                rel = f"Q/{src}__r{q:+d}.wav"
                if not (D / rel).exists():
                    write(rel, bend(y, q))
                rows.append(dict(set="Q", role=role, language=lang, src=src, audio_path=rel, text=r.transcription,
                                 truth=q, variant=f"r{q:+d}"))
            rel = f"orig/{src}.wav"
            if not (D / rel).exists():
                write(rel, y)
            rows.append(dict(set="orig", role=role, language=lang, src=src, audio_path=rel, text=r.transcription,
                             truth=np.nan, variant="orig"))
        print(f"{lang} {split}: done", flush=True)

import torch  # noqa: E402
from transformers import VitsModel, VitsTokenizer  # noqa: E402

for lang, (mid, rev) in TTS.items():
    tok = VitsTokenizer.from_pretrained(mid, revision=rev)
    model = VitsModel.from_pretrained(mid, revision=rev).eval()
    for r in pick(lang, "test", 40).itertuples(index=False):
        src = f"{FL[lang][:2]}_test_{r.id}"
        for rate in TTS_RATES:
            rel = f"T/{src}__v{rate:.2f}.wav"
            if not (D / rel).exists():
                model.speaking_rate = rate
                torch.manual_seed(int(r.h[:8], 16))
                with torch.inference_mode():
                    w = model(**tok(r.transcription, return_tensors="pt")).waveform[0].numpy()
                write(rel, resample_poly(w, SR, model.config.sampling_rate))
            rows.append(dict(set="T", role="test", language=lang, src=src, audio_path=rel, text=r.transcription,
                             truth=rate, variant=f"v{rate:.2f}"))
    print(f"{lang} TTS: done", flush=True)

pd.DataFrame(rows).to_csv(D / "manifest.csv", index=False)
print(pd.DataFrame(rows).groupby(["set", "language", "role"]).size().to_string())
