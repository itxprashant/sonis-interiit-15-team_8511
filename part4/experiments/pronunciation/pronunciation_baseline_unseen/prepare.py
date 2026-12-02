#!/usr/bin/env python3
"""Audio IndicConformer has certainly never trained on, to check its Kathbath win
(../pronunciation_baseline_indicconformer). Design fixed before scoring:

  Hindi  H1 FLEURS Hindi test split (google/fleurs @ 70bb2e84, CC-BY-4.0): text in Devanagari only
            (no Latin letters or digits), 2-30 s.
         H2 our 35 Hindi human recordings (PART_4_DS_full, system_id = human): one speaker, phone.
  Tamil  T1 FLEURS Tamil test + T2 our 36 Tamil human recordings: the rows already built in
            ../pronunciation_phoneme_tamil_v2/data/manifest_e1e2.csv (same rules, seed 0), reused unchanged.
Each clip: true text (k0) and text with 1 / 3 random PS-contrast errors (k1 / k3), corrupt() copied
from ../pronunciation_gop_kathbath/common.py, seed 0. Writes data/manifest.csv (Part 4 input format
plus set, src, variant, group).
"""
import io
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "TTSCOMP"))
from pronunciation.gop_core import apply_edit, base_text, ortho_edits  # noqa: E402

SR = 16000
D = Path("data")
DEVA = set(chr(c) for c in range(0x0900, 0x0980)) | {" ", "‌", "‍"}


def corrupt(text, lang, k, rng, only_type=None):
    """Copied from ../pronunciation_gop_kathbath/common.py: k non-overlapping random contrast edits."""
    seq = list(base_text(text))
    edits = [e for e in ortho_edits(seq, lang) if only_type in (None, e[3])]
    rng.shuffle(edits)
    chosen, used = [], set()
    for e in edits:
        span = set(range(e[0] - 1, max(e[1], e[0] + 1) + 1))
        if span & used:
            continue
        chosen.append(e); used |= span
        if len(chosen) == k:
            break
    for e in sorted(chosen, key=lambda e: -e[0]):
        seq = apply_edit(seq, e)
    return "".join(seq), len(chosen), [e[3] for e in chosen]


clips = []
t = pq.read_table(D / "fleurs/parquet-data/hi_in/test-00000-of-00001.parquet").to_pandas()
(D / "wav").mkdir(parents=True, exist_ok=True)
drop = {"non_devanagari": 0, "duration": 0}
for i, r in t.iterrows():
    text = base_text(r.transcription)
    if not text or set(text) - DEVA:
        drop["non_devanagari"] += 1; continue
    wav, sr = sf.read(io.BytesIO(r.audio["bytes"]), dtype="float32", always_2d=True)
    wav = wav.mean(1)
    if sr != SR:
        g = math.gcd(sr, SR)
        wav = resample_poly(wav, SR // g, sr // g).astype(np.float32)
    dur = len(wav) / SR
    if not 2 <= dur <= 30:
        drop["duration"] += 1; continue
    p = D / f"wav/flhi_{i:04d}.wav"
    if not p.exists():
        sf.write(p, wav, SR, subtype="PCM_16")
    clips.append(dict(set="H1_fleurs", src=f"flhi_{i:04d}", audio_path=f"wav/flhi_{i:04d}.wav", text=text,
                      group=f"sent{r.id}", language="Hindi"))
print("FLEURS Hindi kept", len(clips), "of", len(t), "dropped", drop)

P4 = Path("../PART_4_DS_full")
m = pd.read_csv(P4 / "inputs/manifest.csv", dtype=str, keep_default_na=False).merge(
    pd.read_csv(P4 / "answers/clip_metadata.csv", dtype=str), on="clip_id")
for r in m[(m.language == "Hindi") & (m.system_id == "human")].itertuples():
    clips.append(dict(set="H2_human", src=f"hmhi_{r.clip_id}", audio_path="../" + str(P4 / "inputs" / r.audio_path),
                      text=base_text(r.text), group=f"hmhi_{r.clip_id}", language="Hindi"))
print("Hindi human clips", sum(c["set"] == "H2_human" for c in clips))

rng = random.Random(0)
rows = []
for c in clips:
    base = dict(c, reference_audio_path="", target_word="", contrast="")
    rows.append({**base, "clip_id": f"{c['src']}__k0", "variant": "k0", "edit_types": ""})
    for k in (1, 3):
        tx, n, types = corrupt(c["text"], "Hindi", k, rng)
        if n == k:
            rows.append({**base, "clip_id": f"{c['src']}__k{k}", "text": tx, "variant": f"k{k}", "edit_types": " ".join(types)})
hi = pd.DataFrame(rows)

ta = pd.read_csv("../pronunciation_phoneme_tamil_v2/data/manifest_e1e2.csv", dtype=str, keep_default_na=False)
ta["audio_path"] = ["../../pronunciation_phoneme_tamil_v2/data/" + p for p in ta.audio_path]
ta["set"] = ta.set.map({"E1_fleurs": "T1_fleurs", "E2_human": "T2_human"})
cols = ["clip_id", "audio_path", "language", "text", "reference_audio_path", "target_word", "contrast",
        "set", "src", "variant", "edit_types", "group"]
out = pd.concat([hi[cols], ta[cols]], ignore_index=True)
missing = [p for p in out.audio_path.unique() if not (D / p).exists()]
assert not missing, missing[:3]
out.to_csv(D / "manifest.csv", index=False)
print(out.groupby(["set", "variant"]).size().unstack().to_string())
