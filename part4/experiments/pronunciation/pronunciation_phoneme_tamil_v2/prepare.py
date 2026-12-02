#!/usr/bin/env python3
"""External test of the new Tamil phoneme recogniser (TTSCOMP/tamil_phoneme_recogniser_p, "P2") against
the final Tamil scorer (MMS-1b-all letters, worst-10% GOP, "L"). Design fixed before scoring:

  E1  FLEURS Tamil test split (google/fleurs @ 70bb2e84, CC-BY-4.0): new speakers, new recording
      setup, new sentences. Clips whose text has non-Tamil characters (Latin letters, digits) are
      dropped (neither scorer can check them). 2-30 s.                         <- PRIMARY
  E2  Our 36 Tamil human recordings (PART_4_DS_full, system_id = human): one speaker, phone, unseen.
  E3  Kathbath Tamil, only the 160 of our 300 clips in P2's TEST half (P2 chose its checkpoint on the
      dev half). Same rows as the earlier Tamil experiments, so L's scores are reused. Seen speakers.

Each clip is scored with its true text (k0) and with 1 or 3 random PS-contrast errors written in
(k1, k3; same corrupt() as ../pronunciation_gop_kathbath, seed 0).
Writes data/manifest_e1e2.csv (Part 4 input format + src, variant, group) and data/manifest_e3.csv.
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import io
import soxr

from gop_core import apply_edit, base_text, ortho_edits

SR = 16000
D = Path("data")
FLEURS = D / "fleurs/parquet-data/ta_in/test-00000-of-00001.parquet"
TAMIL = set(chr(c) for c in range(0x0B80, 0x0C00)) | {" ", "‌", "‍"}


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
# E1 FLEURS
t = pq.read_table(FLEURS).to_pandas()
(D / "fleurs/wav").mkdir(parents=True, exist_ok=True)
drop = {"non_tamil": 0, "duration": 0}
for i, r in t.iterrows():
    text = base_text(r.transcription)
    if not text or set(text) - TAMIL:
        drop["non_tamil"] += 1; continue
    a = r.audio
    wav, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=True)
    wav = wav.mean(1)
    if sr != SR:
        wav = soxr.resample(wav, sr, SR)
    dur = len(wav) / SR
    if not 2 <= dur <= 30:
        drop["duration"] += 1; continue
    p = D / f"fleurs/wav/fl_{i:04d}.wav"
    if not p.exists():
        sf.write(p, wav, SR, subtype="PCM_16")
    clips.append(dict(set="E1_fleurs", src=f"fl_{i:04d}", audio_path=f"fleurs/wav/fl_{i:04d}.wav", text=text,
                      group=f"sent{r.id}", gender=r.gender, dur=dur))
print("FLEURS kept", sum(c["set"] == "E1_fleurs" for c in clips), "of", len(t), "dropped", drop)

# E2 human recordings
P4 = Path("../PART_4_DS_full")
m = pd.read_csv(P4 / "inputs/manifest.csv", dtype=str, keep_default_na=False).merge(
    pd.read_csv(P4 / "answers/clip_metadata.csv", dtype=str), on="clip_id")
for r in m[(m.language == "Tamil") & (m.system_id == "human")].itertuples():
    clips.append(dict(set="E2_human", src=f"hm_{r.clip_id}", audio_path="../" + str(P4 / "inputs" / r.audio_path),
                      text=base_text(r.text), group=f"hm_{r.clip_id}", gender="", dur=sf.info(P4 / "inputs" / r.audio_path).duration))
print("human clips", sum(c["set"] == "E2_human" for c in clips))

rng = random.Random(0)
rows = []
for c in clips:
    base = dict(c, language="Tamil", reference_audio_path="", target_word="", contrast="")
    rows.append({**base, "clip_id": f"{c['src']}__k0", "variant": "k0", "edit_types": ""})
    for k in (1, 3):
        tx, n, types = corrupt(c["text"], "Tamil", k, rng)
        if n == k:
            rows.append({**base, "clip_id": f"{c['src']}__k{k}", "text": tx, "variant": f"k{k}", "edit_types": " ".join(types)})
out = pd.DataFrame(rows)
cols = ["clip_id", "audio_path", "language", "text", "reference_audio_path", "target_word", "contrast",
        "set", "src", "variant", "edit_types", "group", "gender", "dur"]
out[cols].to_csv(D / "manifest_e1e2.csv", index=False)
print(out.groupby(["set", "variant"]).size().unstack().to_string())

# E3 Kathbath test half
KB = Path("../pronunciation_gop_kathbath/data")
test = set(pd.read_csv("../TTSCOMP/tamil_phoneme_recogniser_p/training/splits/test.tsv", sep="\t").kathbath_fname)
km = pd.read_csv(KB / "manifest.csv", dtype=str)
keep = set(km[(km.language == "Tamil") & km.fname.isin(test)].clip_id)
sm = pd.read_csv(KB / "scoring_manifest.csv", dtype=str, keep_default_na=False)
sm = sm[sm.src.isin(keep)].copy()
sm["audio_path"] = "../" + str(KB) + "/" + sm.audio_path
sm["group"] = sm.src.map(km.set_index("clip_id").speaker_id)
sm.to_csv(D / "manifest_e3.csv", index=False)
print("Kathbath test-half clips", sm.src.nunique(), "rows", len(sm), "speakers", sm.group.nunique())
