#!/usr/bin/env python3
"""Phase 1 of docs/pronunciation_roadmap.md: the dev and test data for every later study. Fixed before any
scoring. Writes, under data/:

  D1  d1_manifest.csv   FLEURS VALIDATION hi/ta (google/fleurs @ 70bb2e84, CC-BY-4.0), errors written into the
                        text: each clip with its true text (k0) and 1 / 3 PS-contrast errors (k1 / k3). DEV.
  D2  d2_sentences.csv  150 FLEURS VALIDATION sentences per language (by SHA-256 of the id) with k0 / k1 / k3
                        texts and the error positions, to be spoken by MMS-TTS (synth.py): mispronounced audio
                        with a known error. DEV + training data for the learned layer.
  D3  d3_manifest.csv   our PART_FOUR_DATASET (300 clips, 5 systems), Part 4 inputs plus system_id kept in a
                        separate column for analysis only. Human clips: the reader said the intended text, so
                        their minimal-pair answer is target_word and they are correct speech. DEV (we are never
                        scored on our own set).
  T4  t4_items.csv      synthetic word ID on FLEURS TEST sentences: one word per sentence that has a REAL-word
                        PS-contrast partner; synth.py speaks the sentence with the word and with the partner.
                        Real word = seen >= 2 times in Kathbath validation transcripts + FLEURS val/test
                        transcripts of that language. Up to 100 sentences per language. TEST.
  T5  t5_clips.csv,     real-speech TAMIL word ID on Kathbath Tamil validation (as ../pronunciation_wordid_kathbath
      t5_items.csv      for Hindi): every word, every single PS-contrast edit with a real-word partner, <= 20 per
                        word pair (seed 0). Valid for our ears; IndicConformer trained on Kathbath (marked leaked).
"""
import glob
import hashlib
import io
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "TTSCOMP"))
from pronunciation.gop_core import apply_edit, base_text, ortho_edits  # noqa: E402

SR, D = 16000, Path("data")
FL = {"Hindi": "hi_in", "Tamil": "ta_in"}
SCRIPT = {"Hindi": set(chr(c) for c in range(0x0900, 0x0980)), "Tamil": set(chr(c) for c in range(0x0B80, 0x0C00))}
KB = Path.home() / ".cache/huggingface/hub/datasets--ai4bharat--Kathbath/snapshots/5b9e92849222026d9141acba4e8434fe816396bf"
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()


def corrupt(text, lang, k, rng):
    """Copied from ../pronunciation_gop_kathbath/common.py: k non-overlapping random contrast edits.
    Also returns the character positions of the chosen edits (for error localisation)."""
    seq = list(base_text(text))
    edits = ortho_edits(seq, lang)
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
    return "".join(seq), len(chosen), [e[3] for e in chosen], [e[0] for e in chosen]


def word_index(text, pos):
    """Word number of character position pos in base_text(text)."""
    return base_text(text)[:pos].count(" ")


def read_fleurs(lang, split):
    t = pq.read_table(D / f"fleurs/parquet-data/{FL[lang]}/{split}-00000-of-00001.parquet").to_pandas()
    ok = SCRIPT[lang] | {" ", "‌", "‍"}
    return t[[bool(base_text(x)) and not (set(base_text(x)) - ok) for x in t.transcription]]


def wav16(b):
    w, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    w = w.mean(1)
    if sr != SR:
        g = math.gcd(sr, SR)
        w = resample_poly(w, SR // g, sr // g).astype(np.float32)
    return w


# ---------------------------------------------------------------- D1 + D2: FLEURS validation
d1, d2 = [], []
(D / "wav").mkdir(parents=True, exist_ok=True)
for lang in FL:
    t = read_fleurs(lang, "validation")
    rng = random.Random(0)
    sents = []
    for i, r in t.iterrows():
        w = wav16(r.audio["bytes"])
        if not 2 <= len(w) / SR <= 30:
            continue
        src = f"val_{FL[lang][:2]}_{i:04d}"
        p = D / f"wav/{src}.wav"
        if not p.exists():
            sf.write(p, w, SR, subtype="PCM_16")
        text = base_text(r.transcription)
        base = dict(audio_path=f"wav/{src}.wav", language=lang, reference_audio_path="", target_word="",
                    contrast="", set=f"D1_{lang}", src=src, group=f"sent{r.id}")
        d1.append({**base, "clip_id": f"{src}__k0", "text": text, "variant": "k0", "edit_types": ""})
        vers = {"k0": (text, [], [])}
        for k in (1, 3):
            tx, n, types, pos = corrupt(text, lang, k, rng)
            if n == k:
                d1.append({**base, "clip_id": f"{src}__k{k}", "text": tx, "variant": f"k{k}", "edit_types": " ".join(types)})
                vers[f"k{k}"] = (tx, types, pos)
        if len(vers) == 3:
            sents.append(dict(src=src, language=lang, group=f"sent{r.id}", h=sha(src),
                              k0=vers["k0"][0], k1=vers["k1"][0], k3=vers["k3"][0],
                              e1=" ".join(vers["k1"][1]), e3=" ".join(vers["k3"][1]),
                              w1=" ".join(str(word_index(text, p)) for p in vers["k1"][2]),
                              w3=" ".join(str(word_index(text, p)) for p in vers["k3"][2])))
    d2 += sorted(sents, key=lambda s: s["h"])[:150]
    print(f"D1 {lang}: {sum(r['set'] == f'D1_{lang}' and r['variant'] == 'k0' for r in d1)} clips; D2 {lang}: "
          f"{min(150, len(sents))} sentences")
pd.DataFrame(d1).to_csv(D / "d1_manifest.csv", index=False)
pd.DataFrame(d2).to_csv(D / "d2_sentences.csv", index=False)

# ---------------------------------------------------------------- D3: our own dataset
P = Path("../PART_FOUR_DATASET")
m = pd.read_csv(P / "inputs/manifest.csv", dtype=str, keep_default_na=False).merge(
    pd.read_csv(P / "answers/clip_metadata.csv", dtype=str), on="clip_id")
m["audio_path"] = "../../PART_FOUR_DATASET/inputs/" + m.audio_path
m["reference_audio_path"] = ["../../PART_FOUR_DATASET/inputs/" + x if x else "" for x in m.reference_audio_path]
m["answer_word"] = np.where((m.system_id == "human") & (m.target_word != ""), m.target_word, "")
m.to_csv(D / "d3_manifest.csv", index=False)
print("D3:", len(m), "clips;", (m.answer_word != "").sum(), "human minimal-pair clips with a known answer")

# ---------------------------------------------------------------- lexicons (real words)
def kb_meta(lang):
    fs = sorted(glob.glob(str(KB / lang.lower() / "valid-*.parquet")))
    return pd.concat([pq.read_table(f, columns=["fname", "text", "speaker_id", "gender", "duration"]).to_pandas()
                      .assign(shard=i, row=lambda d: range(len(d))) for i, f in enumerate(fs)], ignore_index=True)


norm = lambda w: base_text(w).replace("़", "")
lex = {}
for lang in FL:
    words = [norm(w) for t in kb_meta(lang).text for w in base_text(t).split()]
    for split in ("validation", "test"):
        words += [norm(w) for t in read_fleurs(lang, split).transcription for w in base_text(t).split()]
    lex[lang] = {w for w, n in Counter(words).items() if n >= 2}
    print(f"lexicon {lang}: {len(lex[lang])} words")


def partners(word, lang):
    out, seen = [], set()
    for e in ortho_edits(list(word), lang):
        p = "".join(apply_edit(list(word), e))
        if p == word or norm(p) == norm(word) or p in seen or norm(p) not in lex[lang]:
            continue
        seen.add(p); out.append((p, e[3]))
    return out


# ---------------------------------------------------------------- T4: synthetic word ID on FLEURS test
t4 = []
for lang in FL:
    t = read_fleurs(lang, "test")
    cands = []
    for i, r in t.iterrows():
        text = base_text(r.transcription)
        opts = [(k, w, p, typ) for k, w in enumerate(text.split()) for p, typ in partners(w, lang)]
        if opts:
            k, w, p, typ = opts[int(sha(f"{lang}{i}")[:8], 16) % len(opts)]
            words = text.split(); words[k] = p
            cands.append(dict(item=f"t4_{FL[lang][:2]}_{i:04d}", language=lang, text=text, pos=k, spoken=w,
                              partner=p, type=typ, text_partner=" ".join(words), h=sha(f"t4{lang}{i}")))
    t4 += sorted(cands, key=lambda c: c["h"])[:100]
    print(f"T4 {lang}: {min(100, len(cands))} items of {len(cands)} candidates;",
          pd.Series([c["type"] for c in cands]).value_counts().to_dict())
pd.DataFrame(t4).to_csv(D / "t4_items.csv", index=False)

# ---------------------------------------------------------------- T5: real-speech Tamil word ID (Kathbath)
meta = kb_meta("Tamil")
clips = meta[meta.text.str.strip() != ""].reset_index(drop=True)
clips["clip"] = clips.fname.str.rsplit(".", n=1).str[0]
items = []
for c in clips.itertuples():
    for k, w in enumerate(base_text(c.text).split()):
        for p, typ in partners(w, "Tamil"):
            items.append(dict(clip=c.clip, speaker=c.speaker_id, gender=c.gender, pos=k, spoken=w, partner=p, type=typ))
items = pd.DataFrame(items)
items = pd.concat([g.sample(min(len(g), 20), random_state=0)          # same rows as groupby.apply in pandas 2;
                   for _, g in items.groupby(["spoken", "partner"])])  # pandas 3's apply would drop the key columns
clips[clips["clip"].isin(items["clip"])][["clip", "fname", "shard", "row", "text", "speaker_id", "gender", "duration"]] \
    .to_csv(D / "t5_clips.csv", index=False)
items.to_csv(D / "t5_items.csv", index=False)
print(f"T5 Tamil: {len(items)} items, {items['clip'].nunique()} clips, {items.speaker.nunique()} speakers;",
      items.type.value_counts().to_dict())
