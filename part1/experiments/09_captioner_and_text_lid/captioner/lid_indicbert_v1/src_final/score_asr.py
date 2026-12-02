"""WER / CER for Bhojpuri (Devanagari) ASR output against Vaani references. Standalone: needs only pandas + jiwer.

  python score_asr.py results.csv                         (columns: reference, hypothesis)
  python score_asr.py results.csv --ref transcript --hyp hyp_core

1. References get the baseline-manifest cleaning: clips containing [unintelligible] / [inaudible] /
   UNKNOWN_SEGMENT are dropped; other <tags>, [tags], {english annotations} and "--" are removed.
2. Reference and hypothesis then get the SAME normalisation before comparison:
     raw    NFC + whitespace only (punctuation and । count as errors)
     light  NFC, zero-width chars removed, punctuation and ।/॥ removed, Devanagari digits -> 0-9   <- headline
     nukta  light + nukta removed + chandrabindu -> anusvara + candra vowels unified
     fold   nukta + vowel length / nasal marks / ऽ ignored (spelling-blind; for analysis only)
   NFC matters: many Vaani references type फ़/ड़/ज़ as single precomposed characters, while ASR output uses
   letter + nukta. They look identical but do not match unless both sides are NFC-normalised.
   Vowel signs (ा ि ी ...), virama, anusvara and nukta are never deleted: a [^\\w\\s] punctuation regex would delete
   them, because Python does not count Devanagari combining marks as \\w.
3. WER and CER are corpus-level (total edits / total reference words or characters), via jiwer.
"""
import argparse
import re
import unicodedata

import jiwer
import pandas as pd

ZW = re.compile("[​‌‍﻿]")
TAGS = re.compile(r"<[^>]*>|\[[^\]]*\]")
BRACES = re.compile(r"\{[^}]*\}")
PUNCT = re.compile(r"[।॥,.!?;:\"'()\[\]{}<>\-_/\\|…“”‘’~*+=]")
DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
NUKTA = "़"
AGGRESSIVE = {"ँ": "ं", "ॅ": "े", "ॉ": "ो", "ॲ": "अ"}
FOLD = str.maketrans({"ं": None, "ँ": None, "ी": "ि", "ू": "ु", "ई": "इ", "ऊ": "उ", "ै": "े", "ौ": "ो",
                      "ऐ": "ए", "औ": "ओ", "ऽ": None, "॒": None})


def clean_reference(text):
    """Baseline-manifest cleaning. Returns None for clips that must be dropped."""
    if not isinstance(text, str) or not text.strip():
        return None
    if any(t in text.lower() for t in ("[unintelligible]", "[inaudible]", "unknown_segment")):
        return None
    t = TAGS.sub("", text)
    t = BRACES.sub("", t).replace("--", "")
    return " ".join(t.split()) or None


def norm_raw(s):
    return " ".join(unicodedata.normalize("NFC", s).split())


def norm_light(s):
    s = unicodedata.normalize("NFC", s)
    s = BRACES.sub(" ", TAGS.sub(" ", s)).replace("--", " ")
    s = ZW.sub("", s)
    s = PUNCT.sub(" ", s)
    s = s.translate(DEV_DIGITS)
    return " ".join(s.split())


def norm_nukta(s):
    s = unicodedata.normalize("NFD", norm_light(s)).replace(NUKTA, "")
    for a, b in AGGRESSIVE.items():
        s = s.replace(a, b)
    return unicodedata.normalize("NFC", s)


def norm_fold(s):
    return norm_nukta(s).translate(FOLD).replace("ङ", "न")


NORMS = {"raw": norm_raw, "light": norm_light, "nukta": norm_nukta, "fold": norm_fold}


def wer_cer(refs, hyps, norm):
    R = [norm(r) for r in refs]
    H = [norm(h if isinstance(h, str) else "") for h in hyps]
    keep = [i for i, r in enumerate(R) if r]                 # a reference empty after normalising cannot be scored
    R = [R[i] for i in keep]
    H = [H[i] or "<e>" for i in keep]                         # empty output: same edit count as deleting everything
    return jiwer.wer(R, H), jiwer.cer(R, H), sum(r == h for r, h in zip(R, H)) / len(R), len(R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--ref", default="reference")
    ap.add_argument("--hyp", default="hypothesis")
    ap.add_argument("--split", default=None, help="score only rows whose 'split' column equals this")
    a = ap.parse_args()
    df = pd.read_csv(a.csv, keep_default_na=False)
    if a.split:
        df = df[df["split"] == a.split]
    n0 = len(df)
    df = df.assign(ref_clean=df[a.ref].map(clean_reference))
    df = df[df.ref_clean.notna()]
    print(f"{n0} rows; {n0 - len(df)} dropped by baseline cleaning; scoring {len(df)}")
    for name, norm in NORMS.items():
        w, c, ex, n = wer_cer(list(df.ref_clean), list(df[a.hyp]), norm)
        print(f"  {name:6s} WER {w:.4f}  CER {c:.4f}  exact {ex:.3f}  ({n} clips)")


if __name__ == "__main__":
    main()
