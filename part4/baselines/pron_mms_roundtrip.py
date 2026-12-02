#!/usr/bin/env python3
"""Pronunciation baseline: an ASR round trip with a public recogniser (submittable version).

Method, unchanged from ../pronunciation_baseline/baseline_pronunciation.py (the midterm baseline):
  1. Transcribe the clip with facebook/mms-1b-all @ 3d33597e (hin / tam adapter), greedy CTC decoding.
  2. score = 1 - CER(transcript, intended text), kept in [0, 1]; texts NFC, punctuation and nukta
     removed, lowercased, spaces ignored.
  3. predicted_word (minimal-pair items): the target word if only it is found in the transcript (a
     transcript word equal to it or starting with it), the contrast word if only that is found,
     otherwise unclear.
Fixed for submission (the method is the same):
  - predicted_word holds the actual word from the manifest, as the PS requires. The midterm script
    wrote the column names "target_word" / "contrast", which the PS scores as wrong.
  - One row per manifest row, never an empty score: a clip that cannot be transcribed gets the
    median score of its language in the run (0.5 if none) and "unclear"; each case is logged.
  - Language names and audio paths are read as leniently as by the system.
Usage:
  python -m baselines.pron_mms_roundtrip --input_manifest inputs/manifest.csv --output_scores scores.csv \
      [--details details.csv] [--device cpu]
"""
import argparse
import datetime
import json
import platform
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from pronunciation.gop_core import SR, load_audio
from pronunciation.score import language_of, resolve, sha256

MODEL_ID, REVISION = "facebook/mms-1b-all", "3d33597edbdaaba14a8e858e2c8caa76e3cec0cd"
ADAPTER = {"Hindi": "hin", "Tamil": "tam"}
PUNCT_RE = re.compile(r"[।॥,.!?;:\"'“”‘’()\[\]{}\-–—…]")
NEUTRAL_DEFAULT = 0.5


def normalize(text):
    """NFC, drop punctuation, drop nukta (MMS output often lacks it), collapse spaces, lowercase."""
    t = unicodedata.normalize("NFD", text or "").replace("़", "")
    t = PUNCT_RE.sub(" ", unicodedata.normalize("NFC", t))
    return re.sub(r"\s+", " ", t).strip().lower()


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(hyp, ref):
    ref_c, hyp_c = ref.replace(" ", ""), hyp.replace(" ", "")
    return edit_distance(hyp_c, ref_c) / len(ref_c) if ref_c else 1.0


def has_word(tokens, word):
    w = normalize(word)
    return bool(w) and any(tok == w or tok.startswith(w) for tok in tokens)


def predict_word(transcript, target, contrast):
    tokens = normalize(transcript).split()
    has_t, has_c = has_word(tokens, target), has_word(tokens, contrast)
    if has_t and not has_c:
        return target
    if has_c and not has_t:
        return contrast
    return "unclear"


class Recogniser:
    def __init__(self, device):
        import torch
        from transformers import AutoProcessor, Wav2Vec2ForCTC
        torch.manual_seed(0)
        self.torch, self.device, self.adapter = torch, device, None
        self.proc = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION)
        self.model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID, revision=REVISION).to(device).eval()

    def transcribe(self, path, language):
        adapter = ADAPTER[language]
        if adapter != self.adapter:
            self.proc.tokenizer.set_target_lang(adapter)
            self.model.load_adapter(adapter, revision=REVISION)
            self.model.to(self.device)
            self.adapter = adapter
        x = self.proc(load_audio(path), sampling_rate=SR, return_tensors="pt").input_values
        with self.torch.inference_mode():
            logits = self.model(x.to(self.device)).logits
        return self.proc.decode(self.torch.argmax(logits, dim=-1)[0])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_manifest", required=True)
    ap.add_argument("--output_scores", required=True)
    ap.add_argument("--details", default=None, help="optional CSV with the transcript of every clip")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    manifest = Path(a.input_manifest)
    df = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    for col in ("target_word", "contrast", "text"):
        if col not in df.columns:
            df[col] = ""
    df = df.assign(order_=range(len(df)), lang_=df.language.map(language_of).fillna("~"))
    rec, res, t0 = None, {}, time.time()
    for n, r in enumerate(df.sort_values(["lang_", "order_"], kind="stable").itertuples(index=False), 1):
        pair = bool(r.target_word.strip() and r.contrast.strip())
        try:
            if r.lang_ not in ADAPTER:
                raise ValueError(f"unsupported language {r.language!r}")
            rec = rec or Recogniser(a.device)
            hyp = rec.transcribe(resolve(r.audio_path, manifest), r.lang_)
            s = max(0.0, 1.0 - cer(normalize(hyp), normalize(r.text)))
            pw = predict_word(hyp, r.target_word, r.contrast) if pair else ""
            status = "ok"
        except Exception as err:                     # never drop a row
            hyp, s, pw = "", None, "unclear" if pair else ""
            status = f"fallback: {type(err).__name__}: {err}"[:300]
        if not pair and (r.target_word.strip() or r.contrast.strip()):
            pw = r.target_word if r.target_word.strip() else r.contrast
        res[r.order_] = (s, pw, hyp, status, r.lang_)
        if n % 25 == 0 or n == len(df):
            print(f"{n}/{len(df)} clips  {time.time() - t0:.0f}s", flush=True)

    by_lang = {}
    for s, _, _, _, lang in res.values():
        if s is not None:
            by_lang.setdefault(lang, []).append(s)
    neutral = {k: float(np.median(v)) for k, v in by_lang.items()}
    out, det, fallbacks = [], [], []
    for i, r in enumerate(df.itertuples(index=False)):
        s, pw, hyp, status, lang = res[i]
        if s is None:
            s = neutral.get(lang, NEUTRAL_DEFAULT)
            fallbacks.append({"clip_id": r.clip_id, "reason": status, "neutral_score": round(s, 6)})
        out.append({"clip_id": r.clip_id, "criterion": "pronunciation", "score": f"{s:.6f}", "predicted_word": pw})
        det.append({"clip_id": r.clip_id, "language": lang, "transcript": hyp, "text": r.text, "score": f"{s:.6f}",
                    "predicted_word": pw, "status": status})
    Path(a.output_scores).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(a.output_scores, index=False)
    if a.details:
        pd.DataFrame(det).to_csv(a.details, index=False)
    import torch
    import transformers
    info = {"system": "Part 4 pronunciation baseline: MMS-1b-all ASR round trip (1 - CER, word in transcript)",
            "model": f"{MODEL_ID}@{REVISION}", "decoding": "greedy argmax per frame, no language model",
            "device": a.device, "manifest": str(manifest), "manifest_sha256": sha256(manifest), "rows": len(out),
            "fallbacks": fallbacks, "neutral_by_language": neutral,
            "command": " ".join([Path(sys.executable).name, "-m", "baselines.pron_mms_roundtrip"] + list(argv or sys.argv[1:])),
            "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__,
            "platform": platform.platform(), "seconds": round(time.time() - t0, 1)}
    Path(a.output_scores).with_suffix(".run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print(f"wrote {len(out)} rows -> {a.output_scores}" + (f"; {len(fallbacks)} fallbacks" if fallbacks else ""))


if __name__ == "__main__":
    main()
