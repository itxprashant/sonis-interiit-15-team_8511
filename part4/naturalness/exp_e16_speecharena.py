"""Experiment E16: out-of-domain check on SpeechArenaBench (ai4bharat, MIT, gated; arXiv 2604.21481).

Native raters compared two TTS outputs of the same sentence (7 modern systems in Hindi: Speech 2.8 HD,
Bulbul V3, GPT-4o-mini TTS, Gemini 2.5 Pro TTS, Sonic 3, IndicF5, ElevenLabs v3) and gave an overall
preference plus 1/5 ratings on six axes, one of which, voice_quality, is defined as naturalness /
human-likeness. None of these systems, sentences or raters appear in MANGO, so this measures how our
naturalness models transfer to the kind of systems other teams will submit.

Models are fit on all of MANGO (no folds needed: everything here is external):
  utmos      UTMOS22 (baseline)
  e9         the current production model (naturalness/score.py --model e9final), recomputed from
             MMS early-layer features + UTMOS + SNR/bandwidth gates
  e10b       Tamil-only head; Hindi = z(joint head) + 0.5 z(Hindi-only head)
Metrics per language: accuracy on pairs with a single overall winner; accuracy on pairs whose
voice_quality ratings differ (the naturalness axis); system-level Spearman between human win rate and
mean predicted score. 95% bootstrap CIs (Appendix A).

Data: 2 hash-selected shards per language (~240 pairs each). Stages, each under the 1-hour cap:
    python -m naturalness.exp_e16_speecharena extract --lang hi
    python -m naturalness.exp_e16_speecharena extract --lang ta
    python -m naturalness.exp_e16_speecharena eval
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
from math import gcd
from pathlib import Path

import numpy as np

CACHE, RESULTS, LOGS = Path("data/cache"), Path("results"), Path("logs")
ROOT = Path("data/speecharena")
N_SHARDS = {"hi": 70, "ta": 68}
SHARDS_PER_LANG = 2


def shard_files(lang: str) -> list[Path]:
    picks = sorted(range(N_SHARDS[lang]), key=lambda i: hashlib.sha256(f"e16_shard|{lang}|{i}".encode()).hexdigest())[:SHARDS_PER_LANG]
    return [ROOT / lang / f"val-{i:05d}-of-{N_SHARDS[lang]:05d}.parquet" for i in picks]


def decode(b: bytes) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly
    x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 16000:
        g = gcd(int(sr), 16000)
        x = resample_poly(x, 16000 // g, int(sr) // g).astype(np.float32)
    return x[: 30 * 16000]


def stage_extract(lang: str, budget_min: float = 55.0) -> None:
    import pyarrow.parquet as pq

    from naturalness.exp_e1_signal_stats import compute_signal_stats
    from naturalness.exp_e8_extract_spec_bw import bandwidth_features
    from naturalness.extract_early import EarlyMms
    from naturalness.models import UtmosScorer
    from naturalness.prosody_vq import describe

    started = time.time()
    pairs, audio = [], {}
    skipped = 0
    for f in shard_files(lang):
        for r in pq.read_table(f).to_pylist():
            if r["audio_a"] is None or r["audio_b"] is None:  # a few rows ship with missing audio
                skipped += 1
                continue
            fg = r["fine_grained_eval"] or {}
            ra, rb = fg.get("detailed_ratings_a") or {}, fg.get("detailed_ratings_b") or {}
            ida, idb = r["audio_a"]["path"], r["audio_b"]["path"]
            audio.setdefault(ida, r["audio_a"]["bytes"])
            audio.setdefault(idb, r["audio_b"]["bytes"])
            pairs.append({"id_a": ida, "id_b": idb, "model_a": r["model_a"], "model_b": r["model_b"],
                          "preference": r["preference_model"], "vq_a": ra.get("voice_quality"), "vq_b": rb.get("voice_quality"),
                          "sentence": r["sentence"], "user": r["user_id"], "shard": f.name})
    (ROOT / f"pairs_{lang}.json").write_text(json.dumps(pairs, ensure_ascii=False), encoding="utf-8")
    store_path = CACHE / f"e16_{lang}.npz"
    store = dict(np.load(store_path)) if store_path.exists() else {}
    todo = [k for k in audio if f"early/{k}" not in store]
    print(f"[{lang}] {len(pairs)} pairs ({skipped} rows skipped: missing audio), {len(audio)} unique clips, {len(todo)} to extract", flush=True)
    ex, ut = EarlyMms(), UtmosScorer()
    for i, k in enumerate(todo, 1):
        if time.time() - started > budget_min * 60:
            print(f"time budget reached after {i - 1}", flush=True)
            break
        w = decode(audio[k])
        store[f"early/{k}"] = ex(w)
        store[f"pros/{k}"] = describe(w)
        store[f"utmos/{k}"] = np.array(ut.score(w))
        snr_db = compute_signal_stats(w)[0]
        store[f"sig/{k}"] = np.array([snr_db, float(bandwidth_features(w)[0])])
        if i % 25 == 0 or i == len(todo):
            np.savez(store_path, **store)
            print(f"  {i}/{len(todo)} ({time.time() - started:.0f}s)", flush=True)
    np.savez(store_path, **store)
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["extract", "eval"])
    ap.add_argument("--lang", choices=["hi", "ta"])
    a = ap.parse_args()
    if a.stage == "extract":
        stage_extract(a.lang)
    else:
        from naturalness.exp_e16_eval import stage_eval
        stage_eval()
