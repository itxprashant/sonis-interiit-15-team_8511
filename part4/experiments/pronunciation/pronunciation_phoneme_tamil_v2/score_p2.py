#!/usr/bin/env python3
"""P2 = the new Tamil phoneme recogniser (TTSCOMP/tamil_phoneme_recogniser_p/model, SHA-256 cc4bfd55...)
in the same worst-10% GOP scorer as every other model we tested:
  rivals = one PS-contrast edit on the Tamil script (gop_core.ortho_edits, the letter scorer's tables),
  then intended and rival SENTENCES go through espeak-ng exactly as the training labels did
  (g2p_espeak.py; whole sentences, because espeak changes sounds across word boundaries).
  A rival with the same phonemes as the intended text is dropped (e.g. ந/ன, which espeak merges).
  GOP_i = LL(intended) - max LL(rival at i); score = mean of the lowest 10% of sigmoid(GOP), at least 3.
The model has no word-boundary token (its labels have none), so phonemes are concatenated.
Also writes greedy phoneme error rate (PER) against espeak of the true text for every k0 row.
Usage: python score_p2.py --manifest data/X.csv --out results/Y.csv
"""
import argparse
import hashlib
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import soxr
import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

from g2p_espeak import g2p_sentence
from gop_core import apply_edit, base_text, ctc_loglik, ortho_edits, sigmoid

MODEL = Path("../TTSCOMP/tamil_phoneme_recogniser_p/model")
SHA = "cc4bfd5599835a55f1b485f5e71173572574c5ef00d5e47badd2e16100c41844"
SR, TAIL_FRACTION, TAIL_MIN = 16000, 0.10, 3


def rival_texts(text):
    chars = ["|" if c == " " else c for c in base_text(text)]
    return [(e[0], e[3], "".join(apply_edit(chars, e)).replace("|", " ")) for e in ortho_edits(chars, "Tamil")]


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    man = Path(a.manifest)
    df = pd.read_csv(man, dtype=str, keep_default_na=False)

    h = hashlib.sha256(open(MODEL / "model.safetensors", "rb").read()).hexdigest()
    assert h == SHA, f"model hash {h} differs from the frozen checkpoint"

    # 1. every sentence we need phonemes for, through espeak in parallel (cached on disk)
    cache_f = Path("data/espeak_cache.json")
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    need = {base_text(t) for t in df.text}
    for t in df.text:
        need |= {base_text(r) for _, _, r in rival_texts(t)}
    todo = sorted(need - set(cache))
    t0 = time.time()
    with Pool(6) as pool:
        for t, ph in zip(todo, pool.map(g2p_sentence, todo, chunksize=64)):
            cache[t] = list(ph)
    cache_f.write_text(json.dumps(cache, ensure_ascii=False))
    print(f"espeak: {len(todo)} new sentences in {time.time() - t0:.0f}s ({len(cache)} cached)", flush=True)

    # 2. model
    torch.manual_seed(0)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    fe = Wav2Vec2FeatureExtractor.from_pretrained(MODEL)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL).to(dev).eval()
    vocab = json.load(open(MODEL / "vocab.json", encoding="utf-8"))
    id2 = {i: p for p, i in vocab.items()}
    blank = vocab["<pad>"]
    ids = lambda t: [vocab[p] for p in cache[base_text(t)] if p in vocab]

    lp_cache, rows, t0 = {}, [], time.time()
    df = df.sort_values("audio_path", kind="stable")
    for n, r in enumerate(df.itertuples(), 1):
        path = (man.parent / r.audio_path).resolve()
        if path not in lp_cache:
            lp_cache = {}
            wav, sr = sf.read(path, dtype="float32", always_2d=True)
            wav = wav.mean(1)
            if sr != SR:
                wav = soxr.resample(wav, sr, SR).astype(np.float32)
            x = fe(wav, sampling_rate=SR, return_tensors="pt").input_values.to(dev)
            with torch.inference_mode():
                lp_cache[path] = torch.log_softmax(model(x).logits.float(), -1)[0].cpu()
        lp = lp_cache[path]
        base = ids(r.text)
        rivals = {}
        for pos, typ, rt in rival_texts(r.text):
            rid = tuple(ids(rt))
            if rid != tuple(base):
                rivals.setdefault(pos, set()).add(rid)
        flat = [(p, list(x)) for p, xs in rivals.items() for x in xs]
        ll = ctc_loglik(lp, [base] + [x for _, x in flat], blank)
        best = {}
        for (p, _), v in zip(flat, ll[1:]):
            best[p] = max(best.get(p, -1e18), v)
        conf = np.sort([sigmoid(ll[0] - v) for v in best.values()])
        k = max(TAIL_MIN, int(np.ceil(TAIL_FRACTION * len(conf))))
        row = dict(clip_id=r.clip_id, score=float(conf[:k].mean()) if len(conf) else np.nan, n_sounds=len(conf),
                   n_rivals_dropped=sum(1 for _ in rival_texts(r.text)) - len(flat))
        if getattr(r, "variant", "") == "k0":
            g = lp.argmax(-1).tolist()
            hyp = [id2[c] for i, c in enumerate(g) if c != blank and (i == 0 or c != g[i - 1])]
            ref = cache[base_text(r.text)]
            row.update(per_err=edit_distance(ref, hyp), per_len=len(ref))
        rows.append(row)
        if n % 200 == 0 or n == len(df):
            print(f"{n}/{len(df)} rows  {time.time() - t0:.0f}s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
