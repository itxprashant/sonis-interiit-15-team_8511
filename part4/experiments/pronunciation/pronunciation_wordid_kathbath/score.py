#!/usr/bin/env python3
"""Word decisions on data/items.csv, one model per run.

  --model letters : facebook/mms-1b-all @ 3d33597e, hin adapter, Devanagari letters
                    (as ../pronunciation_scorer). Also writes the ASR-baseline decision from the
                    same model's greedy transcript (as ../pronunciation_baseline).
  --model phoneme : xnpx/wav2vec2-large-xlsr-ipa-phonemes @ b49467ed + g2p_hi.py, <unk> between
                    words (as ../pronunciation_phoneme_hindi).
For each item: margin = log P(sentence with the spoken word) - log P(sentence with the partner),
the same rule as predicted_word in Part 4. Correct if margin > 0; margin == 0 (the two texts are
identical to the model) is 'unclear'. ASR: correct if the transcript has the spoken word and
not the partner, wrong if the reverse, otherwise unclear.
Writes results/decisions_<model>.csv.
"""
import argparse
import glob
import io
import math
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch
from scipy.signal import resample_poly

from g2p_hi import g2p
from gop_core import base_text, ctc_loglik, SR

PARQ = sorted(glob.glob(str(__import__("pathlib").Path.home()) + "/.cache/huggingface/hub/datasets--ai4bharat--Kathbath/snapshots/"
                        "5b9e92849222026d9141acba4e8434fe816396bf/hindi/valid-*.parquet"))
MODELS = {"letters": ("facebook/mms-1b-all", "3d33597edbdaaba14a8e858e2c8caa76e3cec0cd"),
          "phoneme": ("xnpx/wav2vec2-large-xlsr-ipa-phonemes", "b49467edc29244a0deb63afeca52f137f88ecc90")}


def audio_from_bytes(b):
    a, sr = sf.read(io.BytesIO(b), always_2d=True)
    a = a.mean(axis=1)
    if sr != SR:
        g = math.gcd(sr, SR)
        a = resample_poly(a, SR // g, sr // g)
    a = a.astype(np.float32)
    return (a - a.mean()) / (a.std() + 1e-7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N clips only (smoke test)")
    a = ap.parse_args()
    from transformers import AutoProcessor, Wav2Vec2ForCTC
    mid, rev = MODELS[a.model]
    proc = AutoProcessor.from_pretrained(mid, revision=rev)
    model = Wav2Vec2ForCTC.from_pretrained(mid, revision=rev).eval()
    if a.model == "letters":
        proc.tokenizer.set_target_lang("hin")
        model.load_adapter("hin", revision=rev)
    vocab = proc.tokenizer.get_vocab()
    inv = {v: k for k, v in vocab.items()}
    blank = vocab["<pad>"]

    if a.model == "letters":
        def ids(words):
            syms = ["|" if ch == " " else ch for ch in " ".join(words) if ch != "़"]
            return [vocab[s] for s in syms if s in vocab]
    else:
        def ids(words):
            return [vocab["<unk>"] if p == "|" else vocab[p] for p in g2p(" ".join(words))
                    if p == "|" or p in vocab]

    clips = pd.read_csv("data/clips.csv").set_index("clip")
    items = pd.read_csv("data/items.csv")
    tabs = [pq.read_table(f, columns=["audio_filepath"]) for f in PARQ]
    out, t0 = [], time.time()
    groups = list(items.groupby("clip", sort=False))[:a.limit or None]
    for n, (clip, g) in enumerate(groups, 1):
        c = clips.loc[clip]
        audio = audio_from_bytes(tabs[int(c.shard)].column("audio_filepath")[int(c.row)].as_py()["bytes"])
        x = proc(audio, sampling_rate=SR, return_tensors="pt").input_values
        with torch.inference_mode():
            lp = torch.log_softmax(model(x).logits.float(), -1)[0]
        words = base_text(c.text).split()
        seqs = [ids(words)]
        for r in g.itertuples():
            w = list(words); w[r.pos] = r.partner
            seqs.append(ids(w))
        ll = ctc_loglik(lp, seqs, blank)
        if a.model == "letters":
            best = lp.argmax(-1).tolist()
            hyp = "".join(inv[i] for k, i in enumerate(best) if i != blank and (k == 0 or i != best[k - 1]))
            heard = set(hyp.replace("|", " ").split())
        for r, v, s in zip(g.itertuples(), ll[1:], seqs[1:]):
            row = dict(item=r.Index, margin=(ll[0] - v) if s != seqs[0] else 0.0)
            if a.model == "letters":
                sp, pa = r.spoken.replace("़", ""), r.partner.replace("़", "")
                row["asr"] = "correct" if sp in heard and pa not in heard else \
                             "wrong" if pa in heard and sp not in heard else "unclear"
            out.append(row)
        if n % 250 == 0 or n == len(groups):
            print(f"{n}/{len(groups)} clips  {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(out).to_csv(f"results/decisions_{a.model}.csv", index=False)
    print(f"wrote {len(out)} decisions -> results/decisions_{a.model}.csv")


if __name__ == "__main__":
    main()
