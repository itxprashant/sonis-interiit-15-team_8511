"""The metric: how conversational a clip sounds, 0 (read aloud) to 1 (conversational). Needs a GPU and the clip's transcript.

    python predict.py --manifest clips.csv --out scores.csv        # columns: clip_id, audio_path, language (hi|ta), text

conversational  the main score: full audio + timing, trained on real speech and TTS, calibrated.
delivery        audio below 400 Hz + timing: less accurate, but cannot lean on the choice of words.
Both are calibrated probabilities of the conversational class (50/50 prior), not a human-rated degree.
Empty: under 4 words, almost no sound, text that cannot be aligned, or another language."""
import argparse
import os

import joblib
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch

from common import LANGS, SR, features, silence_mask, words_of
from extract import Aligner, Encoder, lowpass, trim
import metric  # (the saved models are train.Model with a metric.Net inside)

RUN = os.environ.get("CONV_RUN", os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))
SCORES = ("conversational", "delivery")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", default=RUN, help="folder with metric_*.joblib")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    man = pd.read_csv(a.manifest)
    man["lang"] = man.language.astype(str).str[:2]
    enc, rows, full, low = Encoder(device), [], [], []
    for lang, g in man[man.lang.isin(LANGS)].groupby("lang"):
        al = Aligner(LANGS[lang][2], device)
        for r in g.to_dict("records"):
            y, sr = sf.read(r["audio_path"], dtype="float32", always_2d=True)
            y = y.mean(axis=1)
            if sr != SR:
                y = librosa.resample(y, orig_sr=sr, target_sr=SR)
            words, v = words_of(str(r["text"])), np.flatnonzero(~silence_mask(y))
            if len(words) < 4 or len(v) < 20 or len(y) < SR:
                continue
            spans, _ = al.align(al.emissions([y])[0], words, len(y) / SR, speech_end=v[-1] * 0.01)
            f = features(y, words, spans) if spans and all(s[0] is not None for s in spans) else None
            if f is None:
                continue
            c = trim(y)
            full.append(enc([c])[0]); low.append(enc([lowpass(c)])[0])
            rows.append(dict(f, clip_id=r["clip_id"], lang=lang))
    out = man[["clip_id"]].copy()
    if rows:
        d = pd.DataFrame(rows)
        S = dict(d=d, full=np.array(full, np.float32), low=np.array(low, np.float32))
        for col in SCORES:
            m = joblib.load(f"{a.run}/metric_{col}.joblib")
            d[col] = metric.apply_cal(d, metric.logits(m["models"], S, np.arange(len(d))), m["platt"]).round(4)
        out = out.merge(d[["clip_id", "wpm"] + list(SCORES)], on="clip_id", how="left")
    out.to_csv(a.out, index=False)
    print(f"scored {len(rows)} of {len(man)}")


if __name__ == "__main__":
    main()
