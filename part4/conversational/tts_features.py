"""The same features as extract.py, for the TTS clips: <out>/features/*.{parquet,npz} and <out>/manifest.parquet."""
import argparse
import glob
import os

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from common import LANGS, SR, features, silence_mask, words_of
from extract import Aligner, Encoder, lowpass, trim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meta = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{a.out}/meta_*.csv"))], ignore_index=True)
    meta["uid"] = np.arange(len(meta))
    os.makedirs(a.out + "/features", exist_ok=True)
    meta.assign(file=meta.key, row=0)[["uid", "file", "row", "text"]].to_parquet(a.out + "/manifest.parquet")
    enc, failed = Encoder("cuda"), 0
    for lang, g in meta.groupby("lang"):
        al = Aligner(LANGS[lang][2], "cuda")
        rows, full, low = [], [], []
        for k, r in enumerate(g.to_dict("records")):
            y, sr = sf.read(f"{a.out}/wav/{r['key']}.wav", dtype="float32")
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
            v, words, f = np.flatnonzero(~silence_mask(y)), words_of(r["text"]), None
            if len(y) >= SR and len(v) >= 20:
                spans, conf = al.align(al.emissions([y])[0], words, len(y) / SR, speech_end=v[-1] * 0.01)
                if spans and all(s[0] is not None for s in spans):
                    f = features(y, words, spans)
            if f is None:
                failed += 1
                continue
            c = trim(y)
            full.append(enc([c])[0]); low.append(enc([lowpass(c)])[0])
            rows.append(dict(uid=r["uid"], source="tts_" + r["system"], lang=lang, style=r["style"], speaker=r["speaker"],
                             split=r["split"], task=r["text_style"], speed=1.0, duration=len(y) / SR, aug=0, align_score=conf,
                             pair=r["pair"], **f))
            if k % 500 == 0:
                print(f"{lang} {k}/{len(g)}", flush=True)
        np.savez(f"{a.out}/features/{lang}.npz", uid=np.array([r["uid"] for r in rows]), full=np.array(full), low=np.array(low))
        pd.DataFrame(rows).to_parquet(f"{a.out}/features/{lang}.parquet")
    print(f"DONE {len(meta) - failed} clips, {failed} failed")


if __name__ == "__main__":
    main()
