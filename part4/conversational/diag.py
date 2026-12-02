"""Why does the last word get almost no time? Alignment vs silence-detector bounds on a few clips."""
import os
import numpy as np, pandas as pd, glob
from common import SR, words_of, silence_mask, LANGS
from extract import Aligner, load_group
O = os.environ.get("CONV_OUT", "out/v1")
f = pd.concat([pd.read_parquet(p) for p in glob.glob(O + "/features/*.parquet")])
m = pd.read_parquet(O + "/manifest.parquet")
f = f[(f.source == "iv") & (f.speed == 1)]
al = Aligner("hin", "cuda")
for style in ("Read", "Extempore"):
    x = f[(f.lang == "hi") & (f["style"] == style)]
    for tag, y in (("short_last", x[x.last_len < 0.15].head(8)), ("ok_last", x[x.last_len > 0.8].head(4))):
        for u, g in m[m.uid.isin(y.uid)].groupby("file"):
            for r, w in load_group("iv", u, g):
                words = words_of(r["text"]); sil = silence_mask(w); v = np.flatnonzero(~sil)
                lp = al.emissions([w])[0]; spans, conf = al.align(lp, words, len(w) / SR, speech_end=v[-1] * .01)
                greedy = lp.argmax(-1).numpy(); nb = np.flatnonzero(greedy != al.blank); step = len(w) / SR / len(greedy)
                inv = {i: c for c, i in al.vocab.items()}
                hyp, prev = [], None
                for t in greedy:
                    if t != prev and t != al.blank: hyp.append(inv[t])
                    prev = t
                rms = [round(float(10 * np.log10(np.mean(w[int(k * SR):int((k + .25) * SR)] ** 2) + 1e-10))) for k in np.arange(0, len(w) / SR - .24, .25)]
                print(f"--- {style} {tag} dur {len(w)/SR:.2f} voiced {v[0]*.01:.2f}-{v[-1]*.01:.2f} greedy_nonblank {nb[0]*step if len(nb) else -1:.2f}-{nb[-1]*step if len(nb) else -1:.2f} conf {conf:.2f}")
                print("   ref:", " ".join(words)); print("   hyp:", "".join(hyp).replace("|", " "))
                print("   last spans:", [(round(a, 2), round(b, 2)) for a, b in spans[-4:]]); print("   dB/0.25s:", rms)
