#!/usr/bin/env python3
"""Score every synthesized audio against the TRUE text with four scorers (one forward pass per model):
  S         our frozen system: Hindi xnpx phonemes / Tamil MMS letters, worst-10% GOP
  S_mean    the same with a plain mean (our aggregation removed)
  IC        the declared baseline: IndicConformer CTC GOP, plain mean
  IC_w10    IndicConformer acoustics with our worst-10% aggregation
Writes results/scores.csv.
"""
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "TTSCOMP"))
from baselines.pron_indicconformer_gop import IndicConformerCTC  # noqa: E402
from pronunciation.models import LetterEngine, PhonemeEngine  # noqa: E402

man = pd.read_csv("data/manifest.csv", dtype=str, keep_default_na=False)
ic = IndicConformerCTC()
rows, t0 = [], time.time()
for lang in ("Hindi", "Tamil"):
    eng = PhonemeEngine("cpu") if lang == "Hindi" else LetterEngine("tam", "cpu")
    sub = man[man.language == lang]
    for n, r in enumerate(sub.itertuples(index=False), 1):
        p = Path("data") / r.audio_path
        s, ns, _ = eng.score(p, r.text, how="worst10")
        sm, _, _ = eng.score(p, r.text, how="mean")
        i, ni, _ = ic.score(p, r.text, lang, how="mean")
        iw, _, _ = ic.score(p, r.text, lang, how="worst10")
        rows.append(dict(clip_id=r.clip_id, S=s, S_mean=sm, IC=i, IC_w10=iw, n_S=ns, n_IC=ni))
        if n % 50 == 0 or n == len(sub):
            print(f"{lang}: {n}/{len(sub)} clips  {time.time() - t0:.0f}s", flush=True)
    del eng
pd.DataFrame(rows).to_csv("results/scores.csv", index=False)
print("wrote", len(rows))
