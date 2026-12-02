#!/usr/bin/env python3
"""The package's IndicConformerEngine must compute exactly what the declared baseline computes
(baselines/pron_indicconformer_gop.py, the code whose GOPs were evaluated when the system was chosen):
same number of checked sounds and the same clip score for mean, worst10 and worst1 (|diff| < 1e-6), on every
Hindi clip of a manifest.
  python -m pronunciation.tests.check_ic_equivalence --manifest ../PART_4_DS_full/inputs/manifest.csv
"""
import argparse
from pathlib import Path

import pandas as pd

from baselines.pron_indicconformer_gop import IndicConformerCTC
from pronunciation.models import IndicConformerEngine
from pronunciation.score import language_of, resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    M = Path(ap.parse_args().manifest)
    man = pd.read_csv(M, dtype=str, keep_default_na=False)
    man = man[man.language.map(language_of) == "Hindi"]
    base, eng = IndicConformerCTC(), IndicConformerEngine("Hindi")
    bad = rows = 0
    for r in man.itertuples(index=False):
        p = resolve(r.audio_path, M)
        rows += 1
        for h in ("mean", "worst10", "worst1"):
            bs, bn, _ = base.score(p, r.text, "Hindi", how=h)
            es, en, _ = eng.score(p, r.text, how=h)
            if not ((bs is None and es is None) or (bs is not None and es is not None and abs(bs - es) < 1e-6 and bn == en)):
                bad += 1
                print(f"MISMATCH {r.clip_id} {h}: baseline {bs} ({bn}) vs package {es} ({en})")
    print(f"{rows} Hindi clips x 3 aggregations: " + ("ALL IDENTICAL" if bad == 0 else f"{bad} MISMATCHES"))
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
