"""ECAPA and WavLM-SV cosine for arbitrary audio pairs.

Usage: python scoring/pair_sim.py pairs.json out.csv
pairs.json: [{"id": ..., "a": wav path, "b": wav path}, ...]
Writes id, ecapa, wavlm. Models as in scoring/models.py.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from scoring.models import Speaker  # noqa: E402

PAIR_SIM = Path(__file__).resolve()


def main(pairs_path, out_path):
    spk = Speaker()
    pairs = json.loads(Path(pairs_path).read_text())
    rows = []
    for i, p in enumerate(pairs):
        e, w = spk.sim(p["a"], p["b"])
        rows.append({"id": p["id"], "ecapa": e, "wavlm": w})
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(pairs)}", flush=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print("saved", out_path, len(rows))


if __name__ == "__main__":
    main(*sys.argv[1:3])
