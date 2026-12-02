"""Second speaker metric for every v3 output (omni env): ECAPA-TDNN next to the PS's WavLM-SV.

Seed-VC's own speaker encoder is CAM++, so ECAPA is not the model the converter optimises. Columns per
(system, key):
  ecapa       output vs enrollment
  ecapa_real  output vs the real recording (N->en rows only)
  ecapa_nat   output vs the native Hindi/Tamil voice used by the cascade (same gender)
  sim_nat     WavLM-SV, output vs that native voice
Inputs: L4/scores.csv (L4 systems) and V3_OUT/scores_cascade.csv (if present). Rows whose audio is not on this
cluster are skipped and counted. Writes V3_OUT/scores_ecapa.csv and V3_OUT/ref_pairs.csv (every enrollment and
native voice against each other, for scale).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import L4, NATIVE_DIR, V3_OUT, load_v3_items  # noqa: E402
from scoring.models import Speaker  # noqa: E402


def main():
    spk = Speaker()
    items = {it["key"]: it for it in load_v3_items(targets=None)}
    nat = json.loads((NATIVE_DIR / "native_ref.json").read_text())
    frames = [pd.read_csv(L4 / "scores.csv")]
    if (V3_OUT / "scores_cascade.csv").exists():
        frames.append(pd.read_csv(V3_OUT / "scores_cascade.csv"))
    df = pd.concat(frames)
    present = df.path.map(lambda p: Path(p).exists())
    print(f"{present.sum()} of {len(df)} rows have their audio here; the rest are skipped")
    df = df[present]

    rows = []
    for i, r in enumerate(df.itertuples()):
        it = items[r.key]
        row = {"key": r.key, "system": r.system, "ecapa": spk.sim(r.path, it["enroll"])[0],
               "ecapa_real": np.nan, "ecapa_nat": np.nan, "sim_nat": np.nan}
        if it["ref_path"] and r.system != "real" and Path(it["ref_path"]).exists():
            row["ecapa_real"] = spk.sim(r.path, it["ref_path"])[0]
        if it["tgt"] in ("hi", "ta"):
            row["ecapa_nat"], row["sim_nat"] = spk.sim(r.path, nat[f"{it['tgt']}_{it['gender']}"]["path"])
        rows.append(row)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(df)}", flush=True)

    V3_OUT.mkdir(parents=True, exist_ok=True)
    out = V3_OUT / "scores_ecapa.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("saved", out, len(rows))

    refs = sorted({it["enroll"] for it in items.values()}) + [v["path"] for v in nat.values()]
    names = [Path(p).stem for p in refs]
    pairs = []
    for a, pa in zip(names, refs):
        for b, pb in zip(names, refs):
            if a < b:
                e, w = spk.sim(pa, pb)
                pairs.append({"a": a, "b": b, "ecapa": e, "wavlm": w})
    pd.DataFrame(pairs).to_csv(V3_OUT / "ref_pairs.csv", index=False)
    print(pd.DataFrame(pairs).round(3).to_string())


if __name__ == "__main__":
    main()
