"""Regression of the Tamil P6 scoring functions against P6's own stored outputs, from the cached CTC
log-posteriors of the P6 study (no model is loaded).

  python -m pronunciation.tests.check_p6_tamil_cached [--p6_dir ../TTSCOMP_main/pronunciation_p6] [--n 900]

For every Kathbath Tamil row (k0 / k1 / k3 texts of 300 clips) of results/p6_final_ta_rows.csv it recomputes the
clip score with pronunciation.p6_tamil (own edit builder, combine, shift, worst-3% mean log q) from
data/post/{mms_tam,cdac_ta,conf_ta}/<clip>.npy and compares log(score) with the stored `p6_choice` column.
This checks the arithmetic and the symbol conversion, NOT the live models (see README: live check status).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import p6_tamil as P

DEFAULT_DIR = Path(__file__).resolve().parents[3] / "TTSCOMP_main" / "pronunciation_p6"


def load_models(p6_dir):
    """model -> (symbol converter, folder of its cached posteriors)"""
    out = {}
    for m in P.MODELS:
        d = Path(p6_dir) / "data" / "post" / m
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        if m == "conf_ta":
            lst = [None] * len(meta["vocab"])
            for t, i in meta["vocab"].items():
                lst[i] = t
            conv = P.Pieces(lst, meta["blank"])
        else:
            conv = P.Letters(meta["vocab"], meta["blank"])
        out[m] = (conv, d)
    return out


def run(p6_dir=DEFAULT_DIR, n=None, seed=0):
    import torch
    rows = pd.read_csv(Path(p6_dir) / "results" / "p6_final_ta_rows.csv", dtype=str, keep_default_na=False)
    if n and n < len(rows):
        rows = rows.sample(n=n, random_state=seed)
    models = load_models(p6_dir)
    cache, diffs, rank_new, rank_old = {}, [], [], []
    for r in rows.itertuples(index=False):
        stem = Path(r.audio_path).stem
        if stem not in cache:
            cache = {stem: {m: torch.from_numpy(np.load(d / f"{stem}.npy")) for m, (_, d) in models.items()}}
        tables = {m: P.edit_table(cache[stem][m], r.text, models[m][0])[1] for m in P.MODELS}
        lq = P.clip_log_q([g for g, _, _ in P.positions(P.combine(tables)).values()])
        diffs.append(abs(lq - float(r.p6_choice)))
        rank_new.append(lq)
        rank_old.append(float(r.p6_choice))
    d = np.array(diffs)
    return {"rows": len(d), "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
            "spearman": float(pd.Series(rank_new).corr(pd.Series(rank_old), method="spearman"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p6_dir", default=str(DEFAULT_DIR))
    ap.add_argument("--n", type=int, default=None, help="random subset of the 900 rows (default all)")
    a = ap.parse_args()
    r = run(a.p6_dir, a.n)
    print(json.dumps(r))
    if r["max_abs_diff"] > 1e-3:
        raise SystemExit("MISMATCH with the stored P6 scores")


if __name__ == "__main__":
    main()
