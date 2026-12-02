"""probe: logistic regression on frozen ``sim_pair`` features of each candidate (README.md).

    python -m frontend.experiments.short_sense_pair.probe      # after encode.py; -> outputs/short_sense_pair/scores_probe_<set>.jsonl

Features per candidate: [CLS], form x candidate, abs(form - candidate), cosine (one layer). Label: the candidate is a
spelling of the gold meaning. Trained on the contraction train split; layer and C chosen on contraction val (macro over
meanings of the argmax). Scores (decision function) are written for val, dev-S and dev-R.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .encode import OUT

LAYERS = ("last", "l4")
CS = (0.01, 0.1, 1.0)


def load(name: str, out: Path = OUT):
    z = np.load(out / f"enc_{name}.npz")
    rows = [json.loads(l) for l in (out / f"enc_{name}.jsonl").open(encoding="utf-8")]
    return z, rows


def features(z, layer: str) -> np.ndarray:
    f = z[f"f_{layer}"].astype(np.float32)
    c = z[f"c_{layer}"].astype(np.float32)
    cos = z[f"sim_pair_{layer}"].astype(np.float32)[:, None]
    return np.concatenate([z["cls"].astype(np.float32), f * c, np.abs(f - c), cos], axis=1)


def macro(rows, scores) -> float:
    """argmax per item (a meaning's score = best over its spellings), mean accuracy over gold meanings"""
    items: dict[str, dict[str, float]] = {}
    gold = {}
    for r, s in zip(rows, scores):
        d = items.setdefault(r["id"], {})
        d[r["sense"]] = max(d.get(r["sense"], -1e9), float(s))
        gold[r["id"]] = r["gold"]
    by: dict[str, list[bool]] = {}
    for i, d in items.items():
        by.setdefault(gold[i], []).append(max(d, key=d.get) == gold[i])
    return 100 * sum(sum(x) / len(x) for x in by.values()) / len(by)


def dump(path: Path, rows, scores, extra: dict):
    with path.open("w", encoding="utf-8") as fh:
        for r, s in zip(rows, scores):
            fh.write(json.dumps(dict(id=r["id"], sense=r["sense"], word=r["word"], score=float(s), **extra),
                                ensure_ascii=False, sort_keys=True) + "\n")


def main(out: Path = OUT):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    ztr, rtr = load("train", out)
    zva, rva = load("val", out)
    ytr = np.array([r["sense"] == r["gold"] for r in rtr])
    grid = []
    for layer in LAYERS:
        xtr, xva = features(ztr, layer), features(zva, layer)
        sc = StandardScaler().fit(xtr)
        xtr, xva = sc.transform(xtr), sc.transform(xva)
        for C in CS:
            m = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(xtr, ytr)
            v = macro(rva, m.decision_function(xva))
            grid.append(dict(layer=layer, C=C, val=v))
            print(grid[-1], flush=True)
    best = max(grid, key=lambda g: g["val"])
    layer, C = best["layer"], best["C"]
    xtr = features(ztr, layer)
    sc = StandardScaler().fit(xtr)
    m = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(sc.transform(xtr), ytr)
    for name in ("val", "devs", "devr"):
        z, rows = load(name, out)
        dump(out / f"scores_probe_{name}.jsonl", rows, m.decision_function(sc.transform(features(z, layer))),
             dict(layer=layer, C=C))
    (out / "probe_grid.json").write_text(json.dumps(dict(grid=grid, chosen=best), indent=1), encoding="utf-8")
    print("chosen", best)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    main(Path(ap.parse_args().out))
