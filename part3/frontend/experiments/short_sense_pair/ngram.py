"""A classic feature-based chooser (README.md "Phase 3": Sproat et al. 2001's non-standard-word disambiguation shape).

    python -m frontend.experiments.short_sense_pair.ngram --data <contraction.jsonl ...> --out <run dir>

One logistic regression per family over hand-named context features: the form's spelling, the words at offsets -3..+3
and their shapes (number, date, capitalised, native script, upper case), the punctuation on the form, a bag of words
within 10 words, the form at a sentence start. C is chosen on val macro from a fixed grid. CPU, seconds. Writes
``scores_ngram_{val,devr,devs}.jsonl`` (log-probabilities, finetune.py's format) and ``meta.json`` (``deterministic``).
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from . import data, evalsets
from .finetune import _dump, _items, _macro, _views

GRID = (0.1, 0.3, 1.0, 3.0, 10.0)
_DATE = re.compile(r"^\d{1,4}[./-]\d{1,2}([./-]\d{1,4})?$")
_PUNCT = re.compile(r"^\W+|\W+$")


def _shape(w: str) -> str:
    c = _PUNCT.sub("", w)
    if not c:
        return "punct"
    if _DATE.match(c):
        return "date"
    if any(ch.isdigit() for ch in c):
        return "num"
    if any("ऀ" <= ch <= "෿" for ch in c):
        return "native"
    if c.isupper() and len(c) > 1:
        return "upper"
    if c[0].isupper():
        return "cap"
    return "lower"


def feats(v) -> dict[str, float]:
    x, y = v["span"]
    text = v["text"]
    left, form, right = text[:x].split(), text[x:y], text[y:].split()
    f = {"form=" + form: 1.0, "formlow=" + form.lower().rstrip("."): 1.0, "formshape=" + _shape(form): 1.0,
         "formdot=" + str(form.endswith(".")): 1.0, "bias": 1.0}
    if right and right[0][:1] in ",:;)":
        f["after_punct=" + right[0][:1]] = 1.0
    if not left or left[-1][-1:] in ".!?।":
        f["sent_start"] = 1.0
    for k in range(1, 4):
        for side, words, j in (("L", left, -k), ("R", right, k - 1)):
            if (side == "L" and len(left) >= k) or (side == "R" and len(right) > k - 1):
                w = words[j]
                f[f"{side}{k}={_PUNCT.sub('', w).lower()}"] = 1.0
                f[f"{side}{k}shape={_shape(w)}"] = 1.0
    for w in left[-10:] + right[:10]:
        c = _PUNCT.sub("", w).lower()
        if c:
            f["bow=" + c] = 1.0
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    rows = {s: [r for p in a.data for r in data.load(s, Path(p))] for s in ("train", "val")}
    train, val = _views(_items(rows["train"]), True), _views(_items(rows["val"]), True)
    evals = {"devr": _views(evalsets.devr(), True), "devs": _views(evalsets.devs(), True)}
    keys = sorted({v["key"] for v in train})

    def fit(c):
        models = {}
        for key in keys:
            tv = [v for v in train if v["key"] == key]
            vec = DictVectorizer()
            X = vec.fit_transform([feats(v) for v in tv])
            ys = [v["gold"] for v in tv]
            if len(set(ys)) < 2:
                models[key] = (vec, None, ys[0])
                continue
            models[key] = (vec, LogisticRegression(C=c, max_iter=2000).fit(X, ys), None)
        return models

    def score(models, views):
        out = []
        for v in views:
            vec, lr, only = models.get(v["key"], (None, None, None))
            if vec is None:
                out += [0.0 for _ in v["cands"]]
                continue
            if lr is None:
                out += [0.0 if c["sense"] == only else math.log(1e-6) for c in v["cands"]]
                continue
            p = dict(zip(lr.classes_, lr.predict_log_proba(vec.transform([feats(v)]))[0]))
            out += [float(p.get(c["sense"], math.log(1e-6))) for c in v["cands"]]
        return out

    grid = {}
    for c in GRID:
        m = fit(c)
        grid[c] = (_macro(val, score(m, val)), m)
        print(json.dumps(dict(C=c, val=round(grid[c][0], 2))), flush=True)
    c = max(GRID, key=lambda k: grid[k][0])
    best, models = grid[c]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    _dump(out / "scores_ngram_val.jsonl", val, score(models, val), 0)
    for name, ev in evals.items():
        _dump(out / f"scores_ngram_{name}.jsonl", ev, score(models, ev), 0)
    (out / "meta.json").write_text(json.dumps(dict(arch="ngram", heads=["ngram"], best_val={"ngram": best}, C=c, data=a.data,
                                                   train=len(train), val=len(val), deterministic=True,
                                                   grid={str(k): v[0] for k, v in grid.items()}), indent=1), encoding="utf-8")
    print(json.dumps(dict(C=c, best_val=round(best, 2))))


if __name__ == "__main__":
    main()
