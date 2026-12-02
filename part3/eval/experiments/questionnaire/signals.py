"""Exp C: can the corpus (and the answers themselves) tell good answers from bad ones? Signals per answer, none of
which reads gold; gold acceptance is only the label they are scored against.

    digits      the stated meaning agrees with the written digits
    aligned     the reading aligns to the meaning (number atoms / copies / literals) with no unexplained number word
    cost        alignment cost per word (lower = more of the reading explained by the meaning)
    script      share of the reading's letters in the requested script
    self        share of the 5 samples whose reading has the same words as the greedy answer
    self_fact   share of the samples with the same meaning
    cross       share of the other models' answers (same question, same format) with the same words
    attest1     share of the reading's words seen >= 3 times in corpus text (train split)
    attest2     share of the reading's word bigrams seen in corpus text
"""
from __future__ import annotations

import argparse
import ast
import collections
import gzip
import itertools
import json
import re

import numpy as np

from eval.experiments.questionnaire import gold as G
from eval.experiments.questionnaire.answers import load
from frontend.questionnaire.spoken import words
from shared.paths import GEMMA_V1, OUTPUTS

SIGNALS = ("digits", "aligned", "cost", "script", "self", "self_fact", "cross", "attest1", "attest2")
SCRIPT_RE = {"hi": r"[ऀ-ॿ]", "ta": r"[஀-௿]", "en": r"[A-Za-z]"}


def corpus_counts():
    cache = OUTPUTS / "questionnaire" / "corpus_ngrams.json"
    if cache.exists():
        with open(cache, encoding="utf-8") as _fh:
            d = json.load(_fh)
        return collections.Counter(d["uni"]), collections.Counter(d["bi"])
    uni, bi = collections.Counter(), collections.Counter()
    with gzip.open(GEMMA_V1, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] != "train":
                continue
            toks = r["tokens"] if isinstance(r["tokens"], list) else ast.literal_eval(r["tokens"])
            ws = words(" ".join(toks))
            uni.update(ws)
            bi.update(f"{a} {b}" for a, b in itertools.pairwise(ws))
    bi = collections.Counter({k: v for k, v in bi.items() if v >= 2})
    with open(cache, "w", encoding="utf-8") as _fh:
        json.dump({"uni": uni, "bi": bi}, _fh, ensure_ascii=False)
    return uni, bi


def same_words(a, b):
    return bool(a) and bool(b) and words(a) == words(b)


def features(answers_by_model, uni, bi):
    rows = []
    keyed = collections.defaultdict(dict)
    for model, ans in answers_by_model.items():
        for a in ans:
            keyed[(a["fmt"], a["item"])][model] = a
    for model, ans in answers_by_model.items():
        for a in ans:
            sp = a["spoken"] or ""
            ws = words(sp)
            letters = [c for c in sp if c.isalpha()]
            f = {"digits": float(a["digits_ok"]), "aligned": float(a["aligned"]),
                     "cost": -(a["align_cost"] / max(1, len(ws))) if a["align_cost"] is not None else -10.0,
                     "script": (sum(bool(re.match(SCRIPT_RE[a["lang"]], c)) for c in letters) / len(letters)) if letters else 0.0}
            ss = [s for _, _, s in a["samples"]]
            f["self"] = sum(same_words(sp, s) for s in ss) / len(ss) if ss else 0.0
            fs = [m for _, m, _ in a["samples"]]
            f["self_fact"] = sum(m == a["meaning"] for m in fs) / len(fs) if fs and a["meaning"] else 0.0
            others = [o for m2, o in keyed[(a["fmt"], a["item"])].items() if m2 != model]
            f["cross"] = sum(same_words(sp, o["spoken"]) for o in others) / len(others) if others else 0.0
            f["attest1"] = sum(uni.get(w, 0) >= 3 for w in ws) / len(ws) if ws else 0.0
            pairs = [f"{x} {y}" for x, y in itertools.pairwise(ws)]
            f["attest2"] = sum(p in bi for p in pairs) / len(pairs) if pairs else f["attest1"]
            rows.append(dict(a, f=f))
    return rows


def logistic(X, y, Xt, l2=1e-2, steps=3000, lr=0.5):
    """L2 logistic regression by gradient descent (standardised features); returns P(accepted) for Xt."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z, Zt = (X - mu) / sd, (Xt - mu) / sd
    w, b = np.zeros(Z.shape[1]), 0.0
    yy = y.astype(float)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = p - yy
        w -= lr * (Z.T @ g / len(yy) + l2 * w)
        b -= lr * g.mean()
    return 1 / (1 + np.exp(-(Zt @ w + b)))


def auc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return float("nan")
    gt = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return gt / (len(pos) * len(neg))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--models", required=True)
    p.add_argument("--fmt", default="I2")
    a = p.parse_args()
    gold = {g["id"]: g for g in G.load("devr_tune")}
    uni, bi = corpus_counts()
    by_model = {m: [x for x in load(a.run, m, sets={"gold"}) if x["fmt"] == a.fmt] for m in a.models.split(",")}
    rows = features(by_model, uni, bi)
    for r in rows:
        r["label"] = bool(r["parsed"]) and G.correct(r["spoken"], gold[r["item"]])
    print(f"answers {len(rows)}, accepted {sum(r['label'] for r in rows)}")
    print(f"{'group':22s} " + " ".join(f"{s:>9s}" for s in SIGNALS))
    groups = ([("all", lambda r: True)] + [(m, (lambda m: lambda r: r["model"] == m)(m)) for m in by_model] +  # noqa: B023, PLC3002 - closure factory binds the loop variable; closure left as written (frozen study)
              [(f"{pa} {fa}", (lambda pa, fa: lambda r: (r["pair"], r["family"]) == (pa, fa))(pa, fa))  # noqa: B023, PLC3002 - closure factory binds the loop variable; closure left as written (frozen study)
               for pa in ("hi-en", "ta-en") for fa in ("time", "amount")])
    for name, sel in groups:
        rs = [r for r in rows if sel(r)]
        lab = [r["label"] for r in rs]
        print(f"{name:22s} " + " ".join(f"{auc([r['f'][s] for r in rs], lab):9.3f}" for s in SIGNALS)
              + f"   (n={len(rs)}, acc {100*np.mean(lab):.1f}%)")
    # combined verifier: logistic regression, cross-validated by item (all models of one item in one fold)
    X = np.array([[r["f"][s] for s in SIGNALS] for r in rows])
    y = np.array([r["label"] for r in rows])
    items = sorted({r["item"] for r in rows})
    fold = {it: k % 5 for k, it in enumerate(items)}
    pred = np.zeros(len(rows))
    for k in range(5):
        tr = np.array([fold[r["item"]] != k for r in rows])
        pred[~tr] = logistic(X[tr], y[tr], X[~tr])
    print(f"combined verifier AUC {auc(list(pred), list(y)):.3f}")
    order = np.argsort(-pred)
    for share in (0.2, 0.4, 0.6, 0.8, 1.0):
        k = int(share * len(order))
        print(f"  auto-approve top {int(100*share)}%: precision {100*y[order[:k]].mean():.1f}%")
    for t in (0.5, 0.8, 0.9, 0.95):
        sel = pred >= t
        if sel.any():
            print(f"  approve if p>={t}: yield {100*sel.mean():.1f}% precision {100*y[sel].mean():.1f}%; "
                  f"rest to a native: {int((~sel).sum())} answers")


if __name__ == "__main__":
    main()
