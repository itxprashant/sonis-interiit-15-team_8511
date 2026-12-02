"""Fit and test a pause predictor on natural read speech: does a boundary get a pause, and how long?

    python -m eval.experiments.prosody_research.pause_model fit outputs/prosody_research/runs/<run>/out --dest <dir>

Input: the boundary rows of ``natural.py`` (IndicTTS, one female and one male native speaker per language). Output of
the predictor at a boundary outside every protected group: pause or no pause, and a duration. It never edits a word.

Compared on the **held-out speaker** (fit on one voice, test on the other, both directions) and on held-out text:
  marks     pause exactly where the text has a mark (the fixed rule a phrase plan uses by default)
  rates     the training speaker's pause rate and median pause per mark class (a fixed rule fitted to data)
  logistic  a logistic model on what the handoff knows before any audio exists: the mark, the words and syllables since
            the last mark or pause, the words to the next mark, the position in the utterance, its length
The duration model is a ridge regression on log-seconds over the same features, against the per-class median.

The weights are written as plain JSON (``frontend.handoff.pause`` reads them without scikit-learn). Trained on
monolingual speech: it knows nothing about pauses at a change of language, and says so in its record.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from frontend.handoff.pause import FEATURES, features, predict

from eval.experiments.prosody_research.acoustics import PAUSE_S

MARKS = ("none", "minor", "major")


def load(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def matrix(rows):
    return np.array([features(r) for r in rows], dtype=float)


def fit_logistic(rows):
    from sklearn.linear_model import LogisticRegression
    x, y = matrix(rows), np.array([r["pause"] for r in rows], dtype=int)
    mean, scale = x.mean(axis=0), x.std(axis=0) + 1e-9
    model = LogisticRegression(C=1.0, max_iter=2000)
    model.fit((x - mean) / scale, y)
    return {"mean": mean.tolist(), "scale": scale.tolist(), "coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0])}


def fit_duration(rows):
    from sklearn.linear_model import Ridge
    paused = [r for r in rows if r["pause"]]
    x, y = matrix(paused), np.log(np.array([r["gap"] for r in paused]))
    mean, scale = x.mean(axis=0), x.std(axis=0) + 1e-9
    model = Ridge(alpha=1.0)
    model.fit((x - mean) / scale, y)
    return {"mean": mean.tolist(), "scale": scale.tolist(), "coef": model.coef_.tolist(), "intercept": float(model.intercept_)}


def fit_rates(rows):
    out = {}
    for mark in MARKS:
        g = [r for r in rows if r["mark"] == mark]
        paused = sorted(r["gap"] for r in g if r["pause"])
        out[mark] = {"rate": len(paused) / max(len(g), 1), "median_s": paused[len(paused) // 2] if paused else None, "n": len(g)}
    return out


def fit(rows):
    return {"features": list(FEATURES), "pause": fit_logistic(rows), "duration": fit_duration(rows), "rates": fit_rates(rows),
                "pause_threshold_s": PAUSE_S, "trained_boundaries": len(rows)}


def scores(rows, prob, decide, seconds):
    """Decision and duration quality of one predictor on ``rows``."""
    y = np.array([r["pause"] for r in rows], dtype=bool)
    p = np.clip(np.array(prob, dtype=float), 1e-6, 1 - 1e-6)
    d = np.array(decide, dtype=bool)
    tp, fp, fn = int((d & y).sum()), int((d & ~y).sum()), int((~d & y).sum())
    order = np.argsort(p)
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    pos, neg = int(y.sum()), int((~y).sum())
    auc = (ranks[y].sum() - pos * (pos + 1) / 2) / (pos * neg) if pos and neg else float("nan")
    both = [i for i in range(len(rows)) if y[i] and d[i] and seconds[i]]
    err = [abs(seconds[i] - rows[i]["gap"]) for i in both]
    return {"n": len(rows), "pauses": pos, "accuracy": round(float((d == y).mean()), 4), "precision": round(tp / max(tp + fp, 1), 4),
                "recall": round(tp / max(tp + fn, 1), 4), "f1": round(2 * tp / max(2 * tp + fp + fn, 1), 4), "auc": round(float(auc), 4),
                "log_loss": round(float(-(y * np.log(p) + (~y) * np.log(1 - p)).mean()), 4),
                "duration_mae_ms": round(1000 * float(np.mean(err)), 1) if err else None, "duration_n": len(err)}


def evaluate(train, test):
    model = fit(train)
    rates = model["rates"]
    out = {}
    out["marks"] = scores(test, [0.95 if r["mark"] != "none" else 0.05 for r in test], [r["mark"] != "none" for r in test],
                          [rates[r["mark"]]["median_s"] for r in test])
    out["rates"] = scores(test, [rates[r["mark"]]["rate"] for r in test], [rates[r["mark"]]["rate"] >= 0.5 for r in test],
                          [rates[r["mark"]]["median_s"] for r in test])
    got = [predict(model, r) for r in test]
    out["logistic"] = scores(test, [g[0] for g in got], [g[0] >= 0.5 for g in got], [g[1] for g in got])
    return out, model


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    f = sub.add_parser("fit")
    f.add_argument("out", type=Path, help="folder with natural_<lang>.boundaries.jsonl")
    f.add_argument("--dest", type=Path, required=True)
    a = p.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    report = {}
    for path in sorted(a.out.glob("natural_*.boundaries.jsonl")):
        lang = path.name.split("_")[1].split(".")[0]
        rows = [r for r in load(path) if r["sure"]]
        speakers = sorted({r["speaker"] for r in rows})
        by_speaker = {}
        for held in speakers:
            train, test = [r for r in rows if r["speaker"] != held], [r for r in rows if r["speaker"] == held]
            by_speaker[held], _ = evaluate(train, test)
        utterances = sorted({r["utterance"] for r in rows})
        cut = set(utterances[::5])                                 # every fifth utterance: held-out text, both speakers
        by_text, _ = evaluate([r for r in rows if r["utterance"] not in cut], [r for r in rows if r["utterance"] in cut])
        final = fit(rows)
        final.update(language=lang, source="IndicTTS read speech (CC-BY-4.0 mirror), one female and one male native speaker",
                     speakers=speakers, limits="monolingual read speech: no evidence about pauses at a change of language or inside spelled codes")
        (a.dest / f"pause_{lang}.json").write_text(json.dumps(final, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        report[lang] = {"boundaries": len(rows), "speakers": speakers, "held_out_speaker": by_speaker, "held_out_text": by_text, "rates": final["rates"]}
    (a.dest / "pause_report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for lang, r in report.items():
        print(f"== {lang}: {r['boundaries']} boundaries; pause rate and median by mark:",
              {m: (round(v['rate'], 3), v['median_s']) for m, v in r["rates"].items()})
        for held, table in list(r["held_out_speaker"].items()) + [("text", r["held_out_text"])]:
            for name, s in table.items():
                print(f"   held-out {held:7s} {name:9s} acc {s['accuracy']:.3f} f1 {s['f1']:.3f} auc {s['auc']:.3f} "
                      f"log-loss {s['log_loss']:.3f} duration MAE {s['duration_mae_ms']} ms (n={s['duration_n']})")


if __name__ == "__main__":
    main()
