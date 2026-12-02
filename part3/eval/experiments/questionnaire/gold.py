"""Gold fact spans for the questionnaire study: TIME and MONEY facts of the eval sets, with their reply, the reading
language of the span, the accepted readings and the forbidden ones.

    python -m eval.experiments.questionnaire.gold            # prints counts and the hand-regex baseline per set

Sets (``SETS``): ``devr_tune`` (answer-quality gold, Exp A/C), ``devr_hold`` and ``validation`` (final scoring of compiled
renderers). The ``test`` split is never read. The hand regex is scored here only as the incumbent (ruler, not teacher).
"""
from __future__ import annotations

import collections
import json
import re

from eval.scoring.text import appears_in
from shared.paths import EVAL

DEVR = EVAL / "data" / "devr" / "final.jsonl"
CLEAN = EVAL / "data" / "clean" / "final.jsonl"
SETS = ("devr_tune", "devr_hold", "validation")
FAMILY_OF = {"MONEY": "amount"}


def family(f):
    if f["cls"] == "MONEY":
        return "amount"
    if f["cls"] == "DATETIME" and isinstance(f.get("value"), dict) and f["value"].get("kind") == "time":
        return "time"
    return None


def _span_lang(row, surface, pair):
    """Majority language of the reply tokens that overlap the surface (the tagger's language field, gold here)."""
    langs = []
    core = re.sub(r"\s+", " ", surface.strip())
    for tok, lang in zip(row["tokens"], row["langs"]):
        t = tok.strip(".,!?;:()\"'।")
        if t and t in core:
            langs.append(lang)
    if not langs:
        return pair.split("-")[0]
    c = collections.Counter(langs)
    return c.most_common(1)[0][0]


def load(which: str, families=("time", "amount")):
    """Gold spans of one set: dicts with id, pair, family, surface, text, lang, readings, forbidden, preferred, value."""
    assert which in SETS, which
    path = DEVR if which.startswith("devr") else CLEAN
    want = {"devr_tune": "tune", "devr_hold": "hold", "validation": "validation"}[which]
    out = []
    with open(path, encoding="utf-8") as _fh:
        for line in _fh:
            row = json.loads(line)
            if row.get("split") != want:
                continue
            for k, f in enumerate(row["facts"]):
                fam = family(f)
                if fam not in families:
                    continue
                out.append({"id": f"{row['id']}#{k}", "pair": row["pair"], "family": fam, "surface": f["surface"], "text": row["text"],
                                "lang": _span_lang(row, f["surface"], row["pair"]), "readings": f["readings"],
                                "forbidden": f.get("forbidden", []), "preferred": f.get("preferred"), "value": f.get("value")})
    return out


def same(a: str, b: str) -> bool:
    """Two readings say the same words (mutual containment after the scorer's spelling folds)."""
    return bool(a.strip()) and bool(b.strip()) and appears_in(a, b) and appears_in(b, a)


def correct(reading: str | None, gold: dict) -> bool:
    if not reading:
        return False
    if any(same(reading, f) for f in gold["forbidden"]):
        return False
    return any(same(reading, r) for r in gold["readings"])


def span_labels(gold: dict) -> list[str]:
    """Tagger-style labels for the span alone: B-/I-<TAG>.<lang> on each whitespace word."""
    tag = "DATETIME" if gold["family"] == "time" else "MONEY"
    lang = gold["lang"] if gold["lang"] in ("hi", "ta", "en") else "en"
    words = gold["surface"].split()
    return [f"{'B' if i == 0 else 'I'}-{tag}.{lang}" for i in range(len(words))]


def regex_reading(gold: dict):
    """The hand-written renderer's reading of the gold span: the full render path (pretokenize, suffixes, tidy) on the
    span alone, with gold tag and gold span language."""
    from frontend.common.reading import render as R
    try:
        return R.render(gold["surface"], span_labels(gold), gold["pair"])
    except Exception:  # noqa: BLE001 - broad catch kept as in the run
        return None


def main():
    for which in SETS:
        g = load(which)
        tab = collections.defaultdict(lambda: [0, 0, 0])
        for x in g:
            r = regex_reading(x)
            k = (x["pair"], x["family"])
            tab[k][0] += 1
            tab[k][1] += bool(r) and not re.search(r"[0-9]", r)
            tab[k][2] += correct(r, x)
        for k, (n, parsed, ok) in sorted(tab.items()):
            print(f"{which:11s} {k[0]} {k[1]:6s} n={n:4d} regex no-digit={parsed:4d} correct={ok:4d} ({100*ok/n:.1f}%)")


if __name__ == "__main__":
    main()
