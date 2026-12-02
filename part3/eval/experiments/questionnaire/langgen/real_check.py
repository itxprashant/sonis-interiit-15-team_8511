"""A generated language against real speech: written forms from real sentences (a numeral phrase the transcriber spoke,
written back as digits by code) read by the language's rules and compared with the transcriber's own words. For
Bhojpuri the pool is the Vaani transcripts' (``eval/experiments/bhojpuri/real_text.py``, ``real_questions.py``: 239
forms, an asked half and a held-out half; ``round3/real_years.jsonl``: 24 years, the same halves). Tune only on the
asked half; the held-out half is read once, for the record.

    python -m eval.experiments.questionnaire.langgen.real_check --pool <real_pool.jsonl> [--years <real_years.jsonl>] \\
        --pair bho-en --half asked [--out F]

Scores per family: ``top`` (the number words agree with the transcribers' most frequent reading of the form), ``number``
(with any transcriber's reading; both leave out the words of the written unit, रुपया / गो / घंटा / बजे, which the reply
already writes) and ``exact`` (the whole reading, folded, is one of the variants). The span is read alone, tagged as the class a tagger gives it.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import unicodedata
from pathlib import Path

CLASS = {"amount": "MONEY", "time": "DATETIME", "duration": "MEASURE", "count": "CARDINAL", "qty": "CARDINAL",
         "year": "DATETIME"}


def fold(s: str) -> str:
    """spelling folded as the Bhojpuri study folds it: chandrabindu = anusvara, no nukta, no final marks"""
    s = unicodedata.normalize("NFC", s or "").replace("ँ", "ं").replace("़", "")
    return re.sub(r"[।|.,!?]+", "", s).strip()


def labels_for(surface: str, family: str, code: str) -> list[str]:
    """the tags of the written form: a count's digits only (its classifier stays a plain word), else the whole form"""
    words = surface.split()
    if family in ("count", "qty"):
        return [f"B-{CLASS[family]}.{code}" if re.search(r"\d", w) else code.upper() for w in words]
    return [f"{'B' if i == 0 else 'I'}-{CLASS[family]}.{code}" for i in range(len(words))]


def number_words(reading: str, unit: set[str]) -> tuple:
    return tuple(w for w in fold(reading).split() if w not in unit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--years", default=None)
    ap.add_argument("--pair", default="bho-en")
    ap.add_argument("--half", default="asked", choices=("asked", "heldout", "all"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from frontend.planner import render
    from frontend.renderer.render import detag
    code = a.pair.split("-")[0]
    rows = [json.loads(l) for l in Path(a.pool).read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.years:
        rows += [dict(json.loads(l), family="year") for l in Path(a.years).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if a.half == "all" or r["half"] == a.half]
    c, out = collections.Counter(), []
    for r in rows:
        said = detag(render(r["surface"], labels_for(r["surface"], r["family"], code), a.pair, v14=True))
        unit = {fold(w) for w in r["surface"].split() if not re.search(r"\d", w)}
        variants = list(r["spoken_variants"]) or [r["spoken_real"]]
        exact = fold(said) in {fold(v) for v in variants}
        number = number_words(said, unit) in {number_words(v, unit) for v in variants}
        top = number_words(said, unit) == number_words(max(variants, key=lambda v: r["spoken_variants"].get(v, 0)), unit)
        for k in (r["family"], "all"):
            c[k, "n"] += 1
            c[k, "exact"] += exact
            c[k, "number"] += number
            c[k, "top"] += top
        out.append({"family": r["family"], "half": r["half"], "surface": r["surface"], "said": said, "real": r["spoken_real"],
                        "exact": exact, "number": number, "top": top})
    fams = sorted({k for k, _ in c if k != "all"}) + ["all"]
    print(f"{a.pair} {a.half}: " + "  ".join(f"{f} {100 * c[f, 'top'] / c[f, 'n']:.1f}/{100 * c[f, 'number'] / c[f, 'n']:.1f}"
                                            f"/{100 * c[f, 'exact'] / c[f, 'n']:.1f} (n={c[f, 'n']})" for f in fams)
          + "   [top / number / exact]")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in out)


if __name__ == "__main__":
    main()
