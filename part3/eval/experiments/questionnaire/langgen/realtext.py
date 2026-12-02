"""Reference-free audit of a generated language on real text: spans of the language's own replies (gemma_v1 train,
corpus.py) that look like dates, times, money, ranges or codes, rendered as one tagged span each by the generated
language (run with RIME_RENDERER_RULES=<its rules root>). No gold and no hand rules are read; a span is flagged for:
  digit     a digit left in the reading
  english   Latin letters in the reading where the span has none (a fallback to English)
  repeat    the same word twice in a row (வரை வரை), digit words aside (a code repeats its digits)
  empty     nothing said
Prints the rate per class and flagged examples, most frequent shapes first.

    RIME_RENDERER_RULES=outputs/questionnaire/langgen/rules_ta python -m eval.experiments.questionnaire.langgen.realtext --lang ta
"""
from __future__ import annotations

import argparse
import collections
import itertools
import re

from eval.experiments.questionnaire.langgen import corpus
from eval.experiments.questionnaire.langgen.spec import LANGS

NUM = r"\d[\d,]*(?:\.\d+)?"
SHAPES = {
    "RANGE": re.compile(rf"(?:₹\s?)?{NUM}\s?(?:-|–|to)\s?(?:₹\s?)?{NUM}(?:\s?(?:lakh|crore|L|cr|%|am|pm|AM|PM))?"),
    "DATETIME": re.compile(r"\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{1,2}:\d{2}(?:\s?(?:am|pm|AM|PM|hrs))?"
                           r"|\d{1,2}(?:st|nd|rd|th)?\s(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*(?:\s\d{4})?"),
    "MONEY": re.compile(rf"(?:₹|Rs\.?\s?){NUM}(?:\s?(?:lakh|crore|L|cr|k))?|{NUM}\s?(?:lakh|crore)"),
    "ID": re.compile(r"\b[A-Z]{2,5}[-/]?\d{5,12}\b"),
}


def spans(code, per_shape=3, limit=None):
    """(class, surface) from the real text: up to per_shape surfaces per digit shape, most frequent shapes first"""
    seen = collections.defaultdict(list)
    count = collections.Counter()
    for i, text in enumerate(corpus._texts(code)):
        if limit and i >= limit:
            break
        for cls, pat in SHAPES.items():
            for m in pat.finditer(text):
                s = m.group(0).strip()
                shape = (cls, re.sub(r"\d+", "9", s))
                count[shape] += 1
                if len(seen[shape]) < per_shape and s not in seen[shape]:
                    seen[shape].append(s)
    return [(cls, s, count[(cls, shp)]) for (cls, shp), _ in count.most_common() for s in seen[(cls, shp)]]


def faults(surface, said, digit_words=()):
    out = []
    if re.search(r"\d", said):
        out.append("digit")
    if re.search(r"[A-Za-z]{2,}", said) and not re.search(r"[A-Za-z]{2,}", re.sub(r"\b(?:am|pm|AM|PM|hrs|Rs|lakh|crore|L|cr|k)\b", "", surface)):
        out.append("english")
    ws = said.split()
    if any(a == b and a not in digit_words for a, b in itertools.pairwise(ws)):     # a code repeats its digits
        out.append("repeat")
    if not said.strip():
        out.append("empty")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--shapes", type=int, default=120, help="how many surfaces (most frequent shapes first)")
    ap.add_argument("--limit", type=int, default=None, help="read only this many replies")
    a = ap.parse_args()
    from frontend.planner import render
    from frontend.renderer.render import detag
    lg = LANGS[a.lang]
    import importlib
    core = importlib.import_module(f"frontend.questionnaire.generated.{a.lang}_core")
    digit_words = {core.NUM[d] for d in range(10)}
    st, flagged = collections.defaultdict(collections.Counter), []
    for cls, s, n in spans(a.lang, limit=a.limit)[:a.shapes]:
        labels = [f"{'B' if i == 0 else 'I'}-{cls}.{a.lang}" for i in range(len(s.split()))]
        said = detag(render(s, labels, f"{lg.code}-en", v14=True))
        f = faults(s, said, digit_words)
        st[cls]["n"] += 1
        st[cls]["flagged"] += bool(f)
        if f:
            flagged.append((cls, s, n, said, f))
    for cls, c in st.items():
        print(f"{a.lang} {cls:9} n={c['n']:3d} flagged {c['flagged']}")
    for cls, s, n, said, f in flagged:
        print(f"  {cls:9} {s!r:28} (x{n}) -> {said!r}  {','.join(f)}")


if __name__ == "__main__":
    main()
