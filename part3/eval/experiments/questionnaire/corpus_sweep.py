"""Real-text sweep of the final system's reading: every written amount and time form harvested from the real tagging pool
(``outputs/questionnaire/corpus_surfaces.jsonl``: 32,936 distinct Hindi-English and Tamil-English forms with their
frequency, shape and a sentence) is read by the P1 planner + span renderer as one tagged span, and checked without any
eval gold: the value is said (the p3 value checker ``fact_said`` on the reading, for forms its parser reads), no digit
is left, and which chain link read it. Failures are grouped by written shape and weighted by frequency.

    python -m eval.experiments.questionnaire.corpus_sweep [--min-count 2] [--out rows.jsonl]

The forms are real chat text (not the eval sets), so a fix found here does not tune on validation or test.
"""
from __future__ import annotations

import argparse
import collections
import json
import re

from shared.paths import OUTPUTS

FORMS = OUTPUTS / "questionnaire" / "corpus_surfaces.jsonl"
CLASS = {"amount": "MONEY", "time": "DATETIME"}
KIND = {"amount": ("AMT",), "time": ("TIME", "DATE")}
DIGIT = re.compile(r"[0-9०-९௦-௯]")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--min-count", type=int, default=1)
    p.add_argument("--out", default=None)
    p.add_argument("--top", type=int, default=25)
    p.add_argument("--pool", action="store_true", help="every class: the tagging pool's held-out splits (gemma_v1)")
    a = p.parse_args()
    if a.pool:
        return pool_sweep(a)
    from eval.scoring.p3 import namespace
    from frontend.planner import render
    from frontend.renderer.render import detag
    lib = namespace()
    with open(FORMS, encoding="utf-8") as _fh:
        rows = [json.loads(l) for l in _fh if l.strip()]
    rows = [r for r in rows if r["count"] >= a.min_count]
    st = collections.defaultdict(collections.Counter)
    shapes = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    examples = collections.defaultdict(list)
    out_rows = []
    for r in rows:
        s, fam, lang, pair = r["surface"], r["family"], r["lang"], r["pair"]
        ws = s.split()
        labels = [f"{'B' if i == 0 else 'I'}-{CLASS[fam]}.{lang}" for i in range(len(ws))]
        t = {}
        try:
            said = detag(render(s, labels, pair, trace=t, v14=True))
            err = None
        except Exception as e:  # noqa: BLE001 - broad catch kept as in the run
            said, err = s, f"{type(e).__name__}"
        spec = next((x for k in KIND[fam] if (x := _parse(lib, k, s))), None)
        value = None if spec is None else bool(lib["fact_said"](spec, said))
        link = (t.get("rendered") or [{}])[0].get("link")
        bad = err is not None or bool(DIGIT.search(said)) or value is False
        c = st[(pair, fam)]
        c["forms"] += 1
        c["weight"] += r["count"]
        c["bad"] += r["count"] * bad
        c["checked"] += r["count"] * (value is not None)
        c["value_lost"] += r["count"] * (value is False)
        c["digit_left"] += r["count"] * bool(DIGIT.search(said))
        c["error"] += r["count"] * (err is not None)
        c["grammar"] += r["count"] * (link == "grammar")
        if bad:
            key = (pair, fam, r["shape"])
            shapes[(pair, fam)][r["shape"]]["bad"] += r["count"]
            if len(examples[key]) < 3:
                examples[key].append((s, said, link, value))
        shapes[(pair, fam)][r["shape"]]["all"] += r["count"]
        out_rows.append({"pair": pair, "family": fam, "shape": r["shape"], "surface": s, "count": r["count"], "said": said, "link": link,
                             "value": value, "error": err})
    for (pair, fam), c in sorted(st.items()):
        w = c["weight"]
        print(f"{pair} {fam:6s} forms {c['forms']:5d}  weight {w:6d}  read by grammar {100 * c['grammar'] / w:5.1f}%  "
              f"value lost {100 * c['value_lost'] / max(1, c['checked']):4.1f}% (of checkable)  digit left "
              f"{100 * c['digit_left'] / w:4.1f}%  errors {c['error']}  any problem {100 * c['bad'] / w:4.1f}%")
        top = sorted(shapes[(pair, fam)].items(), key=lambda kv: -kv[1]["bad"])[:a.top]
        for shape, v in top:
            if not v["bad"]:
                continue
            ex = "; ".join(f"{s!r} -> {said[:60]!r} [{link}, value {val}]" for s, said, link, val in examples[(pair, fam, shape)][:2])
            print(f"     {v['bad']:5d} / {v['all']:5d}  {shape:24s} {ex}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            for x in out_rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")


POOL_CLASSES = ("MONEY", "MEASURE", "DATETIME", "RANGE", "CARDINAL", "ORDINAL", "FRACTION", "PHONE", "EMAIL", "ID", "LETTERS")
P3_KIND = {"MONEY": ("AMT",), "DATETIME": ("TIME", "DATE"), "CARDINAL": ("NUM",)}


def pool_sweep(a):
    """--pool: every fact span of the Gemma-labelled tagging pool's held-out splits (dev, test_in, test_b, test_c; real text,
    no training rows): a run of tokens with one class and language, read alone; problems: an error, a digit left, a span
    with digits that no grammar parses (the baseline read it), a value the p3 checker does not find."""
    import gzip

    from eval.scoring.p3 import namespace
    from frontend.planner import render
    from frontend.renderer.render import detag
    from shared.paths import GEMMA_V1
    lib = namespace()
    spans = collections.Counter()
    with gzip.open(GEMMA_V1, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("split") not in ("dev", "test_in", "test_b", "test_c") or str(r.get("source", "")).startswith("claude"):
                continue
            toks, tags, langs = r["tokens"], r["tags"], r["langs"]
            i = 0
            while i < len(toks):
                j = i + 1
                while j < len(toks) and tags[j] == tags[i] and langs[j] == langs[i]:
                    j += 1
                if tags[i] in POOL_CLASSES and langs[i] in ("hi", "ta", "en"):
                    spans[(r["pair"], tags[i], langs[i], " ".join(toks[i:j]))] += 1
                i = j
    shapes = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    examples = collections.defaultdict(list)
    st = collections.defaultdict(collections.Counter)
    out_rows = []
    for (pair, cls, lang, s), cnt in spans.items():
        labels = [f"{'B' if k == 0 else 'I'}-{cls}.{lang}" for k in range(len(s.split()))]
        t = {}
        try:
            said = detag(render(s, labels, pair, trace=t, v14=True))
            err = None
        except Exception as e:  # noqa: BLE001 - broad catch kept as in the run
            said, err = s, type(e).__name__
        link = (t.get("rendered") or [{}])[0].get("link")
        spec = next((x for k in P3_KIND.get(cls, ()) if (x := _parse(lib, k, s))), None)
        value = None if spec is None else bool(lib["fact_said"](spec, said))
        problem = ("error" if err else "digit left" if DIGIT.search(said) else
                   "no parse" if link == "baseline" and DIGIT.search(s) else "value" if value is False else None)
        c = st[(pair, cls)]
        c["spans"] += cnt
        if problem:
            c[problem] += cnt
            shape = re.sub(r"\d+", "D", s)[:28]
            shapes[(pair, cls)][shape][problem] += cnt
            if len(examples[(pair, cls, shape)]) < 2:
                examples[(pair, cls, shape)].append((s, said, link))
        out_rows.append({"pair": pair, "cls": cls, "lang": lang, "surface": s, "count": cnt, "said": said, "link": link, "value": value,
                             "problem": problem})
    for (pair, cls), c in sorted(st.items()):
        n = c["spans"]
        probs = {k: v for k, v in c.items() if k != "spans"}
        print(f"{pair} {cls:9s} spans {n:5d}  problems {100 * sum(probs.values()) / n:5.1f}%  {dict(probs)}")
        top = sorted(shapes[(pair, cls)].items(), key=lambda kv: -sum(kv[1].values()))[:a.top]
        for shape, v in top:
            ex = "; ".join(f"{s_!r} -> {said[:50]!r} [{link}]" for s_, said, link in examples[(pair, cls, shape)])
            print(f"     {sum(v.values()):4d} {shape:28s} {dict(v)}  {ex}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            for x in out_rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")


def _parse(lib, kind, s):
    try:
        return lib["parse_fact"](kind, s)
    except Exception:  # noqa: BLE001 - broad catch kept as in the run
        return None


if __name__ == "__main__":
    main()
