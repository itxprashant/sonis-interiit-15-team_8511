"""Round trip: can a reader recover the written value from what a generated language says? A gold-free check for a
language nobody on the team reads (Bengali, Gujarati, Malayalam ...), calibrated on Hindi and Tamil, which have gold.

  build   render heldout.forms() (78 seeded designed forms, never asked) with one language's rules (run with that
          language's RIME_RENDERER_RULES, or none for the hand-written Hindi / Tamil) and write one question per reading:
          "a voice agent said this aloud ... what was written?" (inputs/lg_rt_<tag>.jsonl, set lgrt.<tag>)
  score   parse each model's written answer back to a value (the hour and minutes, the day, the amount, the two ends,
          the percent, the digits) and count the readings whose value comes back, per model and with a majority

    RIME_RENDERER_RULES=$PWD/outputs/questionnaire/langgen/rules_bn python -m ...langgen.roundtrip build --lang bn --tag bn
    python -m ...langgen.roundtrip build --lang hi --tag hi_hand          # the hand-written rules
    python -m ...langgen.roundtrip score --tags bn,gu,ml,hi,hi_hand,ta,ta_hand
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

from eval.experiments.questionnaire.langgen.ask import INPUTS
from eval.experiments.questionnaire.langgen.heldout import forms
from eval.experiments.questionnaire.langgen.spec import LANGS

DESC = {"DATETIME": "a clock time or a date", "MONEY": "an amount of money", "RANGE": "a range of days",
        "MEASURE": "a percentage", "PHONE": "a phone number"}
MON = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
MODELS = ["sarvam", "gemma4_e4b", "qwen27b"]


def prompt(lg, cls, said):
    return (f"A voice agent speaking {lg.name} (mixed with English) said this aloud while reading a written reply:\n"
            f"«{said}»\nIt was reading {DESC[cls]}. What exactly was written in the reply? Use digits and the usual "
            f"symbols (₹, %, :, am / pm, a month name). Answer with one JSON object only: {{\"written\": \"...\"}}")


def value(cls, s):
    """the comparable value of a written form (the source or a model's answer); None if it cannot be read"""
    t = (s or "").lower().replace(",", "")
    if cls == "DATETIME":
        m = re.search(r"(\d{1,2})[:.](\d{2})\s*(am|pm|a\.m\.|p\.m\.)?", t)
        if m:
            h, mi, ap = int(m.group(1)), int(m.group(2)), (m.group(3) or "").replace(".", "")
            h = h % 12 + (12 if ap == "pm" else 0) if ap else h
            return ("time", h % 24 if ap else h % 12, mi, bool(ap))
        m = re.search(r"(\d{1,2})\s*(?:st|nd|rd|th)?\s*([a-z]{3})", t) or re.search(r"([a-z]{3})[a-z]*\s*(\d{1,2})", t)
        if m:
            a, b = m.group(1), m.group(2)
            d, mo = (a, b) if a.isdigit() else (b, a)
            return ("date", int(d), MON.index(mo[:3]) + 1) if mo[:3] in MON else None
        m = re.search(r"\b(\d{1,2})\s*(am|pm)", t)
        if m:
            h = int(m.group(1)) % 12 + (12 if m.group(2) == "pm" else 0)
            return ("time", h, 0, True)
        return None
    if cls == "MONEY":
        cur = "$" if "$" in t or "dollar" in t else "€" if "€" in t or "euro" in t else "£" if "£" in t or "pound" in t else "₹"
        m = re.search(r"(\d+(?:\.\d+)?)\s*(lakh|lac|l\b|crore|cr\b|k\b)?", t)
        if not m:
            return None
        v = float(m.group(1)) * {"lakh": 1e5, "lac": 1e5, "l": 1e5, "crore": 1e7, "cr": 1e7, "k": 1e3}.get(m.group(2) or "", 1)
        return (cur, round(v, 2))
    if cls == "RANGE":
        n = re.findall(r"\d+", t)
        return tuple(int(x) for x in n[:2]) if len(n) >= 2 else None
    if cls == "MEASURE":
        m = re.search(r"(\d+(?:\.\d+)?)", t)
        return float(m.group(1)) if m else None
    if cls == "PHONE":
        d = re.sub(r"\D", "", t)
        return d or None
    return None


def same(cls, a, b):
    if a is None or b is None:
        return False
    if cls == "DATETIME" and a[0] == b[0] == "time":
        if a[3] and b[3]:
            return a[1:3] == b[1:3]
        return a[1] % 12 == b[1] % 12 and a[2] == b[2]       # a reading with no am / pm keeps the 12-hour value
    return a == b


def build(code, tag):
    from frontend.planner import render
    from frontend.renderer.render import detag
    lg = LANGS[code]
    out = []
    for i, (cls, s, _) in enumerate(forms()):
        labels = [f"{'B' if j == 0 else 'I'}-{cls}.{code}" for j in range(len(s.split()))]
        said = detag(render(s, labels, f"{code}-en", v14=True))
        q = {"fmt": "RT", "family": cls, "item": f"RT{i:03d}", "surface": s, "said": said, "prompt": prompt(lg, cls, said),
                 "set": f"lgrt.{tag}", "pair": lg.pair, "lang": code, "max_tokens": 128}
        out.append(dict(q, key=f"lgrt.{tag}|RT|{q['item']}", n=1, temperature=0.0))
    p = INPUTS / f"lg_rt_{tag}.jsonl"
    p.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in out), encoding="utf-8")
    print(f"{tag}: {len(out)} readings -> {p}")


def written(text):
    m = re.search(r'"written"\s*:\s*"([^"]*)"', text or "")
    return m.group(1) if m else None


def score(tags, run=None):
    from shared.paths import OUTPUTS
    run = Path(run) if run else OUTPUTS / "questionnaire" / "answers"
    ans = collections.defaultdict(dict)                       # key -> model -> text
    for m in MODELS:
        f = run / m / "answers.jsonl"
        if f.exists():
            with open(f, encoding="utf-8") as _fh:
                for l in _fh:
                    x = json.loads(l)
                    if x["key"].startswith("lgrt."):
                        ans[x["key"]][m] = (x["texts"] or [""])[0]
    rows = []
    for tag in tags:
        p = INPUTS / f"lg_rt_{tag}.jsonl"
        if not p.exists():
            continue
        c = collections.Counter()
        with open(p, encoding="utf-8") as _fh:
            for q in map(json.loads, _fh):
                want = value(q["family"], q["surface"])
                got = {m: same(q["family"], value(q["family"], written(t)), want) for m, t in ans.get(q["key"], {}).items()}
                c["n"] += 1
                c["answered"] += bool(got)
                for m, ok in got.items():
                    c[m] += ok
                c["majority"] += sum(got.values()) * 2 > len(got) if got else 0
                c[("cls", q["family"], "n")] += 1
                c[("cls", q["family"], "ok")] += sum(got.values()) * 2 > len(got) if got else 0
        rows.append((tag, c))
        per_model = "  ".join(f"{m} {100 * c[m] / max(1, c['answered']):.0f}" for m in MODELS)
        per_cls = "  ".join(f"{k[1]} {100 * c[('cls', k[1], 'ok')] / c[k]:.0f}"
                            for k in sorted(k for k in c if isinstance(k, tuple) and k[2] == "n"))
        print(f"{tag:8} n={c['n']:3d} answered {c['answered']:3d}  majority recovers {100 * c['majority'] / max(1, c['answered']):5.1f}%"
              f"  | {per_model} | {per_cls}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--lang", required=True)
    b.add_argument("--tag", required=True)
    s = sub.add_parser("score")
    s.add_argument("--tags", required=True)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.lang, a.tag)
    else:
        score(a.tags.split(","))


if __name__ == "__main__":
    main()
