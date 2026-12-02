"""Synthetic probes (written for this audit, not training data): a fact of each shape in a short reply, followed by each mark and a
new sentence. Labels are written by hand (gold-style). Measures what the pipeline does with the mark after a fact.

    python -m eval.experiments.punct_audit.probes       -> outputs/punct_audit/probes.jsonl + probes.md
"""
from __future__ import annotations

import json
import sys

from shared.paths import ROOT

# (name, leaf, fact words) ; every word of the fact is in one span of ``leaf``
FACTS = [
    ("money_sym", "MONEY", ["₹500"]), ("money_rs_dot", "MONEY", ["Rs.", "500"]), ("money_after_rs", "MONEY", ["500", "Rs."]),
    ("money_lakh", "MONEY", ["₹2.5", "lakh"]), ("money_L", "MONEY", ["Rs", "25", "L"]), ("money_dash", "MONEY", ["Rs", "500/-"]),
    ("measure_mins", "MEASURE", ["10", "mins"]), ("measure_mins_dot", "MEASURE", ["10", "mins."]), ("measure_kms_dot", "MEASURE", ["5", "kms."]),
    ("measure_pa", "MEASURE", ["9.1%", "p.a."]), ("measure_sqft", "MEASURE", ["1200", "sq.ft."]), ("measure_kg", "MEASURE", ["10", "kg"]),
    ("measure_pct", "MEASURE", ["8.5%"]),
    ("dt_ordinal_date", "DATETIME", ["15th", "August", "2026"]), ("dt_slash", "DATETIME", ["15/08/2025"]), ("dt_time_pm", "DATETIME", ["4:30", "PM"]),
    ("dt_am_dot", "DATETIME", ["10", "a.m."]), ("dt_time", "DATETIME", ["10:45"]), ("dt_month_year", "DATETIME", ["Jan", "2027"]),
    ("phone", "PHONE", ["9876543210"]), ("phone_split", "PHONE", ["98765", "43210"]), ("phone_toll", "PHONE", ["1800-123-4567"]),
    ("id_order", "ID", ["ORD-12345678"]), ("email", "EMAIL", ["care@bank.co.in"]), ("letters", "LETTERS", ["KYC"]),
    ("short_govt", "SHORT", ["Govt."]), ("short_ltd", "SHORT", ["Pvt.", "Ltd."]), ("short_etc", "SHORT", ["etc."]),
    ("short_no_num", "ID", ["No.", "12"]), ("title_name", "TITLE", ["Dr."]),
    ("range", "RANGE", ["10-12"]), ("cardinal", "CARDINAL", ["42"]), ("ordinal", "ORDINAL", ["3rd"]), ("fraction", "FRACTION", ["1/4"]),
    ("score", "SCORE", ["3-2"]), ("decimal", "CARDINAL", ["3.5"]), ("name", "NAME", ["Ramesh"]), ("plain_en", "PLAIN", ["bhai"]),
    ("plain_native", "PLAIN", ["சார்"]),
]
PAIRS = {")": "(", "]": "[", "”": "“", '"': '"', "’": "‘", "'": "'"}
MARKS = [".", "!", "?", ",", ";", ":", "।", "—", ")", "]", "”", '"', "’", "...", "…", " -", " —"]
NEXT = {"hi-en": "Next ek aur baat", "ta-en": "Next இன்னொரு விஷயம்"}
FRAME = {"hi-en": ("Aapka", "hai"), "ta-en": ("உங்க", "இருக்கு")}
LANG = {"hi-en": "hi", "ta-en": "ta"}


def build():
    rows = []
    for pair in ("hi-en", "ta-en"):
        lang, (pre, _post) = LANG[pair], FRAME[pair]
        for name, leaf, fact in FACTS:
            for mark in MARKS + [""]:
                m = mark.strip()
                tail = mark.startswith(" ")
                fw = list(fact)
                if m in PAIRS:                     # a bracket / quote pair around the fact: the opener on its first word
                    fw[0] = PAIRS[m] + fw[0]
                last = fw[-1] if (tail or (m == "." and fw[-1].endswith("."))) else fw[-1] + m
                words = [pre] + fw[:-1] + [last]
                labels = [lang.upper()] + [(lang.upper() if leaf == "PLAIN" else f"{'B' if k == 0 else 'I'}-{leaf}.{lang}") for k in range(len(fact))]
                if tail:
                    words.append(mark.strip())
                    labels.append(lang.upper())
                words += NEXT[pair].split()
                labels += [lang.upper()] * len(NEXT[pair].split())
                rows.append({"name": name, "leaf": leaf, "mark": mark.strip() or "none", "pair": pair, "text": " ".join(words), "labels": labels})
    return rows


def main():
    from eval.experiments.punct_audit.audit import events_for
    from frontend.planner import render as plan_render
    rows = build()
    out = ROOT / "outputs" / "punct_audit"
    out.mkdir(parents=True, exist_ok=True)
    res = []
    for r in rows:
        try:
            o = plan_render(r["text"], r["labels"], r["pair"], None, None)
        except Exception as e:  # noqa: BLE001 - broad catch kept as in the run
            o = f"ERROR {e!r}"
        ev = [e for e in events_for(r["text"], r["labels"], o) if e["kind"] != "kept"]
        [e for e in ev if e["kind"] in ("lost", "changed") and e["cat"] != "bracket" or (e["kind"] == "lost")]
        res.append(dict(r, output=o, events=[{"kind": e["kind"], "mark": e["mark"], "to": e.get("to"), "cat": e["cat"], "fact": e.get("fact")} for e in ev]))
    with open(out / "probes.jsonl", "w", encoding="utf-8") as f:
        for r in res:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    # matrix: fact shape x mark -> status (ok / lost / changed)
    import collections
    mat = collections.defaultdict(dict)
    for r in res:
        if r["mark"] == "none":
            continue
        st = "ok"
        for e in r["events"]:
            if e["kind"] in ("lost", "changed") and e.get("fact") is None:
                st = "LOST" if e["kind"] == "lost" else f"->{e['to']}"
        mat[(r["pair"], r["name"])][r["mark"]] = st
    # line breaks: the pipeline sanitizes first (a break ends a sentence); render() alone folds them into a space
    from frontend.common.sanitize import sanitize
    nl = []
    for t in ("Aapka bill due hai\nPlease pay today", "Aapka bill due hai.\nPlease pay today", "1. Pay bill\n2. Check status", "Hello,\nAapka order ready hai\n\nThank you"):
        labs = ["HI"] * len(t.split())
        nl.append({"text": t, "sanitized": sanitize(t), "render_only": plan_render(t, labs, "hi-en", None, None),
                       "render_of_sanitized": plan_render(sanitize(t), ["HI"] * len(sanitize(t).split()), "hi-en", None, None)})
    (out / "linebreaks.json").write_text(json.dumps(nl, ensure_ascii=False, indent=1), encoding="utf-8")
    marks = [m.strip() for m in MARKS]
    lines = ["| pair | fact | " + " | ".join(marks) + " |", "|---|---|" + "---|" * len(marks)]
    for (pair, name), d in mat.items():
        lines.append(f"| {pair} | {name} | " + " | ".join(d.get(m, "") for m in marks) + " |")
    (out / "probes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    n_bad = sum(1 for d in mat.values() for v in d.values() if v != "ok")
    print(f"{len(res)} probes, {n_bad} (fact, mark) cells not ok -> {out / 'probes.md'}", file=sys.stderr)


if __name__ == "__main__":
    main()
