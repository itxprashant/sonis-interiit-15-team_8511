"""Local spans@decode / spans@e2e for Hindi-English and Tamil-English: the P1 planner and the span renderer (the final system;
``--noplan`` the renderer alone) with
the ground-truth tags, every fact scored with the bench's strict text verdict (``eval/runner/score.py`` Judge.strict: an
accepted reading said, no forbidden one). Until 29 Nov this ran the regex renderer (regex@decode), now removed.

    python -m eval.experiments.questionnaire.hi_ta_decode --split validation [--out failures.jsonl]
    python -m eval.experiments.questionnaire.hi_ta_decode --split validation --labels labels_tagger.json   # end to end
    python -m eval.experiments.questionnaire.hi_ta_decode --set devr --split all [--labels ...]           # dev-R
    python -m eval.experiments.questionnaire.hi_ta_decode --file eval/data/hard/final.jsonl --others        # any set

Differences from the bench: no IndicXlit (plain words and names stay as written; facts do not depend on them) and no
audio. Never tune on ``test``.
"""
from __future__ import annotations

import argparse
import collections
import json

from shared.paths import EVAL_DATA


def strict(span, text):
    """eval/runner/score.py Judge.strict, without the p3lib-only parts."""
    from eval.scoring.text import appears_in, cardinal_days, contained, currency_moved
    loose = span.get("cls") == "RANGE"
    digits = {"PHONE": "id", "ID": "id", "EMAIL": "email"}.get(span.get("cls"), False)
    date = span.get("cls") == "DATETIME"
    readings = span.get("readings", [])
    if span.get("cls") == "MONEY":
        readings = readings + [m for r in readings if (m := currency_moved(r))]
    said = [r for r in readings if appears_in(r, text, loose, digits)
            or date and appears_in(cardinal_days(r), cardinal_days(text), loose, digits)]
    spoken = text.split("\n\n")[0] if said else text
    bad = [r for r in span.get("forbidden", []) if r and appears_in(r, spoken, loose, digits)
           and not any(contained(r, a, loose, digits) for a in said)]
    return bool(said), bool(bad)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="clean", choices=("clean", "devr"), help="the eval set (devr: dev-R, splits tune / hold)")
    p.add_argument("--split", default="validation", choices=("validation", "test", "tune", "hold", "all"))
    p.add_argument("--out", default=None, help="write every fact (with its output) as JSON lines")
    p.add_argument("--labels", default=None, help="a tagger's labels_tagger.json (labels, attrs, attr_p): score end to end "
                                                  "(spans@e2e, text) instead of on the gold tags")
    p.add_argument("--xlit", default=None, help="the bench's xlit_e2e.json (native spelling per word, names) for --labels")
    p.add_argument("--noplan", action="store_true", help="the span renderer alone (spans_noplan), without the P1 planner")
    p.add_argument("--file", default=None, help="any set's final.jsonl, every row (e.g. the hand-written hard set)")
    p.add_argument("--others", action="store_true", help="also score the rows' other spans (MEASURE, ID ...), as class 'other:<kind>'")
    a = p.parse_args()
    from eval.runner.data import gold_labels
    if a.noplan:
        from frontend.renderer.render import render
    else:
        from frontend.planner import (
            render,  # the bench's spans: the P1 planner, then the span renderer
        )
    with open(a.file or EVAL_DATA / a.set / "final.jsonl", encoding="utf-8") as _fh:
        rows = [json.loads(l) for l in _fh if l.strip()]
    rows = [r for r in rows if a.file or a.split == "all" and a.set == "devr" or r["split"] == a.split]
    T, X = None, {}                                     # gold tags and no xlit unless a tagger's run is given
    if a.labels:
        with open(a.labels, encoding="utf-8") as _fh:
            T = json.load(_fh)
    if a.xlit:
        with open(a.xlit, encoding="utf-8") as _fh:
            X = json.load(_fh)["xlit"]
    st = collections.defaultdict(collections.Counter)
    facts_out = []
    for r in rows:
        try:
            if T is None:
                out = render(r["text"], gold_labels(r), r["pair"], v14=True)      # as the bench's spans@decode
            else:                                                                 # as the bench's spans@e2e (no xlit)
                L, AT = T["labels"][r["id"]], (T.get("attrs") or {}).get(r["id"]) or [None] * len(T["labels"][r["id"]])
                labels = [f"{l}~{x}" if x and "-" in l else l for l, x in zip(L, AT)]
                x = X.get(r["id"]) or {}
                names = x.get("names") or {}
                out = render(r["text"], labels, r["pair"], x.get("words"),
                             (lambda core, lang, nm=names: " ".join(nm.get(w.strip(".,"), w) for w in core.split())) if x else None,
                             attr_p=(T.get("attr_p") or {}).get(r["id"]))
        except Exception:  # noqa: BLE001 - broad catch kept as in the run
            out = r["text"]
            st[(r["pair"], "CRASH")]["n"] += 1
        spans = [(f, f["cls"]) for f in r["facts"]]
        if a.others:
            spans += [(o, f"other:{o['kind']}") for o in r.get("others", []) if o.get("readings")]
        for f, cls in spans:
            said, bad = strict(dict(f, cls=f.get("cls") or f.get("kind")), out)
            ok = said and not bad
            c = st[(r["pair"], cls)]
            c["n"] += 1
            c["ok"] += ok
            c["forbidden"] += bad
            facts_out.append({"id": r["id"], "pair": r["pair"], "cls": cls, "surface": f["surface"], "ok": ok, "forbidden": bad,
                                  "preferred": f.get("preferred"), "readings": f.get("readings", [])[:6], "output": out})
    tot = collections.Counter()
    for (pair, cls), c in sorted(st.items()):
        if cls == "CRASH":
            print(f"{pair} crashes {c['n']}")
            continue
        if not cls.startswith("other:"):
            tot[pair, "n"] += c["n"]
            tot[pair, "ok"] += c["ok"]
        print(f"{pair} {cls:9s} n={c['n']:4d}  ok {100 * c['ok'] / c['n']:5.1f}%  forbidden {c['forbidden']}")
    for pair in ("hi-en", "ta-en"):
        if tot[pair, "n"]:
            print(f"{pair} ALL       n={tot[pair, 'n']:4d}  ok {100 * tot[pair, 'ok'] / tot[pair, 'n']:5.1f}%")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            for x in facts_out:
                fh.write(json.dumps(x, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
