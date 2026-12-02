"""Strict facts of a gold file read in another pair: the rows' gold tags relabelled to that pair (pipeline.relabel) and
read by the planner and the span renderer, scored as hi_ta_decode does (an accepted reading said, no forbidden one).
For a language whose gold rows are labelled with a trained pair (the Bhojpuri set is 'hi-en' with Hindi tags).

    python -m eval.experiments.questionnaire.langgen.pair_eval --file /path/to/bhojpuri-part-3/final.jsonl \\
        --pair bho-en --split validation [--others] [--out F]
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--pair", required=True, help="the pair the rows are read in (bho-en, en-en, hi-en ...)")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--others", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from eval.experiments.questionnaire.hi_ta_decode import strict
    from eval.runner.data import gold_labels
    from frontend.planner import render
    from frontend.renderer.pipeline import relabel
    rows = [json.loads(l) for l in Path(a.file).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if a.split == "all" or r.get("split") == a.split]
    c, out = collections.Counter(), []
    for r in rows:
        labels = relabel(gold_labels(r), a.pair)
        said = render(r["text"], labels, a.pair, v14=True)
        spans = [dict(s, cls=s.get("kind", s.get("cls"))) for s in r.get("facts", [])]
        if a.others:
            spans += [dict(s, cls="other:" + s.get("kind", "")) for s in r.get("others", [])]
        for s in spans:
            ok, bad = strict(s, said)
            good = ok and not bad
            k = "facts" if not s["cls"].startswith("other:") else "others"
            c[k, "n"] += 1
            c[k, "ok"] += good
            c[s["cls"], "n"] += 1
            c[s["cls"], "ok"] += good
            out.append({"id": r["id"], "cls": s["cls"], "surface": s.get("surface"), "ok": good, "output": said,
                            "readings": s.get("readings", [])[:3]})
    for k in ("facts", "others"):
        if c[k, "n"]:
            print(f"{a.pair} {a.split} {k}: {100 * c[k, 'ok'] / c[k, 'n']:.1f} (n={c[k, 'n']})")
    print("  " + "  ".join(f"{k[0]} {100 * c[k[0], 'ok'] / c[k]:.1f}/{c[k]}" for k in sorted(c, key=str)
                           if k[1] == "n" and k[0] not in ("facts", "others")))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in out)


if __name__ == "__main__":
    main()
