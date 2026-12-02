"""Run outputs/bhojpuri/synth.jsonl through the local pipeline and count.

    python -m eval.experiments.bhojpuri.run_synth

Stages: (1) tag: the rule chunker (stand-in for m_ind) vs the generator's exact labels, per class, span-level exact match;
(2) render: the span renderer (Hindi proxy, hi-en) on the GOLD labels, so the renderer is measured apart from the tagger; also on the
chunker's labels. No gold spoken form exists: the render stage reports errors, rows changed, and leftover ASCII digits in the output
(a digit left in the spoken text is a miss). Output: outputs/bhojpuri/synth_run.jsonl + a per-class table.
"""
from __future__ import annotations

import collections
import json
import re
import sys

from eval.experiments.bhojpuri.local_run import labels_for
from frontend.renderer.render import render
from shared.paths import outputs_for


def spans(labels):
    out, cur = [], None
    for i, l in enumerate(labels):
        if l.startswith("B-"):
            cur = [i, i + 1, l[2:]]
            out.append(cur)
        elif l.startswith("I-") and cur:
            cur[1] = i + 1
        else:
            cur = None
    return {tuple(s) for s in out}


def safe_render(text, labels):
    try:
        return render(text, labels, "hi-en"), None
    except Exception as e:  # noqa: BLE001 - broad catch kept as in the run
        return text, repr(e)


def main() -> None:
    d = outputs_for("bhojpuri")
    with open(d / "synth.jsonl", encoding="utf-8") as _fh:
        rows = [json.loads(l) for l in _fh]
    tag_hit, tag_n = collections.Counter(), collections.Counter()
    ren = collections.defaultdict(lambda: collections.Counter())
    with open(d / "synth_run.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            _toks, chunk = labels_for(r["text"])
            gold = r["labels"]
            span_gold, span_chunk = spans(gold), spans(chunk)
            ok = span_gold == span_chunk
            c = r["cls"]
            tag_n[c] += 1
            tag_hit[c] += ok
            g_spoken, g_err = safe_render(r["text"], gold)
            c_spoken, c_err = safe_render(r["text"], chunk)
            for name, sp, er in (("gold", g_spoken, g_err), ("chunk", c_spoken, c_err)):
                k = ren[(c, name)]
                k["n"] += 1
                k["err"] += er is not None
                k["changed"] += sp != r["text"]
                k["digit_left"] += bool(re.search(r"[0-9]", sp))
            f.write(json.dumps(dict(r, chunker_labels=chunk, tag_ok=ok, spoken_gold=g_spoken, spoken_chunker=c_spoken, error=g_err or c_err),
                               ensure_ascii=False, sort_keys=True) + "\n")
    print(f"{'class':9} {'n':>4} {'tag_exact':>9} | gold-labels render: {'changed':>7} {'err':>4} {'digit_left':>10} | chunker-labels: {'changed':>7} {'digit_left':>10}")
    tot = collections.Counter()
    for c in tag_n:
        g, k = ren[(c, "gold")], ren[(c, "chunk")]
        print(f"{c:9} {tag_n[c]:4d} {tag_hit[c] / tag_n[c]:9.0%} | {g['changed']:27d} {g['err']:4d} {g['digit_left']:10d} | {k['changed']:22d} {k['digit_left']:10d}")
        tot["n"] += tag_n[c]; tot["hit"] += tag_hit[c]
    print(f"TOTAL {tot['n']} rows, tag exact {tot['hit'] / tot['n']:.1%} -> {d / 'synth_run.jsonl'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
