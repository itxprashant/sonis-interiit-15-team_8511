"""Renderer gate for generated rows (docs/plans/final_tagger_run.md §5.4: "the renderer parses every fact under its gold tag").

  python -m dataset_generation.data.final_v7.gates --data outputs/final_v7/data      # filters v7gen rows of train_v7.jsonl in place

A reconciled row is rendered with its own labels (leaf, lang, value per span) by frontend/renderer with no LLM link; a span no rule
reads (the renderer's `failed` list) drops the row. Only generated rows (source v7gen) are gated: mined and stored rows are real or
already trained text. On 2,000 stored training rows 13% fail, mostly renderer gaps (`3/4th`, number words, `First`), so the
failing forms are listed in gates.md for the renderer, not only counted. Dropped ids are appended to dropped.jsonl (why render_fail:<LEAF>); counts go to gates.md.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from shared import tags_v7 as T


def word_labels(row):
    """row (tags / langs / spans) -> the renderer's per-word labels: B-LEAF.lang~value, I-LEAF.lang, plain words HI / EN / TA"""
    out = [l.upper() for l in row["langs"]]
    for i, j, leaf, lang, s in T.row_spans(row):
        v = T.value_of(s)
        att = f"~{v}" if leaf in T.SUBHEADS and v not in ("default", "*") and "|" not in v else ""
        for k in range(i, j): out[k] = f"{'B' if k == i else 'I'}-{leaf}.{lang}{att if k == i else ''}"
    return out


def render_fails(row):
    """-> [(i, j, leaf)] spans of the row that no renderer rule reads"""
    from frontend.renderer.render import Renderer
    from frontend.renderer.spans import from_labels
    r = Renderer(from_labels(row["tokens"], word_labels(row), row["pair"]))
    r.render()
    return [(s.i, s.j, s.leaf) for s in r.failed]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="reconcile --out (train_v7.jsonl, synth_dev.jsonl, dropped.jsonl)")
    a = ap.parse_args(argv)
    cnt, drop, forms = collections.Counter(), [], collections.defaultdict(collections.Counter)
    for name in ("train_v7.jsonl", "synth_dev.jsonl"):
        p = a.data / name
        with open(p, encoding="utf-8") as _fh:
            rows = [json.loads(line) for line in _fh if line.strip()]
        keep = []
        for r in rows:
            if r.get("source") != "v7gen": keep.append(r); continue
            cnt["gen_checked"] += 1
            bad = render_fails(r)
            if bad:
                cnt[f"render_fail:{bad[0][2]}"] += 1
                for i, j, leaf in bad: forms[leaf][" ".join(r["tokens"][i:j])] += 1
                drop.append({"id": r["id"], "why": f"render_fail:{bad[0][2]}", "source": r["source"]}); continue
            keep.append(r)
        with open(p, "w", encoding="utf-8") as f:
            for r in keep: f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    with open(a.data / "dropped.jsonl", "a", encoding="utf-8") as f:
        f.writelines(json.dumps(d, ensure_ascii=False, sort_keys=True) + "\n" for d in drop)
    L = ["# final_v7 renderer gate (generated rows)", ""] + [f"- {k}: {v}" for k, v in sorted(cnt.items())]
    L += ["", "## forms no rule reads (renderer gaps or wrong labels; top 15 per leaf)", ""]
    L += [f"- {leaf}: " + ", ".join(f"`{f}` {n}" for f, n in c.most_common(15)) for leaf, c in sorted(forms.items())]
    (a.data / "gates.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
