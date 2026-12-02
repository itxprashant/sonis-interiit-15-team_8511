"""Prompt acceptance: how often do Gemma's v5a labels give an eval gold span a run of its class (the runner's tag_ok), against
the v3e labels stored in the eval rows (what gemma_v1 was labelled with)? Validation only.

  python -m tagger.experiments.two_level.accept --labels labels_val.jsonl [--out accept.md]

Rows: tag.py output with prompt v5a (16 tags). v5a tags are projected to the 14 classes (TITLE/SHORT -> ABBREVIATION,
SCORE -> CARDINAL) and to B-/I- runs like the tagger's labels. Score = share of gold spans with tag_ok, per group and class.
"""
from __future__ import annotations

import argparse
import collections
import json

from eval.runner.data import tag_ok, tag_types
from shared.paths import EVAL_DATA
from tagger.experiments.two_level.schemes import TO14, fine_of, renderer_labels


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--labels", required=True); ap.add_argument("--out", default="")
    a = ap.parse_args()
    with open(EVAL_DATA / "clean" / "splits.json") as _fh2:
        split = json.load(_fh2)
    with open(EVAL_DATA / "clean" / "final.jsonl", encoding="utf-8") as _fh1:
        rows = [json.loads(l) for l in _fh1]
    rows = {r["id"]: r for r in rows if split.get(r["id"]) == "validation"}
    got = {}
    with open(a.labels, encoding="utf-8") as _fh:
        for l in _fh:
            r = json.loads(l)
            if r.get("status") == "ok": got[r["id"]] = r
    res = collections.defaultdict(lambda: collections.Counter())
    for rid, row in rows.items():
        it = {"text": row["text"], "words": row["text"].split()}
        v3 = renderer_labels([fine_of(t) if t != "ABBREVIATION" else "ABBREVIATION" for t in row["tags"]], row["langs"], "v16")
        g = got.get(rid)
        v5 = renderer_labels([TO14.get(t, t) for t in g["tags"]], g["langs"], "v16") if g else None
        spans = [("fact", f["cls"], f["surface"]) for f in row["facts"]] + [("name", "NAME", n["surface"]) for n in row["names"]] + \
                [("other", o["kind"], o["surface"]) for o in row["others"]]
        for grp, cls, surf in spans:
            ok3 = tag_ok(cls, tag_types(it, v3, surf))
            if ok3 is None: continue
            key = (grp, cls); res[key]["n"] += 1; res[key]["v3e"] += bool(ok3)
            if v5 is not None:
                res[key]["n5"] += 1; res[key]["v5a"] += bool(tag_ok(cls, tag_types(it, v5, surf)))
    lines = [f"# prompt v5a acceptance on validation ({len(got)} of {len(rows)} rows labelled ok)", "",
             "| group | class | n | v3e tag_ok % | v5a tag_ok % (rows labelled) |", "|---|---|---|---|---|"]
    tot = collections.defaultdict(collections.Counter)
    for (grp, cls), c in sorted(res.items()):
        lines.append(f"| {grp} | {cls} | {c['n']} | {100 * c['v3e'] / c['n']:.1f} | {100 * c['v5a'] / max(c['n5'], 1):.1f} ({c['n5']}) |")
        for k in ("n", "v3e", "n5", "v5a"): tot[grp][k] += c[k]
    for grp, c in sorted(tot.items()):
        lines.append(f"| **{grp}** | all | {c['n']} | {100 * c['v3e'] / c['n']:.1f} | {100 * c['v5a'] / max(c['n5'], 1):.1f} ({c['n5']}) |")
    txt = "\n".join(lines); print(txt)
    if a.out: open(a.out, "w", encoding="utf-8").write(txt + "\n")  # noqa: SIM115 - the handle is kept open or the call shares its statement


if __name__ == "__main__":
    main()
