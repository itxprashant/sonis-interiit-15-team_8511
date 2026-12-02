"""Merge the NAME pass (name_pass.py, Gemma + Qwen) into stored rows: convention #9, NAME = any proper noun.

    python -m dataset_generation.data.final_v7.name_merge ROWS.jsonl NAMES_DIR SET OUT.jsonl [--disputed drop|keep]

NAMES_DIR holds `<SET>.gemma[.sIofN].jsonl` and `<SET>.qwen[.sIofN].jsonl`. Per row:
- a token joins NAME only where BOTH models put it inside a name span and its stored tag is PLAIN or NAME; a fact token (a number
  in `iPhone 15`, an acronym said as letters, a TITLE) keeps its class and splits the span there;
- stored NAME spans stay (they were agreed by both models in the v7 read); a stored NAME both models now leave out stays too
  (the v7 read was stricter, B6);
- a PLAIN token that exactly one model calls a name is DISPUTED: the row is dropped (default) or kept with its stored label;
- a row with a missing or unreadable answer from either model is kept unchanged and counted.
New NAME tokens keep their stored lang (an English brand stays `en`: the renderer keeps its Latin spelling; an Indian name in a
Hindi reply is `hi`). Writes OUT.jsonl (+ OUT.stats.md).
"""
from __future__ import annotations

import argparse
import collections
import glob
import itertools
import json
import os


def read_answers(names_dir, set_name, model):
    out = {}
    for f in sorted(glob.glob(os.path.join(names_dir, f"{set_name}.{model}.jsonl")) +
                    glob.glob(os.path.join(names_dir, f"{set_name}.{model}.s*of*.jsonl"))):
        with open(f, encoding="utf-8") as _fh2:
            for line in _fh2:
                try: r = json.loads(line)
                except Exception: continue  # noqa: BLE001, S112 - a failing item is skipped, the run goes on
                if r.get("status") == "ok" and r.get("names") is not None: out[r["id"]] = r["names"]
    return out


def token_set(spans):
    return {k for i, j in spans for k in range(i, j)}


def rebuild_spans(row, tags):
    """keep every non-NAME span of the row; NAME spans = maximal runs of NAME tags, split where a stored NAME span ended"""
    old_name_ends = {sp["j"] for sp in row["spans"] if sp["leaf"] == "NAME"}
    old_name_starts = {sp["i"] for sp in row["spans"] if sp["leaf"] == "NAME"}
    spans = [sp for sp in row["spans"] if sp["leaf"] != "NAME"]
    k, n = 0, len(tags)
    while k < n:
        if tags[k] != "NAME": k += 1; continue
        j = k + 1
        while j < n and tags[j] == "NAME" and j not in old_name_ends and j not in old_name_starts: j += 1
        spans.append({"i": k, "j": j, "leaf": "NAME", "s": "NAME.default"})
        k = j
    return sorted(spans, key=lambda s: (s["i"], s["j"]))


def merge_row(row, g, q, split_points=None):
    """-> (new row | None when dropped, outcome)"""
    if g is None or q is None: return row, "no_answer"
    tags = list(row["tags"])
    both, one = token_set(g) & token_set(q), token_set(g) ^ token_set(q)
    disputed = [k for k in one if tags[k] == "PLAIN"]
    added = [k for k in sorted(both) if tags[k] == "PLAIN"]
    if not added and not disputed: return row, "unchanged"
    for k in added: tags[k] = "NAME"
    # a new name next to an agreed boundary: keep the models' span edges (two names side by side stay two)
    edges = {i for i, _j in g if any(i == a for a, _b in q)} | {j for _i, j in g if any(j == b for _a, b in q)}
    out = dict(row, tags=tags)
    spans = rebuild_spans(row, tags)
    fixed = []
    for sp in spans:
        if sp["leaf"] != "NAME": fixed.append(sp); continue
        cut = [sp["i"]] + [e for e in sorted(edges) if sp["i"] < e < sp["j"]] + [sp["j"]]
        fixed += [dict(sp, i=a, j=b) for a, b in itertools.pairwise(cut)]
    out["spans"] = fixed
    out["name_merge"] = {"added": len(added), "disputed": len(disputed)}
    return out, ("disputed" if disputed else "added")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows"); ap.add_argument("names_dir"); ap.add_argument("set_name"); ap.add_argument("out")
    ap.add_argument("--disputed", choices=["drop", "keep"], default="drop")
    a = ap.parse_args()
    G, Q = read_answers(a.names_dir, a.set_name, "gemma"), read_answers(a.names_dir, a.set_name, "qwen")
    cnt, new_names, ex = collections.Counter(), collections.Counter(), []
    with open(a.out, "w", encoding="utf-8") as f, open(a.rows, encoding="utf-8") as _fh1:
        for line in _fh1:
            row = json.loads(line)
            new, outcome = merge_row(row, G.get(row["id"]), Q.get(row["id"]))
            cnt[outcome] += 1
            if outcome == "disputed" and a.disputed == "drop": continue
            # keep: the agreed names are added, the disputed tokens keep their stored label
            if outcome in ("added", "disputed") and new["name_merge"]["added"]:
                for k, (t0, t1) in enumerate(zip(row["tags"], new["tags"])):
                    if t0 != t1: new_names[new["tokens"][k].strip(".,!?;:()\"'")] += 1
                if len(ex) < 30: ex.append(" ".join(f"[{w}]" if t == "NAME" else w for w, t in zip(new["tokens"], new["tags"])))
            f.write(json.dumps(new, ensure_ascii=False, sort_keys=True) + "\n")
    lines = [f"# name_merge {a.set_name}", "", f"answers: gemma {len(G)}, qwen {len(Q)}; disputed rows: {a.disputed}", "",
             "| outcome | rows |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in cnt.most_common()]
    lines += ["", "most frequent new NAME tokens:", "", ", ".join(f"{w} ({n})" for w, n in new_names.most_common(80)), "",
              "examples:", ""] + [f"- {e}" for e in ex]
    with open(a.out.rsplit(".jsonl", 1)[0] + ".stats.md", "w", encoding="utf-8") as _fh:
        _fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
