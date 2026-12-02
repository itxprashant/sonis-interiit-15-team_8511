"""Acceptance gate (plan N2): does the Gemma attribute pass agree with the code-derived gold on eval validation? Gate: >= 85% on the
spans both have (same extent, same leaf), and per value precision / recall for the rare values.

  python -m tagger.experiments.attr_v6.acceptance --attrs attrs_val.jsonl [--gold outputs/tagger_v6/gold_attrs.json]
"""
from __future__ import annotations

import argparse
import collections
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attrs", required=True); ap.add_argument("--gold", default="outputs/tagger_v6/gold_attrs.json")
    a = ap.parse_args()
    with open(a.gold, encoding="utf-8") as _fh1:
        gold = json.load(_fh1)
    c, conf, status = collections.Counter(), collections.Counter(), collections.Counter()
    with open(a.attrs, encoding="utf-8") as _fh:
        for line in _fh:
            r = json.loads(line); status[r.get("attr_status")] += 1
            g = gold.get(r["id"])
            if not g: c["no gold row"] += 1; continue
            pred = {f"{s['i']}:{s['j']}": s.get("s") for s in r.get("spans") or []}
            for ij, gs in g["gold"].items():
                leaf = gs.split(".")[0]
                ps = pred.get(ij)
                if not ps or ps.split(".")[0] != leaf: c[(leaf, "unmatched")] += 1; continue
                gv, pv = gs.split(".", 1)[1], ps.split(".", 1)[1]
                c[(leaf, "n")] += 1; c[(leaf, "agree")] += gv == pv; conf[(leaf, gv, pv)] += 1
    n = sum(v for k, v in c.items() if isinstance(k, tuple) and k[1] == "n"); ok = sum(v for k, v in c.items() if isinstance(k, tuple) and k[1] == "agree")
    print(f"rows by attr_status {dict(status)}; matched spans {n}; agreement {ok / max(n, 1):.3f} (gate 0.85)")
    print("| leaf | matched | agree | unmatched |\n|---|---|---|---|")
    for leaf in ("ORDINAL", "ID", "SCORE"):
        print(f"| {leaf} | {c[(leaf, 'n')]} | {c[(leaf, 'agree')] / max(c[(leaf, 'n')], 1):.3f} | {c[(leaf, 'unmatched')]} |")
    print("\n| leaf | gold | gemma | spans |\n|---|---|---|---|")
    for (leaf, gv, pv), k in sorted(conf.items()): print(f"| {leaf} | {gv} | {pv} | {k} |")


if __name__ == "__main__":
    main()
