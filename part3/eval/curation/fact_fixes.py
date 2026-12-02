"""Reading fixes for single facts of an eval set (the v7 relabel's FACT findings, docs/plans/final_tagger_run.md §3).

One fix per line: {"id", "surface", "old", "new", "action": "add" | "replace", "why", "by"}, and optionally "spoken": the words of the
fact in the row's spoken reply (`normalised`) when they are not the old preferred (they are replaced by `new` there).
The fact (or `others` entry) of row `id` with that `surface` that still holds `old` (as preferred or a reading) gets `new` as its
preferred and first reading, and `new` leaves `forbidden`. "replace" also removes `old` from the readings and adds it to `forbidden`
(a wrong reading: a typo, a wrong number, a dropped word); "add" keeps `old` accepted (a style choice: vehicle numbers digit by
digit, a native-language reading of a native span, a two-digit year said as two digits). Idempotent.

  python -m eval.curation.fact_fixes devr                       # apply eval/data/devr/fact_fixes.jsonl to eval/data/devr/final.jsonl
  python -m eval.curation.fact_fixes val --patches              # print clean/patches.jsonl lines (full facts / others) for the
                                                                # validation fixes in eval/data/clean/fact_fixes.jsonl
dev-R has no patch file (its rows are frozen from the cluster run by eval.generator.devr_freeze, which applies the same fixes);
validation fixes go through eval/data/clean/patches.jsonl like every other clean fix.
"""
from __future__ import annotations

import argparse
import json
import sys

from shared import jsonl
from shared.paths import EVAL_DATA

FILES = {"devr": (EVAL_DATA / "devr" / "fact_fixes.jsonl", EVAL_DATA / "devr" / "final.jsonl"),
         "val": (EVAL_DATA / "clean" / "fact_fixes.jsonl", EVAL_DATA / "clean" / "final.jsonl")}


def rd(p):
    return jsonl.read(p)


def fix_fact(row, f, fx):
    """-> None, or why the fix could not be placed. The preferred reading is the oracle's (`normalised`) words for the fact, so a
    new preferred replaces the old one inside `normalised` once (as clean.py's own preferred rewrites do); when the old preferred
    is not found there, an "add" only adds the reading and a "replace" fails."""
    rs = [x for x in (f.get("readings") or []) if x != fx["new"]]
    forb = [x for x in (f.get("forbidden") or []) if x != fx["new"]]      # a reading the fix accepts is no longer forbidden
    if fx["action"] == "replace":
        rs = [x for x in rs if x != fx["old"]]
        forb += [] if fx["old"] in forb else [fx["old"]]
    cur, nz = f.get("preferred") or "", row.get("normalised") or ""
    if fx.get("spoken") and fx["spoken"] in nz:            # the spoken reply says the fact another way (even a wrong value)
        row["normalised"] = nz.replace(fx["spoken"], fx["new"], 1); f["preferred"] = fx["new"]
    elif cur != fx["new"]:
        if cur and cur in nz: row["normalised"] = nz.replace(cur, fx["new"], 1); f["preferred"] = fx["new"]
        elif fx["action"] == "replace": return f"old preferred {cur!r} not in normalised"
    lead = [f["preferred"]] if f["preferred"] != fx["new"] else []
    f["readings"] = [x for x in lead if x in rs] + [fx["new"]] + [x for x in rs if x not in lead]
    f["forbidden"] = forb
    return None


def matches(f, fx):
    """the fact a fix is for: same surface, and `old` is still its preferred / one of its readings, or the fix is already in"""
    return f.get("surface") == fx["surface"] and (f.get("preferred") in (fx["old"], fx["new"]) or fx["old"] in (f.get("readings") or [])
                                                   or (fx["action"] == "replace" and fx["old"] in (f.get("forbidden") or [])))


def apply(rows, fixes):
    """-> number of facts changed; exits on a fix that matches no fact or more than one"""
    by, bad, n = {r["id"]: r for r in rows}, [], 0
    for fx in fixes:
        r = by.get(fx["id"])
        if r is None: bad.append(f"{fx['id']}: unknown id"); continue
        hits = [f for f in (r.get("facts") or []) + (r.get("others") or []) if matches(f, fx)]
        if len(hits) != 1: bad.append(f"{fx['id']} {fx['surface']!r}: {len(hits)} matching facts"); continue
        if (why := fix_fact(r, hits[0], fx)): bad.append(f"{fx['id']} {fx['surface']!r}: {why}"); continue
        n += 1
    if bad: sys.exit("fact fixes that do not apply:\n  " + "\n  ".join(bad))
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set", choices=list(FILES)); ap.add_argument("--patches", action="store_true")
    a = ap.parse_args(argv)
    fixes_p, rows_p = FILES[a.set]
    rows, fixes = rd(rows_p), rd(fixes_p)
    n = apply(rows, fixes)
    if a.patches:
        ids = list(dict.fromkeys(fx["id"] for fx in fixes)); by = {r["id"]: r for r in rows}
        for i in ids:
            why = "v7 relabel FACT fix: " + "; ".join(f"{fx['surface']}: {fx['why']}" for fx in fixes if fx["id"] == i)
            print(json.dumps({"id": i, "why": why, "facts": by[i].get("facts") or [], "others": by[i].get("others") or [], "normalised": by[i]["normalised"]}, ensure_ascii=False, sort_keys=True))
        return
    jsonl.write(rows_p, rows)
    print(f"{a.set}: {n} facts fixed in {rows_p}", file=sys.stderr)


if __name__ == "__main__":
    main()
