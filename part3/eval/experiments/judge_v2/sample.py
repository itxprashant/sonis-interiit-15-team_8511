"""Calibration sample for judge v2: validation spans of regex@e2e where strict (`text_ok`) and judge v1 (`llm_ok`) disagree, plus agreements.

    python -m eval.experiments.judge_v2.sample [RUN_DIR]     (default outputs/tagger_v5/judge_v1_val; writes sample.jsonl next to this file)

Draw: seed 4 through rng_for("judge_v2_calib", cell). Quotas per (group, strict, judge) cell below; `weight` = cell size / drawn, so
agreement and error rates can be re-weighted to the whole run. Validation split only (the run's items.json says which).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from shared.rng import rng_for

RUN = Path("outputs/tagger_v5/judge_v1_val")
SYSTEM = "regex@e2e"
QUOTA = {("fact", True, False): 40, ("fact", False, True): 25, ("other", True, False): 25, ("other", False, True): 30,   # disagreements: 120
         ("fact", True, True): 14, ("fact", False, False): 8, ("other", True, True): 12, ("other", False, False): 6}      # agreements: 40
OUT = Path(__file__).with_name("sample.jsonl")


def main(run=RUN):
    run = Path(run)
    items = json.loads((run / "items.json").read_text(encoding="utf-8"))
    assert items["split"] == "validation", items["split"]
    its = {it["id"]: it for it in items["items"]}
    J = json.loads((run / "judge_gemma.json").read_text(encoding="utf-8"))
    with open(run / "joined.jsonl", encoding="utf-8") as _fh:
        out = {(r["system"], r["id"]): r["output"] for r in map(json.loads, _fh)}
    S = pd.read_csv(run / "spans.csv")
    S = S[(S.system == SYSTEM) & S.group.isin(["fact", "other"]) & S.llm_ok.notna()].copy()
    S["s"], S["j"] = S.text_ok.astype(bool), S.llm_ok.astype(bool)
    rows = []
    for (g, s, j), n in QUOTA.items():
        cell = S[(S.group == g) & (S.s == s) & (S.j == j)].sort_values(["id", "k"])
        idx = rng_for("judge_v2_calib", g, str(s), str(j)).sample(range(len(cell)), min(n, len(cell)))
        for i in sorted(idx):
            r = cell.iloc[i]
            it = its[r.id]; sp = it["facts" if g == "fact" else "others"][int(r.k)]
            key = f"{SYSTEM}|{r.id}"
            rows.append({"key": f"{key}|{g}|{int(r.k)}", "pair": it["pair"], "group": g, "cls": r.cls, "surface": r.surface, "input": it["text"],
                             "gold": it["oracle"], "output": out[(SYSTEM, r.id)], "accepted": sp.get("readings", []), "forbidden": sp.get("forbidden", []),
                             "strict": bool(r.s), "judge": bool(r.j), "judge_verdict": r.llm_verdict, "judge_said": r.llm_said,
                             "reply_verdict": J["replies"][key]["verdict"], "reply_changes": J["replies"][key]["changes"],
                             "weight": len(cell) / min(n, len(cell))})
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} spans -> {OUT}")


if __name__ == "__main__":
    main(*sys.argv[1:])
