"""Filter the C3 generated rows before training (1 Dec, after C2f-warm): drop rows whose labels contradict the cell's convention.

    python -m dataset_generation.data.final_v7.c3_filter OUT_DIR IN.jsonl [IN.jsonl ...]

C2f-warm read `Phase II`, `Sector IV` as ID. In the C3 rows the salvage kept, Roman numerals after a heading word were CARDINAL 805
times but ID 348 and LETTERS 142 times: Gemma wrote extra numerals beyond the planned slot and no plan check covered them. A row is
dropped when
1. salvage rule `agreed_off_plan` kept it (both models agree, against the plan: the plan is the convention here);
2. a Roman numeral (I-XII) right after a heading word (Class, Sem, Phase, Sector ...) is not CARDINAL;
3. it is a run_times row and a `mm:ss` time taken (minutes 13-59, no clock word after it) is not MEASURE.
Writes OUT_DIR/<input file name> (same name; inputs with the same name get their parent folder prefixed) and OUT_DIR/c3_filter.md.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

ROMAN = re.compile(r"^(I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII)[.,;:!?]?$")
HEADS = {"class", "sem", "semester", "part", "phase", "standard", "std", "grade", "paper", "volume", "vol", "level", "schedule", "sector",
         "section", "chapter", "unit", "book", "stage", "round", "term", "year", "form", "kaksha", "कक्षा", "भाग", "चरण"}
RUN = re.compile(r"^(1[3-9]|[2-5]\d):[0-5]\d[.,;:!?]?$")
CLOCK_AFTER = {"baje", "bje", "बजे", "hrs", "hr", "am", "pm", "मणि", "மணி", "மணிக்கு", "manikku", "ist"}


def why_drop(row):
    if row.get("salvage") == "agreed_off_plan": return "agreed_off_plan"
    T, tags = row["tokens"], row["tags"]
    for k in range(1, len(T)):
        if ROMAN.match(T[k]) and T[k - 1].strip(".,:;").lower() in HEADS and tags[k] != "CARDINAL": return f"roman_{tags[k]}"
    if ":run_times:" in str(row.get("id", "")):
        for k, t in enumerate(T):
            nxt = T[k + 1].strip(".,").lower() if k + 1 < len(T) else ""
            if RUN.match(t) and nxt not in CLOCK_AFTER and tags[k] != "MEASURE": return f"run_{tags[k]}"
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path); ap.add_argument("inputs", type=Path, nargs="+")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    names = collections.Counter(p.name for p in a.inputs)
    cnt = collections.Counter()
    for p in a.inputs:
        dst = a.out / (p.name if names[p.name] == 1 else f"{p.parent.name}_{p.name}")
        with open(p, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
            for line in f:
                row = json.loads(line)
                w = why_drop(row)
                if w: cnt[f"{p.parent.name}/{p.name}: {w}"] += 1; continue
                cnt[f"{p.parent.name}/{p.name}: kept"] += 1
                g.write(line)
    L = ["# C3 filter", "", "| file: outcome | rows |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in sorted(cnt.items())]
    (a.out / "c3_filter.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
