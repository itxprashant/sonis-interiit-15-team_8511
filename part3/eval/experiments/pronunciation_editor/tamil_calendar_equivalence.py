"""Post hoc limited full-reply equivalence check; retain original exact scores."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

ORDINAL = {"ஐந்தாம்":"ஐந்தாவது", "இருபத்திரண்டாம்":"இருபத்திரண்டாவது"}
MATRIX = "7870caa525a29163250698861046e8430efe694f26b380d1f05a61110908827a"


def variants(row):
    w = row["expected"]; forms = {w}
    ref, = [s for s in ORDINAL if s in w.split()]
    forms.add(w.replace(ref, ORDINAL[ref], 1))
    # The explicit noun is in the second sentence ("22ம். தேதி மாறியது.").
    # A synthetic noun before its full stop is optional; the second sentence
    # and all source-written nouns, suffixes and marks must remain literal.
    if row["cohort"]=="keep_repetition" and "ம். தேதி மாறியது." in row["source"]:
        forms |= {s.replace(" தேதி. தேதி மாறியது.", ". தேதி மாறியது.", 1) for s in forms}
    return forms


def run(result, out):
    matrix=result/"date_matrix.jsonl"
    if out.exists() or sha(matrix)!=MATRIX or json.loads((result/"report.json").read_text())["evidence"][matrix.name]!=MATRIX:
        raise ValueError("new output and exact earlier scoring matrix required")
    c=defaultdict(Counter); records=[]
    for row in read(matrix):
        forms=variants(row);cc=c[row["cohort"]]
        cc["n"]+=1
        before=row["before"] in forms;after=row["after"] in forms
        cc["before_full_variant"]+=before;cc["after_full_variant"]+=after
        cc["fixed"]+=after and not before;cc["regressed"]+=before and not after
        records.append({"id": row["id"],"before": before,"after": after,"allowed": sorted(forms)})
    out.mkdir(parents=True);write(out/"forms.jsonl",records)
    report={"counts": {k:dict(v) for k,v in c.items()},"frozen_exact_matrix": MATRIX,
                "accepted_forms_sha": sha(out/"forms.jsonl"),"post_hoc": True,"listener_ratings": 0}
    write_json(out/"report.json",report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--result",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();print(json.dumps(run(a.result,a.out),indent=2))
