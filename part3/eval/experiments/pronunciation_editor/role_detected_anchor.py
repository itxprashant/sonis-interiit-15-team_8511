"""Evaluate source-only chunk proposals against exposed, supplied span boundaries; no choice labels."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from dataset_generation.data.retrieval_research.build import digest
from dataset_generation.data.retrieval_research.supervision import read
from frontend.experiments.pronunciation_editor.anchored_candidates import candidates
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .role_anchor_scope import bounds
from .role_mention_scope import VALIDATION

BOUNDARY_MARKS=set(".,;:!?।॥…“”‘’\"'()[]{}«»")


def trimmed(text,a,b):
    while a<b and (text[a].isspace() or text[a] in BOUNDARY_MARKS):a+=1
    while b>a and (text[b-1].isspace() or text[b-1] in BOUNDARY_MARKS):b-=1
    return a,b


def audit(path,*,punctuation_control=False):
    if path.name!="validation.jsonl" or sha(path)!=VALIDATION:raise ValueError("already exposed validation only")
    rows=read(path);cache={};counts=defaultdict(Counter)
    if len(rows)!=600 or {r["split"] for r in rows}!={"validation"}:raise ValueError("frozen 600 required")
    for row in rows:
        text=" ".join(row["words"]);l=row["lang"];key=(text,l)
        if digest(text)!=row["raw_text_sha256"]:raise ValueError("source hash changed")
        if key not in cache:cache[key]=candidates(text,l)  # no target boundary, ID or type reaches proposal
        a,b=bounds(row["words"],row["start"],row["end"])
        if text[a:b]!=row["orig"]:raise ValueError("target annotation not bound")
        within=[g for g in cache[key] if a<=g["start"]<g["end"]<=b]
        exact=[g for g in within if (g["start"],g["end"])==(a,b)]
        hits=lambda gs,op:any(p["operation"]==op for g in gs for p in g["plans"])
        paired=lambda gs:any({"DIGITS","QUANTITY"}<={p["operation"] for p in g["plans"]} for g in gs)
        flags={"n": 1,"any_group_inside": bool(within),"multiple_groups_inside": len(within)>1,
                   "predicted_group_equals_archived_span": bool(exact),"inside_has_both_roles": paired(within),
                   "exact_has_both_roles": paired(exact),"inside_has_money": hits(within,"MONEY"),"exact_has_money": hits(exact,"MONEY")}
        if punctuation_control:
            span=trimmed(text,a,b)
            matches=[g for g in within if trimmed(text,g["start"],g["end"])==span]
            flags.update(match_ignoring_outer_marks=bool(matches),outer_marks_only_gain=bool(matches) and not exact,
                         has_inside_but_not_complete_after_trim=bool(within) and not matches,
                         both_roles_if_outer_marks_ignored=paired(matches))
        for k in ("all","pair:"+row["pair"],"reading:"+l,"tag:"+row["tag"],row["pair"]+":"+row["tag"]):
            for field,v in flags.items():counts[k][field]+=int(v)
    return {"policy": "automatic_complete_chunk_boundary_marks_v1" if punctuation_control else "automatic_complete_chunk_coverage_v1","validation_sha256": VALIDATION,
                "counts": {k:dict(v) for k,v in sorted(counts.items())},"distinct_reply_language_encodings": len(cache),
                "no_target_boundaries_in_proposal": True,"partial_chunk_plans_allowed": False,"selected_readings": 0,
                "natural_holdout_opened": False,"scope": "raw input with recorded span language; archived span boundaries used only to count overlap, not true reading accuracy"}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--validation",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--punctuation-control",action="store_true");a=p.parse_args();r=audit(a.validation,punctuation_control=a.punctuation_control)
    if a.out.exists():
        if json.loads(a.out.read_text())!=r:raise ValueError("existing scope differs")
    else:write_json(a.out,r)
    print(json.dumps({k:r["counts"][k] for k in ("all","pair:ta-en","reading:ta")},sort_keys=True))


if __name__=="__main__":main()
