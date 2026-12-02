"""Source-only selective accuracy: give no credit for falling back to an unmeasured incumbent."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.common.reading.verbalisers import tamil as ta
from frontend.experiments.pronunciation_editor.tamil_reader_union import (
    classify,
    proposals,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_reader_report import FROZEN_MODEL, TARGETS, integer_forms, surface


def audit(pack, model, out):
    if out.exists() or sha(model)!=FROZEN_MODEL or any(sha(pack/(k+".jsonl"))!=TARGETS[k] for k in ("development","guards")):
        raise ValueError("frozen sources/weights and fresh output required")
    m=json.loads(model.read_text());dev=read(pack/"development.jsonl");guard=read(pack/"guards.jsonl")
    counts=defaultdict(lambda:defaultdict(Counter));traces=[];switches=defaultdict(list)
    for r in dev+guard:
        text=r["text"];pp=proposals(text)
        wanted={tuple(t["bounds"]):t for t in r["targets"] if t["role"] in ("ID","Q")}
        for arm in ("fixed","word","subword"):
            choices=[];seen=set();stats=Counter()
            for p in pp:
                if p["type"]!="integer":continue
                span=(p["a"],p["b"])
                role,prob=classify(text,p,arm,m)
                if span not in wanted:
                    stats["out_of_target_selected"]+=role is not None
                    continue
                t=wanted[span];seen.add(span);state="abstained"
                if role is not None:
                    voice=ta.digits(p["number"]) if role=="ID" else ta.cardinal(int(p["number"]))
                    state="correct" if surface(voice) in integer_forms(t["digits"])[t["role"]] else "wrong"
                    if (state=="correct") != (t["role"]==role):raise ValueError("role and execution disagree")
                    stats["selected"]+=1
                stats[state]+=1;choices.append({"bounds": list(span),"target": t["role"],"pick": role,"p_quantity": prob,"state": state})
            stats["missing"]+=len(wanted.keys()-seen);stats["targets"]+=len(wanted);stats["replies"]+=1
            both=bool(wanted) and len(choices)==2 and all(x["state"]=="correct" for x in choices)
            stats["both_correct"]+=both
            if wanted:switches[arm,r["stratum"],r["group"]].append(both)
            for bucket in (r["stratum"],"all" if wanted else "guards"):
                counts[arm][bucket].update(stats)
            traces.append({"id": r["id"],"arm": arm,"stratum": r["stratum"],"both": both,"choices": choices})
    paired=defaultdict(Counter)
    for (arm,stratum,_),vals in switches.items():
        if len(vals)!=2:raise ValueError("missing swapped source")
        for key in (arm+":"+stratum,arm+":all"):
            paired[key]["total_pairs"]+=1;paired[key]["both_orientations_and_roles_correct"]+=all(vals)
    out.mkdir(parents=True);write(out/"choices.jsonl",traces)
    result={"model_sha": FROZEN_MODEL,"choices_sha": sha(out/"choices.jsonl"),"counts": counts,"pairs": paired,
                "policy": "tamil_source_only_role_selectivity","no_incumbent_fallback_scored": True,"heard_ratings": 0}
    write_json(out/"report.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("pack","model","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();r=audit(a.pack,a.model,a.out)
    for arm,v in r["counts"].items():
        print(arm,{s:[c[k] for k in ("targets","correct","wrong","abstained","missing","both_correct","out_of_target_selected")]
                   for s,c in v.items() if s!="guard"})
