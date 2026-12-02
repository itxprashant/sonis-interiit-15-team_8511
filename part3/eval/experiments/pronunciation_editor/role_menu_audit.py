"""Decompose source-independent menu cues on the fixed construction development pack."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from dataset_generation.data.pronunciation_editor.role_constructions import sha, verify
from frontend.experiments.pronunciation_editor.program_choice import request
from frontend.experiments.pronunciation_editor.role_study import PACK
from frontend.experiments.retrieval_research.campaign import write_json


def default_majority(counts):
    return "QUANTITY" if counts["QUANTITY"]>counts["DIGITS"] else "DIGITS"


def inspect(directory):
    if sha(directory/"manifest.json")!=PACK:raise ValueError("declared construction development pack required")
    tables={};tests=[];balance={}
    for name,cells in verify(directory).items():
        order_table=defaultdict(Counter);blind=defaultdict(Counter);fixed=defaultdict(Counter)
        for c in cells:
            for r in c["rows"]:
                src={k:r[k] for k in ("id","text","lang")}
                menu=request(src)["legal_plans"]; ops=tuple(p["operation"] for p in menu);label=r["target_operation"];l=r["lang"]
                if sorted(ops)!=["COPY","DIGITS","QUANTITY"]:raise ValueError("three complete operations required")
                no_order=tuple(sorted((p["operation"],p["start"],p["end"],r["text"][p["start"]:p["end"]]) for p in menu))
                blind[l,no_order][label]+=1;order_table[l,ops][label]+=1;fixed[l][ops.index(label)]+=1
                if name=="dev":tests.append((l,c["family"],ops,label))
        if any(v["DIGITS"]!=v["QUANTITY"] for v in blind.values()):raise ValueError("unordered source menu may reveal the intended role")
        if len(order_table)!=18:raise ValueError("all six candidate orders must occur in each language")
        balance[name]={"rows": sum(sum(v.values()) for v in blind.values()),"unordered_signatures": len(blind),
                           "correct_hindsight_unordered": sum(max(v.values()) for v in blind.values())}
        tables[name]=order_table,fixed
    result=defaultdict(Counter)
    for l,fam,ops,label in tests:
        remaining=[v for v in ops if v!="COPY"];guesses={"first_noncopy":remaining[0],"last_noncopy":remaining[-1]}
        for i in range(3):guesses["fixed_index_"+str(i)]=ops[i]
        for train in ("narrow","broad"):
            table,fixed=tables[train]
            guesses[train+"_order_majority"]=default_majority(table[l,ops])
            guesses[train+"_index_mode"]=ops[max(range(3),key=lambda i:fixed[l][i])]
        guesses["hindsight_order_majority_ceiling"]=default_majority(tables["dev"][0][l,ops])
        for scope in ("all",l,l+":"+fam):
            result[scope]["n"]+=1
            for n,guess in guesses.items():result[scope][n]+=guess==label
    hist={n:{l:{" ".join(o):dict(counts) for (lang,o),counts in sorted(tab.items()) if l==lang}
             for l in ("en","hi","ta")} for n,(tab,_) in tables.items()}
    return {"policy": "constructed_role_menu_only_v1","manifest_sha256": PACK,"seed": 4,
        "balance": balance,"operation_order_counts": hist,"scores": result,
        "tie_rules": "DIGITS for equal role counts; smallest index for equal index counts",
        "scope": "observed training-only menu shortcut predictions and separately labeled development hindsight ceiling; no model or holdout"}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args();r=inspect(a.data)
    if a.out.exists():
        if json.loads(a.out.read_text())!=r:raise ValueError("existing menu diagnostic differs")
    else:write_json(a.out,r)
    print(json.dumps({k:r["scores"][k] for k in ("all","en","hi","ta")},sort_keys=True))


if __name__=="__main__":main()
