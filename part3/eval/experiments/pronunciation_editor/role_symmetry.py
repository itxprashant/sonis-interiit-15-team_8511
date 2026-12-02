"""Exact counterexamples for the standalone consistency term on the constructed role study."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

from dataset_generation.data.pronunciation_editor.role_constructions import (
    edges,
    sha,
    verify,
)
from frontend.editor.facts import projection_ids
from frontend.experiments.pronunciation_editor.program_choice import request
from frontend.experiments.pronunciation_editor.role_study import PACK
from frontend.experiments.retrieval_research.campaign import write_json

from .report import prediction
from .role_report import summarize


def proof(data):
    if sha(data/"manifest.json")!=PACK:raise ValueError("fixed role construction pack required")
    dev=verify(data)["dev"]; out={}
    for orientation in ("correct","inverted","copy"):
        preds=[];counts=Counter();gold_mass=Counter()
        for cell in dev:
            menus=[];probs=[]
            for r in cell["rows"]:
                menu=request({k:r[k] for k in ("id","text","lang")})["legal_plans"]
                if sorted(p["operation"] for p in menu)!=["COPY","DIGITS","QUANTITY"]:
                    raise ValueError("proof requires the three source-bound choices")
                op=r["target_operation"]
                preferred=op if orientation=="correct" else "COPY" if orientation=="copy" else {"DIGITS":"QUANTITY","QUANTITY":"DIGITS"}[op]
                mass=[Fraction(18 if p["operation"]==preferred else 1,20) for p in menu]
                if sum(mass)!=1:raise ValueError("incomplete probability mass")
                pl=menu[mass.index(max(mass))];preds.append(prediction(r,pl))
                gold_mass[str(sum(v for v,p in zip(mass,menu,strict=True) if p["operation"]==op and p["fact"]==r["target_fact"]
                                  and [p["start"],p["end"]]==r["target_span"]))]+=1
                menus.append(menu);probs.append(mass)
            for i,j,rel in edges(cell):
                for ops in (False,True):
                    left,right,n=projection_ids(menus[i],menus[j],rel,operations=ops)
                    def project(keys,mass):
                        v=[Fraction(0) for _ in range(n)]  # noqa: B023 - closure left as written (frozen study)
                        for k,p in zip(keys,mass,strict=True):v[k]+=p
                        return v
                    if project(left,probs[i])!=project(right,probs[j]):
                        raise ValueError(f"{orientation}: projected distributions do not coincide")
                    counts[("operation_group" if ops else "fact")+":"+rel["kind"]]+=1
        summary=summarize(dev,preds)["all"]
        if summary["correct"]!=(576 if orientation=="correct" else 0):raise ValueError("unexpected execution of analytic policy")
        ce=-sum(n*math.log(float(Fraction(v))) for v,n in gold_mass.items())/summary["n"]
        out[orientation]={"source_rows": summary["n"],"correct": summary["correct"],"hard_pairs": summary["pairs"],
            "equal_mass_projections": dict(counts),"total_projections": sum(counts.values()),"projected_js_exact": "0",
            "correct_target_mass_counts": dict(gold_mass),"mean_supervised_ce": ce}
    return {"policy": "role_loss_symmetry_certificate_v1","data_manifest_sha256": PACK,"orientations": out,
                "uses_gold_to_construct_counterexample": True,"not_a_model_fit": True,"scope": "three-plan constructed role graphs only"}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args();r=proof(a.data)
    if a.out.exists():
        if json.loads(a.out.read_text())!=r:raise ValueError("existing proof differs")
    else:write_json(a.out,r)
    print(json.dumps({n:[v["correct"],v["source_rows"],v["total_projections"],v["projected_js_exact"],v["mean_supervised_ce"]] for n,v in r["orientations"].items()}))


if __name__=="__main__":main()
