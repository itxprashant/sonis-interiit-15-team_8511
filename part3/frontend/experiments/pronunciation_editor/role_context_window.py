"""Predeclared four-token versus whole-sentence lexical contrast on exposed constructions."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from dataset_generation.data.pronunciation_editor.role_constructions import sha, verify
from dataset_generation.data.retrieval_research.supervision import write
from eval.experiments.pronunciation_editor.report import prediction
from eval.experiments.pronunciation_editor.role_report import contrast, summarize
from frontend.editor.facts import plans
from frontend.experiments.retrieval_research.campaign import write_json
from shared.paths import ROOT

from .role_lexical import fit, predict
from .role_study import PACK

FILES=("frontend/experiments/pronunciation_editor/role_context_window.py","frontend/experiments/pronunciation_editor/role_lexical.py",
       "eval/experiments/pronunciation_editor/role_report.py","frontend/experiments/pronunciation_editor/ROLE_GENERALIZATION.md")


def run(data,previous,out):
    if sha(data/"manifest.json")!=PACK:raise ValueError("fixed exposed construction pack required")
    cells=verify(data); ref=json.loads((previous/"report.json").read_text()); rows=[r for c in cells["dev"] for r in c["rows"]]
    if ref["data_manifest_sha256"]!=PACK or ref["policy"]!="matched_role_lexical_control_v1":raise ValueError("previous lexical fit required")
    for name,value in ref["evidence"].items():
        if sha(previous/name)!=value:raise ValueError("previous lexical audit changed")
    out.mkdir(parents=True,exist_ok=False);scores={};paired={};delta={};digests={};errors=[]
    for train in ("narrow","broad"):
        preds={}
        for window,radius in (("four",4),("whole",None)):
            w=fit(cells[train],radius=radius); p=predict(cells["dev"],w,radius=radius)
            key=train+"_"+window;preds[window]=p;scores[key]=summarize(cells["dev"],p)
            pf=out/(key+".predictions.jsonl");wf=out/(key+".weights.json");write(pf,p);write_json(wf,w)
            if window=="four" and (sha(wf)!=ref["evidence"][train+".weights.json"] or sha(pf)!=ref["evidence"][train+".predictions.jsonl"]
                    or scores[key]!=ref["runs"][train]):raise ValueError("four-token comparator does not reproduce the frozen fit")
            digests[pf.name]=sha(pf);digests[wf.name]=sha(wf)
            for r,cp in zip(rows,p,strict=True):
                if cp["complete_edit"]:continue
                want=next(pl for pl in plans(r["text"],r["lang"]) if pl["operation"]==r["target_operation"] and pl["fact"]==r["target_fact"])
                errors.append({"policy": key,"id": r["id"],"lang": r["lang"],"input": r["text"],"got": cp["spoken"],"want": prediction(r,want)["spoken"],
                    "cause": cp["plan"]["operation"]+" selected for "+r["target_operation"]})
        delta[train]=contrast(cells["dev"],preds["whole"],preds["four"])
        tally=defaultdict(Counter)
        for r,a,b in zip(rows,preds["four"],preds["whole"],strict=True):
            if r["id"]!=a["id"] or r["id"]!=b["id"]:raise ValueError("pair incorrectly aligned")
            key={(False,False):"both_wrong",(True,True):"both_correct",(True,False):"regressed",(False,True):"fixed"}[a["complete_edit"],b["complete_edit"]]
            for scope in ("all",r["lang"],r["lang"]+":"+r["target_operation"]):tally[scope][key]+=1
        paired[train]={k:{s:v[s] for s in ("both_correct","fixed","regressed","both_wrong")} for k,v in tally.items()}
    errfile=out/"wrong_cases.jsonl";write(errfile,errors);digests[errfile.name]=sha(errfile)
    report={"source_pack_sha256": PACK,"original_report_sha256": sha(previous/"report.json"),"runtime_sources": {p:sha(ROOT/p) for p in FILES},
        "policy": "fixed_lexical_four_vs_all_exposed_v1","four_token_outputs_byte_identical": True,"scores": scores,"whole_minus_four": delta,
        "transitions": paired,"failed_policy_memberships": len(errors),"files": digests,"scope": "exposed constructed development; no confirmation, threshold changes or listening"}
    write_json(out/"report.json",report);return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","previous","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();r=run(a.data,a.previous,a.out)
    print(json.dumps({arm:{k:v["correct"] for k,v in scores.items() if k in ("all","lang:ta","lang:hi","lang:en")} for arm,scores in r["scores"].items()},sort_keys=True))


if __name__=="__main__":main()
