"""Hold the trained Tamil pointer fixed and intervene only on its mention states."""
from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.editor.facts import atoms
from frontend.experiments.pronunciation_editor.program_choice import request
from frontend.experiments.pronunciation_editor.role_mention_pilot import BASE, PRIOR
from frontend.experiments.pronunciation_editor.role_mentions import OPS, locate
from frontend.experiments.pronunciation_editor.role_study import load_inputs
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .report import prediction
from .role_mention_audit import obj, require


def where(row):
    numeral=[a for a in atoms(row["text"]) if a["kind"]=="number"]
    sp=locate(row["text"],row["lang"]);require(len(numeral)==1 and sp,"unbound number or roles")
    a=numeral[0]
    if a["end"]<=min(s[0] for s in sp):return "number_before"
    if a["start"]>=max(s[1] for s in sp):return "number_after"
    raise ValueError("unexpected number between the two role mentions")


def measure(cells,pp):
    counts={};seen=0
    for cell in cells:
        for row in cell["rows"]:
            if row["lang"]!="ta":continue
            p=pp[row["id"]];score=int(prediction(row,p["plan"])["complete_edit"]);pos=where(row);seen+=1
            for key in ("all",pos,row["target_operation"],pos+":"+row["target_operation"],"family:"+cell["family"]):
                d=counts.setdefault(key,Counter());d["n"]+=1;d["correct"]+=score
    require(seen==len(pp)==192 and all(counts[pos+":"+op]["n"]==48 for pos in ("number_before","number_after") for op in OPS),"balanced Tamil slices")
    return {k:{"n": v["n"],"correct": v["correct"]} for k,v in counts.items()}


def paired(rows,left,right):
    pairs=[(prediction(x,left[x["id"]]["plan"])["complete_edit"],prediction(x,right[x["id"]]["plan"])["complete_edit"]) for x in rows]
    return {"n": len(pairs),"fixed": sum(l and not r for l,r in pairs),"regressed": sum(r and not l for l,r in pairs)}


def analyze(data,runs,run,dest):
    if dest.exists():raise ValueError("new immutable diagnostic required")
    groups=load_inputs(data,False)[0];cells=groups["dev"];rows=[r for c in cells for r in c["rows"] if r["lang"]=="ta"]
    ids={x["id"] for x in rows};old=runs/BASE/"out";pr=obj(old/"report.json")
    require(sha(old/"report.json")==PRIOR and obj(old/"independent_role_audit_v1.json")["all_checks_pass"],"audited historical source")
    policies={};reference_digests={}
    def load_predictions(d,f,table):
        require(sha(d/f)==table[f],"different stored decisions");return {p["id"]:p for p in read(d/f) if p["id"] in ids}
    for arm in ("wide_augmentation","broad_head"):
        f=f"predictions/{arm}/development.jsonl";policies[arm]=load_predictions(old,f,pr["prediction_files"]);reference_digests[arm]=sha(old/f)
    result={"policy": "fixed_pointer_mention_intervention_v1","historical_report_sha256": PRIOR,
                "historical_predictions": reference_digests,"audited_full": False,"speaker_ratings": 0}
    if run is not None:
        out=run/"out";audit=obj(out/"independent_mention_full_v1.json");rr=obj(out/"report.json")
        require(audit["all_checks_pass"] and audit["report_sha256"]==sha(out/"report.json") and audit["checked_decisions"]==6048,"independently audited full only")
        records=read(out/"records.jsonl");ix=[i for i,a in enumerate(records) if a["id"] in ids]
        require([records[i]["id"] for i in ix]==[x["id"] for x in rows] and len(ix)==192,"aligned Tamil inputs")
        for f in ("features.npz","records.jsonl","actual/weights.npz"):require(sha(out/f)==rr["files"][f],"bound model inputs")
        with np.load(out/"features.npz",allow_pickle=False) as f:
            h,m,z,s=[f[k] for k in ("hidden","mentions","base_logits","signs")]
        with np.load(out/"actual/weights.npz",allow_pickle=False) as f:q,k=f["query"],f["key"]
        means={}
        for op in range(2):
            for pos in range(2):
                tr=[i for i,r in enumerate(records) if r["split"]=="broad" and r["lang"]=="ta" and r["positions"][op]==pos]
                require(len(tr)==192,"training mean");means[op,pos]=m[tr,op].mean(0)
        query=h[ix]@q.T;states=m[ix];proto=np.stack([[means[j,records[i]["positions"][j]] for j in range(2)] for i in ix])
        actual_saved=load_predictions(out,"predictions/actual/development.jsonl",rr["prediction_files"])
        policies["prototype_trained"]=load_predictions(out,"predictions/prototype/development.jsonl",rr["prediction_files"])
        deltas={};changes={}
        for name,mp in (("actual",states),("actual_weights_mean_states",proto),("actual_weights_swapped_states",states[:,::-1,:])):
            u=(query[:,None,:]*(mp@k.T)).sum(-1)/np.float32(math.sqrt(32));d=(u[:,0]-u[:,1])*.5
            zz=z[ix]+d[:,None]*s[ix];deltas[name]=d;po={};max_drift=0.
            for n,(i,row) in enumerate(zip(ix,rows,strict=True)):
                menu=request(row)["legal_plans"];require(menu==records[i]["plans"],"source plans");v=zz[n,:len(menu)].tolist();pick=v.index(max(v))
                result_row=dict(prediction(row,menu[pick]),logits=v,pick=pick,delta=float(d[n]));po[row["id"]]=result_row
                raw=policies["broad_head"][row["id"]];require(raw["pick"]==int(np.argmax(z[i,:len(menu)])),"zero correction changed broad head")
                if name=="actual":
                    p=actual_saved[row["id"]];max_drift=max(max_drift,max(abs(a-b) for a,b in zip(v,p["logits"],strict=True)))
                    require(p["pick"]==pick and max_drift<=.001,"full actual replay")
            policies[name]=po;changes[name]={"median_absolute_correction": float(np.median(np.abs(d))),"maximum_absolute_correction": float(np.max(np.abs(d)))}
        require(np.max(np.abs(deltas["actual"]+deltas["actual_weights_swapped_states"]))<1e-5,"swapping must negate the role correction")
        for name in ("actual","actual_weights_mean_states","actual_weights_swapped_states"):
            write(dest/(name+".jsonl"),list(policies[name].values()))
        result.update(audited_full=True,full_report_sha256=audit["report_sha256"],full_audit_sha256=sha(out/"independent_mention_full_v1.json"),
            correction_magnitudes=changes,swap_negates_correction=True,paired_actual_minus={k:paired(rows,policies["actual"],policies[k])
                  for k in ("broad_head","prototype_trained","actual_weights_mean_states","actual_weights_swapped_states")})
    result["slices"]={n:measure(cells,pp) for n,pp in policies.items()}
    write_json(dest/"report.json",result)
    for n,z in result["slices"].items():print(n,{k:z[k]["correct"] for k in ("all","number_before:DIGITS","number_after:DIGITS","number_before:QUANTITY","number_after:QUANTITY")})
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data-root","runs","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--full-run",type=Path);a=p.parse_args();analyze(a.data_root,a.runs,a.full_run,a.out)


if __name__=="__main__":main()
