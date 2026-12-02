"""One fixed full Tamil pointer comparison, gated on independently audited GPU compatibility."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from importlib import metadata
from pathlib import Path

import numpy as np

from dataset_generation.data.retrieval_research.supervision import read, write
from eval.experiments.pronunciation_editor.report import prediction
from frontend.editor.group_program import build as group_head
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT

from .program_choice import request
from .program_residual import model_identity
from .role_mention_pilot import (
    ARMS,
    BASE,
    PRIOR,
    WEIGHTS,
    artifacts,
    binding_record,
    extract,
    fit,
    order,
    pointer,
    prototypes,
)
from .role_mentions import POLICY as PILOT_POLICY
from .role_mentions import locate
from .role_study import GUARDS, PACK, bind_heads, load_inputs
from .source_features import prepare

POLICY="source_mention_pointer_full_v1"
PILOT="editor_role_mention_pilot_01"
RUNTIME=("frontend/experiments/pronunciation_editor/ROLE_MENTION_FULL.md",
         "frontend/experiments/pronunciation_editor/role_mention_full.py",
         "frontend/experiments/pronunciation_editor/role_mention_pilot.py",
         "frontend/experiments/pronunciation_editor/role_mentions.py",
         "frontend/experiments/pronunciation_editor/source_features.py",
         "frontend/experiments/pronunciation_editor/role_study.py")


def obj(p):return json.loads(p.read_text())


def inputs(data,runs):
    groups,_,ev,*_=load_inputs(data,False);w,dev=artifacts(runs);old=runs/BASE/"out"
    previous={"dev":dev};bound=obj(old/"report.json")["prediction_files"]
    for co in GUARDS:
        key=f"predictions/broad_head/{co}.jsonl"
        if sha(old/key)!=bound[key]:raise ValueError("changed historical guard")
        prev=read(old/key)
        if [x["id"] for x in prev]!=[x["id"] for x in ev[co]]:raise ValueError("historical guard misalignment")
        previous[co]={x["id"]:x for x in prev}
    cohort=[(name,c["id"],r) for name in ("broad","dev") for c in groups[name] for r in c["rows"]]
    cohort.extend(("exposed_context","exposed_context",r) for r in ev["exposed_context"])
    if len(cohort)!=2448 or len({r["id"] for _,_,r in cohort})!=len(cohort):raise ValueError("full disjoint sources required")
    if any(locate(r["text"],r["lang"]) for r in ev["exposed_numeric"]):raise ValueError("numeric fallback assumption changed")
    return groups,ev,w,previous,cohort


def pilot_evidence(runs,receipt,expected):
    out=runs/PILOT/"out";r=obj(out/"report.json");ex=obj(out.parent/"execution.json");a=obj(receipt)
    if (sha(receipt)!=expected or not a["all_checks_pass"] or a["report_sha256"]!=sha(out/"report.json")
            or a["job_id"]!=ex["job_id"] or a["git_sha"]!=ex["git_sha"] or ex["exit_status"]!=0
            or not ex["snapshot_verified"] or r["policy"]!=PILOT_POLICY or not r["complete"] or not r["pilot"]
            or a["source_bindings"]!=576 or a["frozen_plans_changed"]!=0 or a["frozen_development_decisions"]!=144
            or r["fitted_development_scored"] or a["fitted_development_scored"]):raise ValueError("verified pilot required")
    for k in ("records.jsonl","features.npz"):
        if sha(out/k)!=r["files"][k]:raise ValueError("pilot source features changed")
    return out


def pilot_parity(folder,records,arrays):
    old=read(folder/"records.jsonl");indices={x["id"]:i for i,x in enumerate(records)};ii=[indices[r["id"]] for r in old]
    for i,prior in zip(ii,old,strict=True):
        if records[i]!=prior:
            fields=sorted(k for k in set(prior)|set(records[i]) if records[i].get(k)!=prior.get(k))
            raise ValueError(f"pilot source/token binding mismatch: {prior['id']} {fields}")
    drift={}
    with np.load(folder/"features.npz",allow_pickle=False) as f:
        if set(f.files)!=set(arrays):raise ValueError("different feature schema")
        for k in f.files:
            a=arrays[k][ii];b=f[k];d=float(np.max(np.abs(a-b)));drift[k]=d
            if d>(.001 if k=="base_logits" else 0):raise ValueError("pilot feature drift: "+k)
        for i,rec in enumerate(old):
            size=len(rec["plans"])
            if np.argmax(arrays["base_logits"][ii[i],:size])!=np.argmax(f["base_logits"][i,:size]):raise ValueError("pilot legal argmax differs")
    return {"checked": len(ii),"max_abs_differences": drift,"changed_legal_decisions": 0}


def emit(records,z):
    out=[]
    for row,rec,logits in records:
        menu=rec["plans"];v=z[logits,:len(menu)].tolist();pick=v.index(max(v))
        out.append(dict(prediction(row,menu[pick]),pick=pick,logits=v))
    return out


def frozen_fallback(ev,previous):
    out=[]
    for row in ev["exposed_numeric"]:
        p=previous["exposed_numeric"][row["id"]];menu=request(row)["legal_plans"];i=p["pick"]
        if (p["plan"]!=menu[i] or i!=int(np.argmax(p["logits"])) or
                any(v!=p[k] for k,v in prediction(row,menu[i]).items())):raise ValueError("ineligible fallback changed")
        out.append(p)
    return out


def infer(folder,arrays,records,cohort,ev,prior):
    import torch
    # Separate from fitting: load final files, now expose evaluation features.
    h,base,s=[torch.from_numpy(arrays[k][1152:]).cuda() for k in ("hidden","base_logits","signs")]
    fallback=frozen_fallback(ev,prior);parts={"development":[],"exposed_context":[]};files={}
    for i,((co,_,row),rec) in enumerate(zip(cohort[1152:],records[1152:],strict=True)):
        parts["development" if co=="dev" else co].append((row,rec,i))
    for arm in ("broad_head",*ARMS):
        if arm=="broad_head":z=arrays["base_logits"][1152:]
        else:
            net=pointer(h.shape[1]).cuda().eval()
            with torch.no_grad(),np.load(folder/arm/"weights.npz",allow_pickle=False) as state:
                for k,p in net.named_parameters():p.copy_(torch.from_numpy(state[k.split(".")[0]]))
                bank=arrays["mentions"] if arm=="actual" else prototypes(records,arrays["mentions"])
                m=torch.from_numpy(bank[1152:]).cuda()
                z=torch.cat([net(h[i:i+128],m[i:i+128],base[i:i+128],s[i:i+128]).cpu() for i in range(0,len(h),128)]).numpy()
        if not np.isfinite(z).all():raise ValueError("nonfinite full scores")
        for co,pred in {**{co:emit(rows,z) for co,rows in parts.items()},"exposed_numeric":fallback}.items():
            key=f"predictions/{arm}/{co}.jsonl";write(folder/key,pred);files[key]=sha(folder/key)
    return files


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data-root","runs","out","pilot-audit"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--audit-sha",required=True);a=p.parse_args()
    if not os.environ.get("JOB_ID") or (a.out.exists() and any(a.out.iterdir())):raise ValueError("fresh allocation required")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from transformers import AutoTokenizer

    from frontend.fallback.propose import _load_causal
    if not torch.cuda.is_available():raise ValueError("allocated GPU required")
    t=time.perf_counter();torch.manual_seed(4);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision("highest")
    manifest=obj(Path(os.environ["RESEARCH_MANIFEST"]));a.out.mkdir(exist_ok=True,parents=True)
    folder=pilot_evidence(a.runs,a.pilot_audit,a.audit_sha);groups,ev,w,previous,cohort=inputs(a.data_root,a.runs)
    _,old=bind_heads(a.runs);directory=Path(manifest["models"]["baseline"]);versions={k:metadata.version(k) for k in ("torch","transformers")}
    if model_identity(directory)!=old["model"] or versions!=old["versions"]:raise ValueError("frozen model changed")
    tok=AutoTokenizer.from_pretrained(directory,local_files_only=True,fix_mistral_regex=True);tok.padding_side="left"
    if not tok.is_fast:raise ValueError("fast offsets required")
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    # Validate all serialized fields with the actual tokenizer before paying for the full forward.
    table={row["id"]:(split,cell,row) for split,cell,row in cohort}
    for old_rec in read(folder/"records.jsonl"):
        split,cell,row=table[old_rec["id"]]
        item=prepare(tok,{"id": "source","text": row["text"],"lang": row["lang"]})
        rec=binding_record(split,cell,row,item)
        if rec!=old_rec:raise ValueError("preflight source binding differs: "+row["id"]+" "+str([k for k in rec if old_rec.get(k)!=rec[k]]))
    print(json.dumps({"actual_tokenizer_preflight_matched": 288}),flush=True)
    model=_load_causal(directory,torch.bfloat16,"cuda",None,"eager").eval().requires_grad_(False)
    head=group_head(5120,rank=256).eval().requires_grad_(False);ck=torch.load(w,map_location="cpu",weights_only=True)
    if ck["adapter"] or sum(p.numel() for p in model.parameters())!=23572403200:raise ValueError("unexpected model")
    head.load_state_dict(ck["head"]);then=time.perf_counter()
    records,arrays,parity,forward=extract(model,tok,head,cohort,{**previous["dev"],**previous["exposed_context"]},expected_parity=1296)
    write(a.out/"records.jsonl",records);write(a.out/"parity.jsonl",parity);np.savez(a.out/"features.npz",**arrays)
    check=pilot_parity(folder,records,arrays);feature_seconds=time.perf_counter()-then
    print(json.dumps({"extracted": len(records),"reference_checked": len(parity),"pilot_source_check": check}),flush=True)
    del model,head;torch.cuda.empty_cache()
    schedule=order(groups["broad"]);stats={};times={}
    for arm in ARMS:
        then=time.perf_counter()
        stats[arm]=fit(arm,a.out/arm,{k:v[:1152] for k,v in arrays.items()},records[:1152],[r for _,_,r in cohort[:1152]],
                       groups["broad"],schedule,training_rows=1152)
        times[arm]=time.perf_counter()-then
    pred=infer(a.out,arrays,records,cohort,ev,previous)
    files={str(f.relative_to(a.out)):sha(f) for f in sorted(a.out.rglob("*")) if f.is_file()}
    result={"complete": True,"pilot": False,"policy": POLICY,"git_sha": manifest["git_sha"],"seed": 4,"pack": PACK,"base_weights": WEIGHTS,
                "prior_report": PRIOR,"pilot_report": sha(folder/"report.json"),"pilot_audit": a.audit_sha,"versions": versions,
                "runtime_sources": {k:sha(ROOT/k) for k in RUNTIME},"model_identity": hashlib.sha256(json.dumps(old["model"],sort_keys=True).encode()).hexdigest(),
                "train_rows": 1152,"eligible_eval_rows": 1296,"fallback_rows": 720,"steps": 288,"full_forward": forward,"pilot_replay": check,
                "frozen_plan_changes": 0,"frozen_max_drift": max(e["max_abs_difference"] for e in parity),"weights": stats,"fit_seconds": times,
                "reference_seconds": feature_seconds,"seconds": time.perf_counter()-t,"files": files,"prediction_files": pred,
                "peak_gpu_bytes": torch.cuda.max_memory_allocated(),"natural_holdout_opened": False,"new_confirmation_opened": False,"speaker_ratings": 0}
    write_json(a.out/"report.json",result);print(json.dumps({"complete": True,"decisions": 3*2016,"fit_steps": 288}),flush=True)


if __name__=="__main__":main()
