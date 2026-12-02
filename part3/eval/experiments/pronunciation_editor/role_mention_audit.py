"""CPU replay of the source-mention pilot. Never score a fitted development row."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import tarfile
from pathlib import Path

import numpy as np

from dataset_generation.data.retrieval_research.supervision import read
from frontend.editor.group_program import descriptors
from frontend.experiments.pronunciation_editor.program_choice import request
from frontend.experiments.pronunciation_editor.role_mention_pilot import (
    ARMS,
    BASE,
    DECISIONS,
    PRIOR,
    RUNTIME,
    WEIGHTS,
    artifacts,
    flatten,
    order,
)
from frontend.experiments.pronunciation_editor.role_mentions import (
    OPS,
    POLICY,
    locate,
    select,
    token_binding,
)
from frontend.experiments.pronunciation_editor.role_study import (
    PACK,
    bind_heads,
    load_inputs,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .role_component_replay import head_shapes, weights_only_f32


def obj(path):return json.loads(path.read_text())


def require(condition,message):
    if not condition:raise ValueError(message)


def audit(run,data):
    out=run/"out";r=obj(out/"report.json");manifest=obj(run/"manifest.json");ex=obj(run/"execution.json")
    require(ex["snapshot_verified"] and ex["exit_status"]==0 and ex["seed"]==manifest["seed"]==r["seed"]==4
            and ex["git_sha"]==manifest["git_sha"]==r["git_sha"]
            and ex["archive_sha256"]==manifest["code_archive_sha256"]==sha(run/"code.tar"),"archive/execution")
    require(r["pilot"] and r["complete"] and r["policy"]==POLICY and r["fit_rows"]==r["frozen_development_rows"]==144
            and r["changed_frozen_decisions"]==r["speaker_ratings"]==0 and r["fitted_development_scored"] is r["natural_holdout_opened"] is False
            and (r["pack"],r["base_weights"],r["prior_report"],r["prior_predictions"])==(PACK,WEIGHTS,PRIOR,DECISIONS)
            and set(r["arms"])==set(ARMS),"pilot contract")
    require(r["full_forward"]["canonical_hidden_and_logits_identical"] and r["full_forward"]["rows"]==8
            and r["full_forward"]["maximum_logit_difference"]<=1e-5,"underlying model replay")
    require(set(RUNTIME)==set(r["runtime_sources"]),"runtime sources")
    with tarfile.open(run/"code.tar") as tar:
        for f in RUNTIME:require(hashlib.sha256(tar.extractfile(f).read()).hexdigest()==r["runtime_sources"][f],"source changed: "+f)
    inventory={"records.jsonl","features.npz","parity.jsonl"}|{f"{a}/{f}" for a in ARMS for f in ("trajectory.json","weights.npz")}
    require(set(r["files"])==inventory and all(sha(out/k)==v for k,v in r["files"].items()),"artifact inventory")
    runs=run.parent;w,previous=artifacts(runs);prior=obj(runs/BASE/"out/independent_role_audit_v1.json")
    require(prior["all_checks_pass"] and prior["report_sha256"]==PRIOR and r["versions"]==bind_heads(runs)[1]["versions"],"historical evidence")
    weights=weights_only_f32(w,WEIGHTS);require(not weights["adapter"],"pure broad head required")
    w=weights["head"];head_shapes(w);groups=select(load_inputs(data,False)[0]);rows=flatten(groups)
    rec=read(out/"records.jsonl");parity=read(out/"parity.jsonl")
    require(len(rec)==len(rows)==288 and len(parity)==144,"incomplete inputs")
    with np.load(out/"features.npz",allow_pickle=False) as f:values={k:f[k] for k in f}
    shapes={"hidden": (288,5120),"mentions": (288,2,5120),"index_logits": (288,10),"base_logits": (288,10),"signs": (288,10)}
    require(set(values)==set(shapes) and all(v.shape==shapes[k] and v.dtype==np.float32 and np.isfinite(v).all()
            for k,v in values.items()),"feature shapes and values")
    h,m,v,z,s=(values[k] for k in ("hidden","mentions","index_logits","base_logits","signs"))
    d=[];worst=0.;langs={}
    for i,(a,(split,cell,row)) in enumerate(zip(rec,rows,strict=True)):
        src={"lang": row["lang"],"text": row["text"],"id": "source"};menu=request(src)["legal_plans"]
        spans=locate(src["text"],src["lang"]);positions=[int(span!=min(spans)) for span in spans]
        require((a["split"],a["cell"],a["id"],a["lang"],a["plans"],a["spans"],a["positions"])
                ==(split,cell,row["id"],row["lang"],menu,[list(t) for t in spans],positions),"source mismatch")
        require(token_binding(src["text"],src["lang"],a)==a["mention_indices"] and np.any(m[i,0]!=m[i,1]),"token alignment")
        ops=[p["operation"] for p in menu]
        require(s[i].tolist()==[(x==OPS[0])-(x==OPS[1]) for x in ops]+[0]*(10-len(menu)),"score orientation")
        d.append(descriptors(src,menu)+[[0.]*11]*(10-len(menu)))
        if split=="dev":
            old=previous[row["id"]];pick=int(np.argmax(z[i,:len(menu)]))
            drift=max(abs(float(a)-b) for a,b in zip(z[i,:len(menu)],old["logits"],strict=True))
            require(parity[i-144]=={"id": row["id"],"pick": pick,"max_abs_difference": drift}
                    and old["pick"]==pick and old["plan"]==menu[pick] and drift<=.001,"frozen decision replay")
            worst=max(worst,drift);langs[row["lang"]]=langs.get(row["lang"],0)+1
    require(langs=={"ta":48,"en":48,"hi":48} and worst==r["max_abs_logit_drift"],"frozen reference totals")
    weights=(h@w["down.weight"].T)@w["up.weight"].T+w["bias"]
    base=v+(np.array(d,dtype=np.float32)*weights[:,None,:]).sum(-1)
    rebuilt=float(np.abs(base-z).max());require(rebuilt<=.001,"independent NumPy broad-head scores")
    schedule=[groups["broad"][i]["id"] for i in order(groups["broad"])];probe=[0,143];changes={}
    for arm in ARMS:
        arm_stats=r["arms"][arm];hist=obj(out/arm/"trajectory.json")
        require(arm_stats["parameters"]==327680 and arm_stats["steps"]==len(hist)==36 and arm_stats["zero_initial_scores_equal"]
                and arm_stats["checkpoint_reload_exact"] and arm_stats["reload_indices"]==probe
                and [e["cell"] for e in hist]==schedule and [e["step"] for e in hist]==list(range(1,37)),"exposure and initialization")
        require(all(math.isfinite(e["ce"]) and e["ce"]>=0 and math.isfinite(e["preclip_norm"]) for e in hist)
                and hist[0]["gradients"]["key.weight"]==0 and hist[0]["gradients"]["query.weight"]>0
                and any(e["gradients"]["key.weight"]>0 for e in hist[1:]),"learned progression")
        with np.load(out/arm/"weights.npz",allow_pickle=False) as f:q,k=f["query"],f["key"]
        require(q.shape==k.shape==(32,5120) and all(np.isfinite(a).all() and np.any(a) for a in (q,k)),"weights")
        mp=m[probe].copy()
        if arm=="prototype":
            for i,j in enumerate(probe):
                for role in range(2):
                    ix=[u for u,a in enumerate(rec[:144]) if a["lang"]==rec[j]["lang"] and a["positions"][role]==rec[j]["positions"][role]]
                    require(len(ix)==24,"training mean exposure");mp[i,role]=np.mean(m[ix,role],axis=0,dtype=np.float32)
        u=((h[probe]@q.T)[:,None,:]*(mp@k.T)).sum(-1)/np.float32(math.sqrt(32))
        pred=z[probe]+((u[:,0]-u[:,1])*.5)[:,None]*s[probe]
        epsilon=float(np.max(np.abs(pred-np.asarray(arm_stats["probe_logits"]))))
        require(epsilon<=.001,"reconstructed trained pointer differs")
        changes[arm]={"steps": len(hist),"train_probe_max_drift": epsilon,"train_probe_rows": len(probe)}
    return {"all_checks_pass": True,"policy": POLICY,"job_id": ex["job_id"],"git_sha": ex["git_sha"],"report_sha256": sha(out/"report.json"),
                "source_bindings": len(rec)*2,"frozen_development_decisions": len(parity),"dev_rows_by_language": langs,
                "frozen_plans_changed": 0,"frozen_max_logit_drift": worst,"broad_head_numpy_max_drift": rebuilt,
                "arms": changes,"fitted_development_scored": False,"natural_holdout_opened": False,"speaker_ratings": 0}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("run","data-root","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();receipt=audit(a.run,a.data_root)
    if a.out.exists():require(obj(a.out)==receipt,"existing audit differs")
    else:write_json(a.out,receipt)
    print(json.dumps(receipt,sort_keys=True))


if __name__=="__main__":main()
