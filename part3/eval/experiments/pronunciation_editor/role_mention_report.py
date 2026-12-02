"""Independently reconstruct every trained Tamil pointer decision and factual reading."""
from __future__ import annotations

import argparse
import hashlib
import math
import tarfile
from pathlib import Path

import numpy as np

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.editor.facts import realize
from frontend.editor.group_program import descriptors
from frontend.experiments.pronunciation_editor.program_choice import request
from frontend.experiments.pronunciation_editor.role_mention_full import (
    POLICY,
    RUNTIME,
    inputs,
    pilot_evidence,
)
from frontend.experiments.pronunciation_editor.role_mention_pilot import (
    ARMS,
    BASE,
    PRIOR,
    WEIGHTS,
    order,
)
from frontend.experiments.pronunciation_editor.role_mentions import (
    OPS,
    locate,
    token_binding,
)
from frontend.experiments.pronunciation_editor.role_study import PACK
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .report import prediction
from .role_component_replay import weights_only_f32
from .role_mention_audit import obj, require
from .role_report import contrast, summarize


def admission(scores,contrasts,guard_exact):
    actual=scores["actual"];base=scores["broad_head"];t=actual["development"]["lang:ta"]
    return {"two_positive_tamil_family_intervals": all(contrasts[k]["ta"]["ci95"][0]>0 for k in ("actual-broad_head","actual-prototype")),
                "gained_tamil_identifiers": t["by_role"]["DIGITS"]["correct"]>69,
                "preserved_tamil_quantities": t["by_role"]["QUANTITY"]["correct"]>=86,
                "preserved_english_hindi": all(actual["development"]["lang:"+l]["correct"]>=base["development"]["lang:"+l]["correct"] for l in ("en","hi")),
                "preserved_older_tamil": actual["exposed_context"]["ta"]["correct"]>=base["exposed_context"]["ta"]["correct"],
                "all_numerical_guard_decisions_preserved": guard_exact}


def slice_counts(rows,pp):
    return {lang:{"n": len(sel),"correct": sum(p["complete_edit"] for row,p in sel),
                 "by_role": {op:{"n": len(ys),"correct": sum(y["complete_edit"] for y in ys)}
                          for op in sorted({row["target_operation"] for row,p in sel})
                          if (ys:=[p for row,p in sel if row["target_operation"]==op])}}
            for lang in ("all","en","hi","ta") if (sel:=[(row,p) for row,p in zip(rows,pp,strict=True) if lang=="all" or row["lang"]==lang])}


def audit(run,data,pilot_audit):
    folder=run/"out";r=obj(folder/"report.json");ex=obj(run/"execution.json");man=obj(run/"manifest.json")
    require(r["policy"]==POLICY and r["complete"] and not r["pilot"] and r["prior_report"]==PRIOR and r["base_weights"]==WEIGHTS
            and r["pack"]==PACK and r["git_sha"]==ex["git_sha"]==man["git_sha"] and ex["exit_status"]==0 and ex["snapshot_verified"]
            and ex["archive_sha256"]==man["code_archive_sha256"]==sha(run/"code.tar") and r["seed"]==ex["seed"]==man["seed"]==4
            and r["pilot_audit"]==sha(pilot_audit) and not r["natural_holdout_opened"] and not r["new_confirmation_opened"]
            and r["speaker_ratings"]==0 and r["steps"]==288,"full-run provenance")
    keys={f"predictions/{a}/{co}.jsonl" for a in ("broad_head",*ARMS) for co in ("development","exposed_context","exposed_numeric")}
    require(set(r["prediction_files"])==keys and set(r["files"])==keys|{"features.npz","records.jsonl","parity.jsonl"}|{
            a+"/"+f for a in ARMS for f in ("weights.npz","trajectory.json")} and all(sha(folder/k)==v for k,v in r["files"].items()),"complete files")
    with tarfile.open(run/"code.tar") as tar:
        require(set(r["runtime_sources"])==set(RUNTIME) and all(hashlib.sha256(tar.extractfile(k).read()).hexdigest()==v
                for k,v in r["runtime_sources"].items()),"runtime code")
    pilot=pilot_evidence(run.parent,pilot_audit,r["pilot_audit"])
    require(sha(pilot/"report.json")==r["pilot_report"],"pilot binding")
    groups,ev,w,prev,cohort=inputs(data,run.parent);ck=weights_only_f32(w,WEIGHTS)["head"];records=read(folder/"records.jsonl")
    with np.load(folder/"features.npz",allow_pickle=False) as f:arrays={k:f[k] for k in f}
    h,m,v,z,s=[arrays[k] for k in ("hidden","mentions","index_logits","base_logits","signs")]
    require(len(records)==len(cohort)==2448 and h.shape==(2448,5120) and m.shape==(2448,2,5120)
            and v.shape==z.shape==s.shape==(2448,10) and all(x.dtype==np.float32 and np.isfinite(x).all() for x in arrays.values()),"feature arrays")
    desc=[];buckets={};old_rows=read(pilot/"records.jsonl");idmap={a["id"]:i for i,a in enumerate(records)}
    ii=[idmap[a["id"]] for a in old_rows];require([records[i] for i in ii]==old_rows,"pilot source parity")
    with np.load(pilot/"features.npz",allow_pickle=False) as f:
        for k in arrays:
            e=float(np.max(np.abs(arrays[k][ii]-f[k])));require(e<= (.001 if k=="base_logits" else 0) and
                e==r["pilot_replay"]["max_abs_differences"][k],"pilot feature parity: "+k)
    saved_parity=read(folder/"parity.jsonl");require(len(saved_parity)==1296,"frozen parity count")
    for i,(a,(co,cell,row)) in enumerate(zip(records,cohort,strict=True)):
        src={"id": "source","lang": row["lang"],"text": row["text"]};menu=request(src)["legal_plans"];sp=locate(src["text"],src["lang"])
        require((a["id"],a["cell"],a["split"],a["lang"],a["plans"],a["spans"],a["positions"])
                ==(row["id"],cell,co,row["lang"],menu,[list(z) for z in sp],[int(x!=min(sp)) for x in sp]),"source record")
        require(a["mention_indices"]==token_binding(row["text"],row["lang"],a),"source token binding")
        signs=[(x["operation"]==OPS[0])-(x["operation"]==OPS[1]) for x in menu]
        require(s[i].tolist()==signs+[0]*(10-len(menu)),"legal role correction")
        desc.append(descriptors(src,menu)+[[0.]*11]*(10-len(menu)))
        if co=="broad":
            for j in range(2):buckets.setdefault((a["lang"],j,a["positions"][j]),[]).append(i)
        else:
            p=prev[co][row["id"]];pick=int(np.argmax(z[i,:len(menu)]));diff=max(abs(float(x)-y) for x,y in zip(z[i,:len(menu)],p["logits"],strict=True))
            require(pick==p["pick"] and menu[pick]==p["plan"] and diff<=.001 and
                    saved_parity[i-1152]=={"id": row["id"],"pick": pick,"max_abs_difference": diff},"original head history")
    require(len(buckets)==12 and all(len(x)==192 for x in buckets.values()),"mean bucket exposure")
    true_w=(h@ck["down.weight"].T)@ck["up.weight"].T+ck["bias"];base=v+(np.asarray(desc,dtype=np.float32)*true_w[:,None,:]).sum(-1)
    base_drift=float(np.abs(base-z).max());require(base_drift<=.001,"underlying CPU score reconstruction")
    means={k:m[ix,k[1]].mean(0) for k,ix in buckets.items()}
    baseline_hash=obj(run.parent/BASE/"out/report.json")["prediction_files"]["predictions/broad_head/exposed_numeric.jsonl"]
    scores={};preds={};errors=[];proofs=[];drifts={};schedule=[groups["broad"][i]["id"] for i in order(groups["broad"])]
    for arm in ("broad_head",*ARMS):
        zz=z.copy()
        if arm in ARMS:
            history=obj(folder/arm/"trajectory.json");rr=r["weights"][arm]
            require(len(history)==rr["steps"]==288 and rr["parameters"]==327680 and rr["checkpoint_reload_exact"] and rr["zero_initial_scores_equal"]
                    and [e["cell"] for e in history]==schedule and all(math.isfinite(e["ce"]) for e in history)
                    and history[0]["gradients"]["query.weight"]>0 and any(e["gradients"]["key.weight"]>0 for e in history[1:]),"matched fitting")
            with np.load(folder/arm/"weights.npz",allow_pickle=False) as f:q,k=f["query"],f["key"]
            require(q.shape==k.shape==(32,5120) and np.isfinite(q).all() and np.isfinite(k).all(),"checkpoint")
            for at in range(0,len(records),128):
                t=slice(at,at+128)
                mp=m[t] if arm=="actual" else np.stack([[means[a["lang"],j,a["positions"][j]] for j in range(2)] for a in records[t]])
                u=((h[t]@q.T)[:,None,:]*(mp@k.T)).sum(-1)/np.float32(math.sqrt(32));zz[t]+=((u[:,0]-u[:,1])*.5)[:,None]*s[t]
            probe=rr["reload_indices"];require(probe==[0,1151] and np.max(np.abs(zz[probe]-rr["probe_logits"]))<=.001,"training reload")
        scores[arm]={};preds[arm]={};worst=0.
        for co,rows in ev.items():
            f=f"predictions/{arm}/{co}.jsonl";pp=read(folder/f);preds[arm][co]=pp
            if co=="exposed_numeric":require(sha(folder/f)==baseline_hash,"fallback changed a saved prediction")
            for row,p in zip(rows,pp,strict=True):
                i=idmap.get(row["id"]);menu=request(row)["legal_plans"];n=len(menu)
                if co=="exposed_numeric":legal=prev[co][row["id"]]["logits"]
                else:legal=zz[i,:n].tolist()
                require(len(p["logits"])==n and all(math.isfinite(y) for y in p["logits"]),"legal scores")
                drift=max(abs(x-y) for x,y in zip(legal,p["logits"],strict=True));worst=max(worst,drift)
                pick=int(np.argmax(legal));require(drift<=.001 and p["pick"]==pick==int(np.argmax(p["logits"])) and p["plan"]==menu[pick],"learned decision drift")
                truth=prediction(row,menu[pick]);require(all(p[k]==v for k,v in truth.items()),"executed reading")
                if not truth["complete_edit"]:
                    gold=[x for x in menu if x["operation"]==row["target_operation"] and x["fact"]==row["target_fact"]
                          and [x["start"],x["end"]]==row["target_span"]];require(gold,"legal target")
                    accepted={realize(row["text"],row["lang"],x,style=style) for x in gold for style in ("literal","expanded")}
                    record={"policy": arm,"cohort": co,"id": row["id"],"lang": row["lang"],"input": row["text"],"got": p["spoken"],"want": realize(row["text"],row["lang"],gold[0]),
                        "selected_operation": p["plan"]["operation"],"target_operation": row["target_operation"],"selected_fact": p["plan"]["fact"],
                        "target_fact": row["target_fact"],"selected_span": [p["plan"]["start"],p["plan"]["end"]],"target_span": row["target_span"]}
                    (proofs if p["spoken"] in accepted else errors).append(record)
            scores[arm][co]=summarize(groups["dev"],pp) if co=="development" else slice_counts(rows,pp)
        lead=[(x,p) for x,p in zip(ev["development"],preds[arm]["development"],strict=True)
              if x["lang"]=="ta" and x["target_fact"]["kind"]=="identifier" and x["target_fact"]["digits"].startswith("0")]
        scores[arm]["tamil_leading_zero"]={"n": len(lead),"correct": sum(y["complete_edit"] for _,y in lead)};drifts[arm]=worst
    contrasts={};paired={}
    for left,right in (("actual","broad_head"),("actual","prototype"),("prototype","broad_head")):
        key=left+"-"+right;contrasts[key]=contrast(groups["dev"],preds[left]["development"],preds[right]["development"])
        pairs=[(a["complete_edit"],b["complete_edit"]) for x,a,b in zip(ev["development"],preds[left]["development"],preds[right]["development"],strict=True) if x["lang"]=="ta"]
        paired[key]={"fixed": sum(a and not b for a,b in pairs),"regressed": sum(b and not a for a,b in pairs)}
    gates=admission(scores,contrasts,True)
    result={"all_checks_pass": True,"report_sha256": sha(folder/"report.json"),"job_id": ex["job_id"],"git_sha": ex["git_sha"],"seed": 4,
        "checked_decisions": 6048,"eligible_reference_rows": 1296,"source_bindings": 4896,"pilot_rows_reproduced": len(ii),"cpu_baseline_drift": base_drift,
        "cpu_logit_drifts": drifts,"scores": scores,"contrasts": contrasts,"paired_tamil": paired,"criteria": gates,
        "eligible_for_separate_confirmation": all(gates.values()),"natural_holdout_opened": False,"speaker_ratings": 0}
    return result,errors,proofs


def save(run,data,pilot_audit):
    r,errors,proofs=audit(run,data,pilot_audit);out=run/"out";d=out/"reading_review_v1"
    path=out/"independent_mention_full_v1.json"
    if path.exists():require(obj(path)==r,"prior full audit differs")
    else:write_json(path,r)
    write(d/"unverified.jsonl",errors);write(d/"proven_equivalent.jsonl",proofs)
    receipt={"audit_sha256": sha(path),"not_proven": len(errors),"additional_proven": len(proofs),
                 "unique_unverified": len({(x["input"],x["got"],x["want"]) for x in errors})}
    if (d/"receipt.json").exists():require(obj(d/"receipt.json")==receipt,"old reading receipt differs")
    else:write_json(d/"receipt.json",receipt)
    lines=["# Full source-mention comparison: "+r["job_id"],"",
           "Source-bound complete edit accuracy, one seed, six exposed construction families. No listening or natural held-out score.","",
           "| Frozen head + | Tamil /192 | ID /96 | Qty /96 | Leading-zero ID /60 | Hindi /192 | English /192 | Old Tamil /240 | Numeric /720 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm,ss in r["scores"].items():
        t=ss["development"]["lang:ta"];ro=t["by_role"]
        cells=[arm,t["correct"],ro["DIGITS"]["correct"],ro["QUANTITY"]["correct"],ss["tamil_leading_zero"]["correct"],
               ss["development"]["lang:hi"]["correct"],ss["development"]["lang:en"]["correct"],ss["exposed_context"]["ta"]["correct"],ss["exposed_numeric"]["all"]["correct"]]
        lines.append("| "+" | ".join(map(str,cells))+" |")
    lines+=["","| Tamil paired comparison | Fixed | Regressed | Family interval (percentage points) |","|---|---:|---:|---|"]
    for k,e in r["paired_tamil"].items():
        lo,hi=r["contrasts"][k]["ta"]["ci95"];lines.append(f"| {k} | {e['fixed']} | {e['regressed']} | {100*lo:+.2f} to {100*hi:+.2f} |")
    lines+=["","Predeclared eligibility for a separate confirmation: **"+str(r["eligible_for_separate_confirmation"])+"**.",
            "Additional exact permitted-reading proofs: "+str(len(proofs))+"; other program misses are in unverified.jsonl.",""]
    content="\n".join(lines);card=d/"results.md"
    if card.exists():require(card.read_text()==content,"existing reading card differs")
    else:card.write_text(content,encoding="utf-8")
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("run","data-root","pilot-audit"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();r=save(a.run,a.data_root,a.pilot_audit)
    for arm,ss in r["scores"].items():
        t=ss["development"]["lang:ta"];print(arm,t["correct"],t["by_role"],"old Tamil",ss["exposed_context"]["ta"]["correct"])
    print(r["paired_tamil"],r["criteria"])


if __name__=="__main__":main()
