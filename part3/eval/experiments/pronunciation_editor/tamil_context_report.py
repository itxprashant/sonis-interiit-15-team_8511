"""Fit matched Tamil context heads and audit their source and final whole-reply decisions."""
from __future__ import annotations

import argparse
import json
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.experiments.pronunciation_editor.tamil_context_encoder import KINDS
from frontend.experiments.pronunciation_editor.tamil_full_frontend import fingerprint
from frontend.experiments.pronunciation_editor.tamil_reader_support import fit_support
from frontend.experiments.pronunciation_editor.tamil_reader_union import (
    classify,
    render,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_context_features import load_both
from .tamil_context_packet import masked
from .tamil_policy_actual import NAT
from .tamil_reader_reach import calendar
from .tamil_reader_report import FROZEN_MODEL, ROLE_SOURCE, TARGETS, bind, verdict

LEDGER="00d9a9f0263093384dacd380790b8ee09a6e10f20abe8986305e202c100543d1"
FRESH="7408971878e7e9e59f6c6ca14af47a26c9495dcbe08ea6fb86b939208ec2532c"
FRONT="324c4b5f5b6aa345f2f099dc566cf7021e8e9b74bd11c6e6be11eb08358571a0"
CONTROL={"char_original":"subword","char_agree":"evidence_agreement","head_only":"head_only"}
ARMS=tuple(CONTROL)+tuple(k+"_"+s for k in KINDS for s in ("posterior","agreement"))


def fit_heads(feat,z,ledger):
    training=[r for r in ledger if r["group"]=="train"]
    ii=[z[r["context"]] for r in training];y=np.array([int(r["want"]=="Q") for r in training])
    if y.shape!=(512,) or y.sum()!=256:raise ValueError("unequal or incomplete training")
    zero=z[fingerprint("[MASK]")];scores={};params={}
    for j,k in enumerate(KINDS):
        x=feat[:,j].astype(np.float64)
        scaler=StandardScaler().fit(x[ii]);xtrain=scaler.transform(x[ii])
        model=LogisticRegression(C=1.,random_state=4,tol=1e-8,max_iter=3000)
        with warnings.catch_warnings():
            warnings.simplefilter("error",ConvergenceWarning);model.fit(xtrain,y)
        weight=model.coef_[0]/scaler.scale_;bias=float(model.intercept_[0]-scaler.mean_@weight)
        logits=x@weight+bias
        if np.max(np.abs(logits-model.decision_function(scaler.transform(x))))>1e-7:
            raise ValueError("portable score differs from trained head")
        params[k]={"weights": weight.tolist(),"bias": bias,"empty_logit": float(logits[zero]),"n_train": len(training),"unique_contexts": len(set(ii)),
                       "iterations": int(model.n_iter_[0]),"feature_kind": k}
        scores[k]=logits
    return params,scores


def decision(arm,raw,a,b,mm,z,scores):
    if arm in CONTROL:
        return classify(raw,{"a": a,"b": b},CONTROL[arm],mm)
    kind,gate=arm.split("_");row=z[fingerprint(masked(raw,a,b))];logits=scores[kind];current=float(logits[row])
    def choose(logit):
        prob=float(expit(logit));return ("Q" if prob>=.7 else "ID" if prob<=.3 else None),prob
    role,p=choose(current)
    if gate=="agreement" and role!=choose(current-float(logits[z[fingerprint("[MASK]")]]))[0]:
        role=None
    return role,p


def ct(c,want,got):
    c["n"]+=1;c[got or "abstained"]+=1
    if want=="abstain":c["unlicensed"]+=got is not None
    elif want in ("ID","Q"):
        c["correct"]+=got==want;c["wrong"]+=got is not None and got!=want


def standard(v):
    return {k:{a:dict(c) for a,c in vals.items()} for k,vals in v.items()}


def run(a):
    if (a.out.exists() or sha(a.pack/"ledger.jsonl")!=LEDGER or sha(a.pack/"fresh.jsonl")!=FRESH
            or sha(a.model)!=FROZEN_MODEL or sha(a.roles/"development.jsonl")!=TARGETS["development"]):
        raise ValueError("new results and exact frozen inputs required")
    meta,z,feat,drift=load_both(a.pilot,a.full,a.pack)
    ledger=read(a.pack/"ledger.jsonl")
    if set(z)!={r["context"] for r in ledger}|{fingerprint("[MASK]")}:
        raise ValueError("feature set differs from frozen context set")
    mm=json.loads(a.model.read_text());mm["support"]=fit_support(a.roles/"train.jsonl",mm["phrases"])
    params,scores=fit_heads(feat,z,ledger)
    source=defaultdict(lambda:defaultdict(Counter));source_rows=[];unique=set()
    for r in ledger:
        a0,b0=r["span"];raw=r["raw"];want=r["want"];group=r["group"]
        if masked(raw,a0,b0)!=r["masked"] or fingerprint(r["masked"])!=r["context"] or not r["offered"]:raise ValueError("invalid site")
        if group=="train":continue
        buckets=[group,group+":"+r["subset"]]
        if group in ("stress","neutral_control"):buckets+=[group+(":unlicensed" if want=="abstain" else ":positive")]
        if group=="fresh":buckets+=["fresh:head:"+r["head"]]
        if group=="natural" and calendar(raw,a0,b0):buckets+=["natural:year"]
        rec={}
        for arm in ARMS:
            got,_=decision(arm,raw,a0,b0,mm,z,scores);rec[arm]=got
            for k in buckets:ct(source[k][arm],want,got)
            if group=="fresh" and (r["context"],arm) not in unique:
                ct(source["fresh:distinct_contexts"][arm],want,got);unique.add((r["context"],arm))
        source_rows.append({"site": r["site"],"cohort": group,"want": want,"context": r["context"],"choices": rec})
    gold={r["id"]:r["targets"] for r in read(a.roles/"development.jsonl")}
    fresh={r["id"]:[{"role": r["role"],"digits": r["digits"],"bounds": r["span"]}] for r in read(a.pack/"fresh.jsonl")}
    split={r["id"]:r["subset"] for r in ledger if r["group"] in ("fresh","development")}
    actual=defaultdict(lambda:defaultdict(Counter));whole=[];bad=[];full_fresh=defaultdict(lambda:defaultdict(list))
    runmeta={}
    for cohort,run,sfile,pin,g in (
        ("development",a.role_run,a.roles/"sources.jsonl",ROLE_SOURCE,gold),
        ("natural",a.natural_run,a.natural_sources,NAT,{}),
        ("fresh",a.fresh_run,a.pack/"fresh_sources.jsonl",FRONT,fresh)):
        texts,base,rr=bind(run,sfile,pin);runmeta[cohort]={"job": rr["job_id"],"predictions": rr["predictions_sha256"]}
        for i,raw in texts.items():
            if cohort=="development" and i not in g:continue  # 24 out-of-scope guard replies not sent for MuRIL features
            target=g.get(i,[]);inc=base[i];ref=render(raw,inc,"money",mm);outrow={}
            for arm in ("incumbent","money")+ARMS:
                if arm=="incumbent":out={"plain": inc["plain"],"items": inc["items"],"decisions": []}
                elif arm=="money":out=ref
                else:
                    out=render(raw,inc,"date_licensed",mm,context_selector=lambda s,l,r:decision(arm,s,l,r,mm,z,scores))  # noqa: B023 - closure left as written (frozen study)
                c=Counter(replies=1,changed_vs_practical=int(out["plain"]!=inc["plain"]),changed_vs_money=int(out["plain"]!=ref["plain"]))
                sites=[];ints=[];c["edits"]=sum(d["status"]=="replaced" and d["offer"]=="integer" for d in out["decisions"])
                c["calendar_year_ID_edits"]=sum(d["status"]=="replaced" and d["role"]=="ID" and calendar(raw,*d["bounds"]) for d in out["decisions"])
                for t in target:
                    status,piece=verdict(raw,out,t);role=t["role"];c[role+":"+status]+=1
                    sites.append({"bounds": t["bounds"],"role": role,"status": status,"got": piece})
                    if role in ("Q","ID"):
                        ints.append(status=="proved")
                        if status=="opposite_role":bad.append({"id": i,"cohort": cohort,"arm": arm,"source": raw,"span": t["bounds"],"role": role,
                                                                   "digits": t["digits"],"got": piece})
                if ints:
                    c["all_integer_targets"]+=all(ints)
                    if cohort=="fresh":
                        k=fingerprint(masked(raw,*target[0]["bounds"]));full_fresh[arm][k].append(all(ints))
                for k in ([cohort,cohort+":"+split[i]] if cohort=="development" else [cohort]):
                    actual[k][arm].update(c)
                outrow[arm]={"plain": out["plain"],"all_integers": all(ints) if ints else None,"sites": sites}
            whole.append({"cohort": cohort,"id": i,"arms": outrow})
    if any(len(v)!=24 or any(len(x)!=4 for x in v.values()) for v in full_fresh.values()):
        raise ValueError("fresh whole-reply matrix incomplete")
    for arm,v in full_fresh.items():
        actual["fresh"][arm]["four_of_four_contexts"]=sum(all(vals) for vals in v.values())
    a.out.mkdir(parents=True);write_json(a.out/"heads.json",params)
    for name,records in (("source_choices",source_rows),("whole_replies",whole),("opposite_role",bad)):write(a.out/(name+".jsonl"),records)
    report={"public_model": meta["model_sha"],"feature_sha": meta["features_sha"],"feature_job": meta["job"],"pilot_drift": drift,
                "practical": runmeta,"model_sha": sha(a.out/"heads.json"),"source_counts": standard(source),"actual_counts": standard(actual),
                "files": {k:sha(a.out/k) for k in ("heads.json","source_choices.jsonl","whole_replies.jsonl","opposite_role.jsonl")},
                "fresh_counts": {"sites": 96,"contexts": 24,"lexical_heads": 8},"no_original_natural_holdout": True,"listener_ratings": 0}
    write_json(a.out/"report.json",report);return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("pilot","full","pack","model","roles","role-run","natural-run","natural-sources","fresh-run","out"):
        p.add_argument("--"+k,type=Path,required=True)
    rr=run(p.parse_args())
    for k in ("fresh","development","natural"):
        print(k,{a:(v.get("all_integer_targets"),v.get("changed_vs_money"),v.get("calendar_year_ID_edits")) for a,v in rr["actual_counts"][k].items()})
