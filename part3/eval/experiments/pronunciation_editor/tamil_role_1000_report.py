"""Blind, paired comparison of frozen editors on all 1,000 new complete Tamil sentences."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.common.reading.verbalisers import tamil as ta
from frontend.experiments.pronunciation_editor.tamil_full_frontend import fingerprint
from frontend.experiments.pronunciation_editor.tamil_reader_support import fit_support
from frontend.experiments.pronunciation_editor.tamil_reader_union import (
    classify,
    render,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.rng import rng_for

from .tamil_calendar_result import role_status
from .tamil_case_registry import register
from .tamil_context_packet import masked
from .tamil_reader_report import FROZEN_MODEL, bind, verdict
from .tamil_role_1000_encoder import WEIGHTS, WINDOWS
from .tamil_role_1000_packet import GOLD, HEADS, MONEY_NATIVE_SCALE, SOURCE

ARMS=("practical","char_agree","mask","mask_agree")
SECTIONS=("single_id","single_q","dual","keep","year","money")
RUN="tamil_role_thousand_practical_01"


def paired(rows, left, right, scope):
    rows=[r for r in rows if scope=="all" or (scope=="explicit" and r["section"] in SECTIONS[:3]) or r["section"]==scope]
    domain=defaultdict(lambda:[0,0]);fixed=lost=0
    for r in rows:
        x,y=(r["arms"][k]["pass"] for k in (left,right))
        fixed+=x and not y;lost+=y and not x
        domain[r["domain"]][0]+=int(x)-int(y);domain[r["domain"]][1]+=1
    if len(domain)!=25:raise ValueError("not all domains in paired sample")
    groups=sorted(domain);rng=rng_for("tamil_1000_domain_interval",scope)
    draws=[]
    for _ in range(5000):
        sample=rng.choices(groups,k=len(groups))
        draws.append(sum(domain[k][0] for k in sample)/sum(domain[k][1] for k in sample))
    return {"n": len(rows),"fixed": int(fixed),"regressed": int(lost),"percentage_point_difference": 100*(fixed-lost)/len(rows),
                "domain_paired_bootstrap_95_pp": (100*np.percentile(draws,[2.5,97.5])).tolist(),
                "by_domain": dict(sorted(domain.items()))}


def selector(arm,raw,a,b,char,scores):
    if arm=="char_agree":return classify(raw,{"a": a,"b": b},"evidence_agreement",char)
    pred=scores[fingerprint(masked(raw,a,b))]
    return pred[arm],pred["quantity_probability"]


def rendered(arm, text, baseline, char, scores):
    if arm=="practical":
        return {"plain": baseline["plain"],"items": baseline["items"],"decisions": []}
    if arm=="char_agree":
        return render(text,baseline,"date_licensed",char)
    if arm not in ("mask","mask_agree"):
        raise ValueError("unpublished policy")
    return render(text,baseline,"date_licensed",char,context_selector=lambda s,l,h:selector(arm,s,l,h,char,scores))


def run(root):
    camp=root/"outputs/retrieval_research";diag=camp/"diagnostics"
    data=diag/"tamil_role_1000_v1";features=diag/"tamil_role_1000_features_v1";dest=diag/"tamil_role_1000_results_v1"
    old=diag/"tamil_context_actual_v1";cm=diag/"tamil_reader_fit_v1/model.json"
    obj=lambda p:json.loads(p.read_text())
    freeze=obj(data/"freeze.json");enc=obj(features/"report.json")
    if (sha(cm)!=FROZEN_MODEL or sha(old/"heads.json")!=HEADS or sha(data/"sentences.jsonl")!=GOLD or
        freeze["window_sha"]!=sha(data/"windows.jsonl") or freeze["source_sha"]!=SOURCE or
        enc["head_sha"]!=HEADS or enc["fresh_windows_sha"]!=freeze["window_sha"] or enc["fresh_windows_sha"]!=WINDOWS or
        enc["encoder_sha"]!=WEIGHTS or enc["old_contexts"]!=451 or enc["old_posterior_mismatches"]!=0 or
        enc["old_agreement_mismatches"]!=0 or enc["training_updates"]!=0 or enc["predictions_sha"]!=sha(features/"predictions.jsonl")):
        raise ValueError("frozen predictions or dataset differ")
    scores={r["id"]:r for r in read(features/"predictions.jsonl")}
    if len(scores)!=963 or set(scores)!={r["id"] for r in read(data/"windows.jsonl")}:
        raise ValueError("missing contextual predictions")
    neutral=obj(old/"heads.json")["mask"]["empty_logit"]
    def th(logit):
        p=expit(logit);return "Q" if p>=.7 else "ID" if p<=.3 else None
    for pred in scores.values():
        post=th(pred["logit"]);guarded=post if th(pred["logit"]-neutral)==post else None
        if pred["mask"]!=post or pred["mask_agree"]!=guarded or abs(pred["quantity_probability"]-expit(pred["logit"]))>1e-12:
            raise ValueError("published score thresholds do not replay")
    char=obj(cm);roles=root/"dataset_generation/data/pronunciation_editor/out/tamil_reader_roles_v1"
    char["support"]=fit_support(roles/"train.jsonl",char["phrases"])
    raw,base,receipt=bind(camp/"runs"/RUN,data/"sources.jsonl",SOURCE)
    past=obj(camp/"runs/tamil_practical_context_fresh_01/out/report.json")
    if receipt["model_files"]!=past["model_files"] or receipt["n"]!=1000 or list(base)!=list(raw):
        raise ValueError("practical checkpoint or evaluation cohort differs")
    gold=read(data/"sentences.jsonl")
    if [r["id"] for r in gold]!=list(raw):raise ValueError("gold order differs from blinded practical run")
    agg=defaultdict(lambda:defaultdict(Counter));observed=[];affected=defaultdict(dict);pair_bank=defaultdict(list)
    for g in gold:
        idx=g["id"];text=raw[idx];b=base[idx];section=g["section"];targets=g["targets"]
        if text!=g["text"] or any(text[t["bounds"][0]:t["bounds"][1]]!=t["written"] for t in targets):
            raise ValueError("target offsets no longer match")
        record={k:g[k] for k in ("id","section","domain","frame","language_style","matched_pair","text","targets")}
        record["arms"]={}
        scopes=["all",section,"style:"+g["language_style"],"domain:"+g["domain"]]
        if section in SECTIONS[:3]:
            scopes+=["explicit","explicit:"+g["language_style"]]
        if section=="keep":scopes+=["keep:"+g["frame"].rsplit("_",1)[0]]
        if section.startswith("single_"):scopes+=[section+(":leading_zero" if targets[0]["digits"].startswith("0") else ":no_leading_zero")]
        for arm in ARMS:
            out=rendered(arm,text,b,char,scores)
            changed=out["plain"]!=b["plain"];checks=[];counts=Counter(n=1,changed_vs_practical=int(changed))
            for t in targets:
                role=t["role"];a,h=t["bounds"]
                choice=selector(arm,text,a,h,char,scores)[0] if arm!="practical" and role!="MONEY" else None
                if role=="KEEP":
                    status="kept" if not changed else "changed";got=None;ok=not changed
                    if arm!="practical":counts["unsupported_source_choice"]+=choice is not None
                elif role=="YEAR":
                    status,got=role_status(text,out,dict(t,role="year"));ok=status=="proved"
                else:
                    spec=dict(t,scale=MONEY_NATIVE_SCALE[t["scale"]]) if role=="MONEY" else t
                    status,got=verdict(text,out,spec);ok=status=="proved"
                if role in ("ID","Q") and arm!="practical":
                    counts["source:"+("abstain" if choice is None else "right" if role==choice else "wrong")]+=1
                checks.append({"role": role,"status": status,"got": got,"acceptable": ok,"source_choice": choice})
                counts[role+":"+status]+=1
                if status=="opposite_role":
                    want=ta.digits(t["digits"]) if role=="ID" else ta.cardinal(int(t["digits"]))
                    affected[text,got,want][f"fresh1000:{arm}:{idx}:{a}"]=role
            passed=all(t["acceptable"] for t in checks)
            if not passed:
                opp=any(t["status"]=="opposite_role" for t in checks)
                unresolved=any(t["status"] in ("unverified","unresolved_alignment") for t in checks)
                counts["opposite_in_failed_sentence"]+=opp
                counts["unverified_in_failed_sentence"]+=unresolved
                counts["unverified_only_sentence"]+=unresolved and not opp and section!="keep"
            counts["pass"]+=passed
            counts["actual_integer_edits"]+=sum(d["offer"]=="integer" and d["status"]=="replaced" for d in out["decisions"])
            record["arms"][arm]=dict(plain=out["plain"],**{"pass":passed},checks=checks,
                                     changed_vs_practical=changed)
            for s in scopes:agg[s][arm].update(counts)
        if g["matched_pair"]:pair_bank[g["matched_pair"]].append(record)
        observed.append(record)
    if len(pair_bank)!=300 or any(len(pair)!=2 for pair in pair_bank.values()):raise ValueError("matched-pair coverage failure")
    if not all(agg["all"][a]["n"]==1000 and agg["explicit"][a]["n"]==700 for a in ARMS):
        raise ValueError("dropped evaluation rows")
    if agg["keep"]["practical"]["pass"]!=200:raise ValueError("invalid incumbent neutrality control")
    contrast={a+"-vs-"+b:{s:paired(observed,a,b,s) for s in ("all","explicit","keep")}
              for a,b in (("mask","practical"),("char_agree","practical"),("mask","char_agree"),("mask_agree","mask"))}
    pair_scores={a:sum(all(r["arms"][a]["pass"] for r in pairs) for pairs in pair_bank.values()) for a in ARMS}
    dest.mkdir(exist_ok=True,parents=True)
    write(dest/"sentences_scored.jsonl",observed)
    with (dest/"comparison.csv").open("w",newline="",encoding="utf8") as file:
        cols=["id","domain","section","language_style","text","expected_facts"]+[a+s for a in ARMS for s in ("_pass","_text","_checks")]
        w=csv.DictWriter(file,fieldnames=cols,lineterminator="\n");w.writeheader()
        for r in observed:
            entry={k:r[k] for k in cols[:5]};entry["expected_facts"]=json.dumps(r["targets"],ensure_ascii=False)
            for a in ARMS:
                z=r["arms"][a];entry[a+"_pass"]=int(z["pass"]);entry[a+"_text"]=z["plain"]
                entry[a+"_checks"]=json.dumps(z["checks"],ensure_ascii=False)
            w.writerow(entry)
    summary={s:{a:dict(c) for a,c in a0.items()} for s,a0 in agg.items()}
    files={f:sha(dest/f) for f in ("sentences_scored.jsonl","comparison.csv")}
    report={"gold_sha": GOLD,"source_sha": SOURCE,"encoder_sha": WEIGHTS,"heads_sha": HEADS,"character_sha": FROZEN_MODEL,
                "feature_predictions_sha": enc["predictions_sha"],"gpu_job": receipt["job_id"],"gpu_predictions_sha": receipt["predictions_sha256"],
                "gpu_git": receipt["git_sha"],"freeze": freeze,"encoder_receipt": enc,"counts": summary,"paired": contrast,
                "both_pass_on_same_digits_out_of_300": pair_scores,"files": files,"listener_ratings": 0}
    write_json(dest/"report.json",report)
    register(camp,root/"docs/wrong_cases.md",dest/"case_map.json",affected,{"report": sha(dest/"report.json")},
             title="Tamil 1,000-sentence frozen comparison",date="2026-11-19")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",required=True,type=Path)
    r=run(p.parse_args().root.resolve())
    for s in ("all","explicit",*SECTIONS):
        print(s,{a:(z.get("pass",0),z["n"]) for a,z in r["counts"][s].items()})
