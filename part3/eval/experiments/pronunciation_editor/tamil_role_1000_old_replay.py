"""Confirm the new evaluation harness reproduces every earlier practical and editor text."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import expit

from dataset_generation.data.retrieval_research.supervision import read
from frontend.experiments.pronunciation_editor.tamil_reader_support import fit_support
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_context_features import load_both
from .tamil_context_report import FRESH, FRONT
from .tamil_reader_report import FROZEN_MODEL, bind, verdict
from .tamil_role_1000_encoder import choices
from .tamil_role_1000_packet import HEADS
from .tamil_role_1000_report import ARMS, rendered


def run(root):
    camp=root/"outputs/retrieval_research";runs=camp/"runs";diag=camp/"diagnostics"
    p=diag/"tamil_context_pack_v1";d=diag/"tamil_context_actual_v1";cm=diag/"tamil_reader_fit_v1/model.json"
    original=json.loads((d/"report.json").read_text());heads=d/"heads.json";observations=d/"whole_replies.jsonl"
    if sha(observations)!=original["files"]["whole_replies.jsonl"] or sha(p/"fresh.jsonl")!=FRESH or sha(heads)!=HEADS or sha(cm)!=FROZEN_MODEL:
        raise ValueError("an old artifact changed")
    _,index,x,_=load_both(runs/"tamil_context_probe_pilot_01",runs/"tamil_context_probe_full_01",p)
    trained=json.loads(heads.read_text())["mask"];logits=x[:,1].astype(np.float64)@np.array(trained["weights"])+trained["bias"]
    raw,agree=choices(logits,trained["empty_logit"]);words={-1:"ID",0:None,1:"Q"}
    scores={k:{"mask": words[raw[j]],"mask_agree": words[agree[j]],"quantity_probability": float(expit(logits[j]))} for k,j in index.items()}
    char=json.loads(cm.read_text());char["support"]=fit_support(root/"dataset_generation/data/pronunciation_editor/out/tamil_reader_roles_v1/train.jsonl",char["phrases"])
    texts,base,receipt=bind(runs/"tamil_practical_context_fresh_01",p/"fresh_sources.jsonl",FRONT)
    obs={r["id"]:r for r in read(observations) if r["cohort"]=="fresh"}
    mapping={"practical":"incumbent","char_agree":"char_agree","mask":"mask_posterior","mask_agree":"mask_agreement"}
    schema={"practical":0,"char_agree":0,"mask":0,"mask_agree":0};counts=Counter(schema);matches=Counter(schema)
    for r in read(p/"fresh.jsonl"):
        idx=r["id"];text=texts[idx]
        target={"digits": r["digits"],"role": r["role"],"bounds": r["span"]}
        for arm in ARMS:
            out=rendered(arm,text,base[idx],char,scores);old=obs[idx]["arms"][mapping[arm]]
            ok=verdict(text,out,target)[0]=="proved"
            if out["plain"]!=old["plain"] or ok!=old["all_integers"]:
                raise ValueError("policy or final verification differs from previous run")
            counts[arm]+=ok;matches[arm]+=1
    if dict(counts)!={"practical":60,"char_agree":66,"mask":90,"mask_agree":83} or set(matches.values())!={96}:
        raise ValueError("incomplete old bank")
    result={"practical_job": receipt["job_id"],"feature_job": original["feature_job"],"whole_text_matches": dict(matches),
                "verified": dict(counts),"old_whole_replies_sha": sha(observations),"old_report_sha": sha(d/"report.json")}
    write_json(diag/"tamil_role_1000_v1/old_policy_replay.json",result);return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",required=True,type=Path)
    print(run(p.parse_args().root.resolve()))
