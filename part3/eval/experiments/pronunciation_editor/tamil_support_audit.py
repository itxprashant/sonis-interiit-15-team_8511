"""Compare conditional commitments and assess token support on an external Tamil treebank."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.experiments.pronunciation_editor.tamil_reader_support import token
from frontend.experiments.pronunciation_editor.tamil_reader_union import (
    classify,
    proposals,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_reader_report import FROZEN_MODEL, TARGETS

STRESS="8fde3b47982c5a7f5b636a8d8f6a463716edc7937cb96a957d835a59a3f96c9e"
UD="39b9bfbe31027ddf27e323f2ef7bc07c73426d4cffa74479a43d99d06be1acb2"


def analyze(roles, stress, ud, model,support,out):
    if (out.exists() or sha(roles)!=TARGETS["development"] or sha(stress)!=STRESS or sha(ud)!=UD
            or sha(model)!=FROZEN_MODEL):
        raise ValueError("pinned data, fixed selector and fresh output required")
    m=json.loads(model.read_text());sup=json.loads(support.read_text());m["support"]=sup
    from frontend.experiments.pronunciation_editor.tamil_reader_support import (
        fit_support,
    )
    if fit_support(roles.parent/"train.jsonl",m["phrases"])!=sup:
        raise ValueError("support bank is not the original training-only fit")
    counts=defaultdict(lambda:defaultdict(Counter));decisions=[]
    def step(text,uid,targets,bucket):
        offers={(p["a"],p["b"]):p for p in proposals(text) if p["type"]=="integer"}
        for name in ("fixed","subword","head_only","supported"):
            for span,want in targets:
                p=offers.get(tuple(span))
                got,_=classify(text,p,name,m) if p else (None,None)
                state=("abstained" if got is None else "unlicensed" if want=="abstain" else "correct" if got==want else "wrong")
                counts[name][bucket][state]+=1;counts[name][bucket]["n"]+=1
                decisions.append({"id": uid,"arm": name,"bucket": bucket,"bounds": span,"target": want,"decision": got,"state": state})
    for r in read(roles):
        step(r["text"],r["id"],[(t["bounds"],t["role"]) for t in r["targets"] if t["role"] in ("ID","Q")],"exposed:"+r["stratum"])
    for r in read(stress):
        step(r["text"],r["id"],[(r["span"],r["want"])],"fresh:"+r["family"])
    heads={h:y for y,hh in sup["heads"].items() for h in hh}
    observed=Counter()
    for line in ud.read_text().splitlines():
        f=line.split("\t")
        if len(f)!=10 or not f[0].isdigit() or f[3] not in ("NOUN","PROPN"):continue
        observed[f[1],f[2]]+=1
    ud_counts=defaultdict(Counter);unmatched=Counter()
    for (form,lemma),n in observed.items():
        pred=token(form,sup);want=heads.get(lemma)
        bucket="known_head_lemma" if want else "other_lemma"
        state="rejected" if pred is None else "same_head_role" if pred==want else "other_acceptance"
        for key,mult in (("type",1),("token",n)):
            c=ud_counts[bucket+":"+key];c["n"]+=mult;c[state]+=mult
        if pred and not want:unmatched[lemma]+=n
    out.mkdir(parents=True);write(out/"decisions.jsonl",decisions)
    summary={"exposed_is_post_hoc": True,"fresh_stress": STRESS,"authored_counts": counts,"train_model": FROZEN_MODEL,
                 "support_sha": sha(support),"source_decisions": sha(out/"decisions.jsonl"),"ud_train_sha": UD,"ud": ud_counts,
                 "ud_distinct_other_accepted_lemmas": len(unmatched),"called_native_speech_accuracy": False}
    write_json(out/"report.json",summary);return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("roles","stress","ud","model","support","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();r=analyze(a.roles,a.stress,a.ud,a.model,a.support,a.out)
    for arm,v in r["authored_counts"].items():
        print(arm,{b:[c[k] for k in ("correct","wrong","unlicensed","abstained")] for b,c in v.items()})
    print(r["ud"])
