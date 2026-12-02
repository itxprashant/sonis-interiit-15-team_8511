"""Train a shared lexical role scorer; compare actual windows with train-only mean windows."""
from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from dataset_generation.data.retrieval_research.supervision import write
from frontend.editor.facts import realize
from frontend.experiments.pronunciation_editor.program_choice import request
from frontend.experiments.pronunciation_editor.role_mentions import locate
from frontend.experiments.pronunciation_editor.role_study import PACK, load_inputs
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .report import prediction
from .role_report import contrast, summarize


def tokenize(text):
    buf=[];words=[]
    for c in text+" ":
        if unicodedata.category(c)[0] in "LMN":buf.append(c);continue
        if buf:
            word="".join(buf);words.append("<NUM>" if any(ch.isdecimal() for ch in word) else word.casefold());buf=[]
        if not c.isspace():words.append(c)
    return words


def windows(text,lang):
    spans=locate(text,lang)
    if not spans:raise ValueError("source must contain both unique legal roles")
    stream=[];where={};start=0
    for slot,(a,b) in sorted(enumerate(spans),key=lambda x:x[1]):
        stream+=tokenize(text[start:a]);where[slot]=len(stream);stream.append("<ROLE>");start=b
    stream+=tokenize(text[start:]);out=[]
    for j in range(2):
        t=where[j];pos=int(t>where[1-j]);z=[(lang,"role_position",str(pos)),(lang,"language","")]
        for k in (-3,-2,-1,1,2,3):z.append((lang,str(k),stream[t+k] if 0<=t+k<len(stream) else "<EDGE>"))
        out.append((z,(lang,j,pos)))
    return out


def design(samples,lookup):
    a=np.zeros((len(samples),2,len(lookup)),dtype=np.float64)
    for i,row in enumerate(samples):
        for j,(keys,_) in enumerate(row):
            for k in keys:
                if k in lookup:a[i,j,lookup[k]]=1.
    return a


def fit(x,y):
    def objective(w):
        margin=y*(x@w);return np.logaddexp(0,-margin).mean()+.005*(w@w),x.T@(-y*expit(-margin))/len(y)+.01*w
    o=minimize(objective,np.zeros(x.shape[1]),method="L-BFGS-B",jac=True,options={"maxiter": 500,"ftol": 1e-14,"gtol": 1e-9})
    if not o.success or not np.isfinite(o.fun) or np.max(np.abs(o.jac))>1e-6:raise ValueError("fit did not converge")
    return o.x,{"iterations": int(o.nit),"objective": float(o.fun),"max_abs_gradient": float(np.max(np.abs(o.jac)))}


def run(data,out):
    if out.exists():raise ValueError("new immutable diagnostic folder required")
    groups=load_inputs(data,False)[0];out.mkdir(parents=True)
    rows={n:[r for c in groups[n] for r in c["rows"]] for n in ("narrow","broad","dev")}
    samples={n:[windows(r["text"],r["lang"]) for r in rr] for n,rr in rows.items()}
    dev=rows["dev"];menus=[request({"id": "source","text": r["text"],"lang": r["lang"]})["legal_plans"] for r in dev]
    result={};pred={};proven=[];errors=[]
    for n in ("narrow","broad"):
        s=samples[n];lookup={v:i for i,v in enumerate(sorted({f for item in s for tags,_ in item for f in tags}))}
        x=design(s,lookup);xx=design(samples["dev"],lookup)
        target=np.array([1. if r["target_operation"]=="DIGITS" else -1. for r in rows[n]])
        buckets={}
        for i,row in enumerate(s):
            for _j,(_,key) in enumerate(row):buckets.setdefault(key,[]).append(i)
        if len(buckets)!=12 or any(len(v)!=192 for v in buckets.values()):raise ValueError("training means must be balanced")
        means={key:x[ix,key[1]].mean(0) for key,ix in buckets.items()}
        def mean_bank(sources):return np.stack([[means[key] for _,key in v] for v in sources])  # noqa: B023 - closure left as written (frozen study)
        for arm in ("actual","prototype"):
            at=x if arm=="actual" else mean_bank(s);dv=xx if arm=="actual" else mean_bank(samples["dev"])
            w,fit_info=fit(at[:,0]-at[:,1],target);y=(dv[:,0]-dv[:,1])@w
            name=n+"_"+arm;pp=[]
            for r,menu,score in zip(dev,menus,y,strict=True):
                opts=[p for p in menu if p["operation"]==("DIGITS" if score>=-1e-9 else "QUANTITY")]
                if len(opts)!=1:raise ValueError("ambiguous role")
                p=prediction(r,opts[0]);pp.append(dict(p,role_margin=float(score)))
                if not p["complete_edit"]:
                    gold=[x for x in menu if x["fact"]==r["target_fact"] and x["operation"]==r["target_operation"]
                          and [x["start"],x["end"]]==r["target_span"]]
                    if len(gold)!=1:raise ValueError("unbound target")
                    accepted={realize(r["text"],r["lang"],gold[0],style=st) for st in ("literal","expanded")}
                    record={"policy": name,"cohort": "development","id": r["id"],"lang": r["lang"],"input": r["text"],"got": p["spoken"],
                        "want": realize(r["text"],r["lang"],gold[0]),"selected_operation": p["plan"]["operation"],"target_operation": r["target_operation"],
                        "selected_fact": p["plan"]["fact"],"target_fact": r["target_fact"],"selected_span": [p["plan"]["start"],p["plan"]["end"]],"target_span": r["target_span"]}
                    (proven if p["spoken"] in accepted else errors).append(record)
            pred[name]=pp;write(out/(name+".jsonl"),pp)
            np.save(out/(name+".npy"),w,allow_pickle=False);result[name]={"scores": summarize(groups["dev"],pp),"fit": fit_info,
                "training_rows": len(s),"features": len(lookup),"vocabulary_sha256": hashlib.sha256(json.dumps(list(lookup),ensure_ascii=False).encode()).hexdigest(),
                "numerical_ties": int(np.count_nonzero(abs(y)<=1e-9))}
        write_json(out/(n+"_training_vocabulary.json"),list(lookup))
    contrasts={};paired={}
    for a,b in (("broad_actual","broad_prototype"),("narrow_actual","narrow_prototype"),("broad_actual","narrow_actual")):
        contrasts[a+"-"+b]=contrast(groups["dev"],pred[a],pred[b]);paired[a+"-"+b]={}
        for l in ("ta","hi","en"):
            pairs=[(p["complete_edit"],q["complete_edit"]) for row,p,q in zip(dev,pred[a],pred[b],strict=True) if row["lang"]==l]
            paired[a+"-"+b][l]={"fixed": sum(p and not q for p,q in pairs),"regressed": sum(q and not p for p,q in pairs)}
    write(out/"unverified.jsonl",errors);write(out/"proven_equivalent.jsonl",proven)
    report={"policy": "role_mention_lexical_v1","seed": 4,"pack": PACK,"dev": 576,"arms": result,"paired": paired,"contrasts": contrasts,
                "errors": len(errors),"exact_additional": len(proven),"speaker_ratings": 0,"no_sarvam_weights_used": True,
                "files": {f.name:sha(f) for f in sorted(out.iterdir()) if f.is_file()}}
    write_json(out/"report.json",report)
    for k,v in result.items():
        t=v["scores"]["lang:ta"];print(k,{l:v["scores"]["lang:"+l]["correct"] for l in ("ta","hi","en")},t["by_role"],"ties",v["numerical_ties"])
    print(paired)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data-root",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.data_root,a.out)


if __name__=="__main__":main()
