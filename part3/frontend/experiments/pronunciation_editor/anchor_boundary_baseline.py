"""Learn conditional fact boundaries from separate natural training replies; never predict speech."""
from __future__ import annotations

import argparse
import re
import unicodedata
import warnings
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from dataset_generation.data.retrieval_research.build import digest
from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.rng import rng_for

HASHES={"train":"8c53791f77de8b93f64ec6ffc2f101e4940fca576765e9c87ebb454403387740",
        "validation":"927639bb742cfd4599d5356c96adac5970469286699b0555b38ad803af639bbb"}
ARMS=("one_word","training_mode","shape","lexical")


def shape(t):
    def code(c):
        if c.isdecimal():return "D"
        if unicodedata.category(c)[0] in "LM":
            name=unicodedata.name(c,"")
            return "T" if "TAMIL" in name else "H" if "DEVANAGARI" in name else "L" if "LATIN" in name else "O"
        return c if unicodedata.category(c)[0] in "PS" else "_"
    return "/".join(k for k,_ in groupby(map(code,t)))


def features(words,pair,anchor,lexical):
    # Only inputs available at inference. The anchor is supplied by the conditional task.
    f={"pair="+pair:1.}
    for k in range(-4,5):
        j=anchor+k;tok=words[j] if 0<=j<len(words) else None
        vals=["edge"] if tok is None else [
            "shape="+shape(tok),"case="+("upper" if tok.isupper() else "title" if tok.istitle() else "other")]
        if lexical and tok is not None:vals.append("word="+re.sub(r"\d+","<NUM>",unicodedata.normalize("NFC",tok).casefold()))
        for v in vals:f[f"{pair}:{k}:{v}"]=1.
    return f


def inputs(directory):
    out={};anchors={};targets={}
    for name,n in (("train",2400),("validation",600)):
        file=directory/(name+".jsonl")
        if sha(file)!=HASHES[name]:raise ValueError("only the two specified raw-source partitions may be used")
        rows=read(file)
        if len(rows)!=n or len({r["id"] for r in rows})!=n or {r["split"] for r in rows}!={name}:raise ValueError("wrong partition")
        aa=[];yy=[]
        for r in rows:
            w=r["words"];a,b=r["start"],r["end"]
            if (not 0<=a<b<=len(w) or " ".join(w[a:b])!=r["orig"] or digest(" ".join(w))!=r["raw_text_sha256"]
                    or r["provenance"]["reading_teacher"] is not None or r["provenance"]["closed_model_review"]):raise ValueError("unverified source or reading supervision")
            anchor=next(i for i in range(a,b) if any(c.isdecimal() for c in w[i]));aa.append(anchor);yy.append((anchor-a,b-1-anchor))
        out[name]=rows;anchors[name]=aa;targets[name]=yy
    for key in ("id","reply_id","raw_text_sha256"):
        if {r[key] for r in out["train"]}&{r[key] for r in out["validation"]}:raise ValueError("reply leakage: "+key)
    return out,anchors,targets


def compare(rows,left,right):
    buckets=defaultdict(list)
    for r,a,b in zip(rows,left,right,strict=True):
        if r["pair"]=="ta-en":buckets[r["raw_text_sha256"]].append(int(a["exact"])-int(b["exact"]))
    arr=list(buckets.values());scores=[sum(x) for x in arr];sizes=list(map(len,arr));rng=rng_for("anchor_boundary_bootstrap")
    draws=[]
    for _ in range(4000):
        ix=rng.choices(range(len(arr)),k=len(arr));draws.append(sum(scores[i] for i in ix)/sum(sizes[i] for i in ix))
    draws.sort()
    return {"n": sum(sizes),"replies": len(arr),"fixed": sum(x==1 for v in arr for x in v),"regressed": sum(x==-1 for v in arr for x in v),
                "mean_delta": sum(scores)/sum(sizes),"ci95": [draws[99],draws[3900]]}


def metrics(rows,items):
    counts=defaultdict(Counter)
    for r,v in zip(rows,items,strict=True):
        for k in ("all","pair:"+r["pair"],"reading:"+r["lang"]):
            c=counts[k];c["n"]+=1
            for name in ("exact","left_correct","right_correct","abstained","excess_words","missing_words","reference_within_ceiling"):
                c[name]+=int(v[name])
    return {k:dict(v) for k,v in counts.items()}


def run(directory,out):
    if out.exists():raise ValueError("new immutable output required")
    rows,aa,yy=inputs(directory);out.mkdir(parents=True);train,dev=rows["train"],rows["validation"]
    target=np.minimum(np.asarray(yy["train"],dtype=np.int64),4);groups=defaultdict(Counter)
    for row,y in zip(train,target,strict=True):groups[row["pair"]][tuple(y.tolist())]+=1
    mode={k:min(v,key=lambda t:(-v[t],sum(t),t)) for k,v in groups.items()};fit={}
    preds={"one_word":[(0,0)]*len(dev),"training_mode":[mode[x["pair"]] for x in dev]}
    for arm in ("shape","lexical"):
        vectors=DictVectorizer(sparse=True,sort=True)
        def source(part, arm=arm):
            return [features(r["words"],r["pair"],a,arm=="lexical") for r,a in zip(rows[part],aa[part],strict=True)]
        x=vectors.fit_transform(source("train"));dv=vectors.transform(source("validation"));pred=[];weights={};iters=[]
        for j in (0,1):
            model=LogisticRegression(C=1,solver="lbfgs",max_iter=500,tol=1e-6,random_state=4)
            with warnings.catch_warnings():
                warnings.simplefilter("error",ConvergenceWarning);model.fit(x,target[:,j])
            p=model.predict(dv);pred.append(p);iters.append(int(model.n_iter_.max()))
            weights["coef"+str(j)]=model.coef_;weights["intercept"+str(j)]=model.intercept_;weights["classes"+str(j)]=model.classes_
            replay=model.classes_[np.argmax(dv@model.coef_.T+model.intercept_,axis=1)]
            if not np.array_equal(p,replay):raise ValueError("weight replay differs")
        np.savez(out/(arm+".npz"),**weights);write_json(out/(arm+"_features.json"),vectors.get_feature_names_out().tolist())
        fit[arm]={"vocabulary": x.shape[1],"steps": iters};preds[arm]=list(zip(pred[0].tolist(),pred[1].tolist()))
    tables={};outcomes={}
    for arm in ARMS:
        items=[]
        for r,a,(l,rr),(gl,gr) in zip(dev,aa["validation"],preds[arm],yy["validation"],strict=True):
            valid=l<4 and rr<4 and a-l>=0 and a+rr<len(r["words"])
            v={"id": r["id"],"anchor": a,"predicted_extensions": [l,rr],"reference_extensions": [gl,gr],
                   "predicted_span": [a-l,a+rr+1] if valid else None,"exact": valid and (l,rr)==(gl,gr),
                   "left_correct": l!=4 and l==gl,"right_correct": rr!=4 and rr==gr,"abstained": not valid,
                   "excess_words": valid and (l>gl or rr>gr),"missing_words": valid and (l<gl or rr<gr),"reference_within_ceiling": max(gl,gr)<=3}
            items.append(v)
        write(out/(arm+".jsonl"),items);tables[arm]=metrics(dev,items);outcomes[arm]=items
    pairs={a+"-"+b:compare(dev,outcomes[a],outcomes[b]) for a,b in (("lexical","one_word"),("lexical","training_mode"),("lexical","shape"),("shape","training_mode"))}
    report={"policy": "conditional_natural_anchor_boundaries_v1","source_files": HASHES,"seed": 4,"train": 2400,"dev": 600,"fit": fit,
        "training_modes": mode,"metrics": tables,"paired_tamil_english": pairs,"heldout_opened": False,"spoken_readings_generated": 0,"native_ratings": 0,
        "scope": "first digit-bearing target word is supplied; reference is a silver word span, not human pronunciation",
        "files": {f.name:sha(f) for f in sorted(out.iterdir())}}
    write_json(out/"report.json",report)
    for n in ARMS:print(n,{k:tables[n][k]["exact"] for k in ("all","pair:ta-en","reading:ta","pair:hi-en")},"Tamil-English abstain",tables[n]["pair:ta-en"]["abstained"])
    print(pairs)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--source-dir",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.source_dir,a.out)


if __name__=="__main__":main()
