"""Train-only lexical support for the Tamil reader; unknown vocabulary can remain unchanged."""
from __future__ import annotations

import argparse
import re
from functools import lru_cache
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from dataset_generation.data.retrieval_research.supervision import read
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_reader_union import WORDS, context

TRAIN="650ad9c7fdf9b080e59fc6523fe0380f1785f00cdde7af49060e1714acf62fcd"
NEG={"அல்ல","அல்லாத","அல்லாமல்","அன்றி","இல்லை","இல்லாத","அல்லவே","அல்லாதது"}


def fit_support(path, phrases):
    if path.name!="train.jsonl" or sha(path)!=TRAIN:
        raise ValueError("original training material only")
    heads={role:sorted({p.split()[-1] for p in phrases[role]}) for role in ("ID","Q")}
    if set(heads["ID"])&set(heads["Q"]):
        raise ValueError("conflicting head labels")
    rows=read(path); assert len(rows)==256 and {r["split"] for r in rows}=={"train"}
    vocab={w for r in rows for w in WORDS.findall(r["text"]) if re.fullmatch("[஀-௿]+",w)}
    background=sorted(vocab-set(heads["Q"])-set(heads["ID"]))
    return {"train_sha": TRAIN,"heads": heads,"background": background,"metric": "normalized Unicode Levenshtein",
                "min_similarity": 2/3,"role_margin": .15,"background_margin": .05}


@lru_cache(maxsize=64000)
def _token(word,ids,qs,bg):
    def nearest(ss):
        return max((Levenshtein.normalized_similarity(word,x) for x in ss),default=0.)
    i,q,b=nearest(ids),nearest(qs),nearest(bg)
    if max(i,q)<2/3 or abs(i-q)<.15 or max(i,q)-b<.05:
        return None
    return "ID" if i>q else "Q"


def token(word, support):
    if not re.fullmatch("[஀-௿]+",word):return None
    return _token(word,tuple(support["heads"]["ID"]),tuple(support["heads"]["Q"]),tuple(support["background"]))


def supported(text, a, b, support):
    l,r=context(text,a,b);words=l+r
    if any(w in NEG or w.endswith(("மற்ற","மற்றது","யற்ற","ற்றவை")) for w in words):
        return None
    seen={k for w in words if (k:=token(w,support))}
    return next(iter(seen)) if len(seen)==1 else None


if __name__=="__main__":
    import json
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("train","model","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise ValueError("fresh support checkpoint required")
    m=json.loads(a.model.read_text())
    if m["train_sha256"]!=TRAIN:raise ValueError("incorrect base model")
    model=fit_support(a.train,m["phrases"]);write_json(a.out,model)
    print({k:len(v) for k,v in model["heads"].items()}, "background",len(model["background"]))
