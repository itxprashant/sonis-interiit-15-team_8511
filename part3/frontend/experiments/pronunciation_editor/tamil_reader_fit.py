"""Fit local Tamil reader selection with authored factual supervision, training split only."""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from dataset_generation.data.pronunciation_editor.tamil_reader_roles import (
    ID_TRAIN,
    Q_TRAIN,
)
from dataset_generation.data.retrieval_research.supervision import read
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_reader_union import features

TRAIN = "650ad9c7fdf9b080e59fc6523fe0380f1785f00cdde7af49060e1714acf62fcd"


def fit(path, out):
    if sha(path)!=TRAIN or path.name!="train.jsonl" or out.exists():
        raise ValueError("pinned training file and fresh checkpoint required")
    rows=read(path)
    train=[(r,t) for r in rows for t in r["targets"] if t["role"] in ("Q","ID")]
    y=np.asarray([int(t["role"]=="Q") for r,t in train])
    if len(rows)!=256 or {r["split"] for r in rows}!={"train"} or y.shape!=(512,) or y.sum()!=256:
        raise ValueError("bad training partition")
    result={"train_sha256": TRAIN,"train_replies": 256,"train_spans": 512,"seed": 4,"threshold": .7,
                "phrases": {"ID":list(ID_TRAIN),"Q":list(Q_TRAIN)}}
    for name, sub in (("word",False),("subword",True)):
        v=DictVectorizer()
        forms=[{s:1. for s in features(r["text"],*t["bounds"],subword=sub)} for r,t in train]
        x=v.fit_transform(forms)
        model=LogisticRegression(C=1.,random_state=4,tol=1e-8,max_iter=1000)
        with warnings.catch_warnings():
            warnings.simplefilter("error",ConvergenceWarning)
            model.fit(x,y)
        assert model.classes_.tolist()==[0,1]
        weights=dict(zip(v.get_feature_names_out().tolist(),model.coef_[0].tolist(),strict=True))
        intercept=float(model.intercept_[0])
        replay=np.asarray([intercept+sum(weights[k] for k in sorted(f)) for f in forms])
        if np.max(abs(replay-model.decision_function(x)))>1e-10:
            raise ValueError("portable coefficients differ")
        result[name]={"weights": weights,"intercept": intercept,"features": len(weights),"iterations": int(model.n_iter_[0])}
    write_json(out,result)
    return {k:result[k]["features"] for k in ("word","subword")}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--train",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args();print(fit(a.train,a.out))
