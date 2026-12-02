"""Reload learned boundaries with NumPy and test their intersection with the existing grammar."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from dataset_generation.data.retrieval_research.supervision import read
from frontend.experiments.pronunciation_editor.anchor_boundary_baseline import (
    ARMS,
    HASHES,
    features,
    inputs,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .role_anchor_scope import supported


def audit(directory,run):
    report=json.loads((run/"report.json").read_text());rows,anchors,targets=inputs(directory)
    if report["source_files"]!=HASHES or any(sha(run/k)!=v for k,v in report["files"].items()):raise ValueError("changed fitted evidence")
    counts={};mode={}
    for pair in ("ta-en","hi-en"):
        modes=Counter(tuple(min(y,4) for y in ys) for row,ys in zip(rows["train"],targets["train"],strict=True) if row["pair"]==pair)
        mode[pair]=min(modes,key=lambda t:(-modes[t],sum(t),t))
    for arm in ARMS:
        saved=read(run/(arm+".jsonl"));slices=defaultdict(Counter)
        if arm in ("shape","lexical"):
            cols=json.loads((run/(arm+"_features.json")).read_text())
            training_keys={k for row,at in zip(rows["train"],anchors["train"],strict=True) for k in features(row["words"],row["pair"],at,arm=="lexical")}
            if cols!=sorted(training_keys):raise ValueError("vocabulary not fitted on training only")
            ix={v:i for i,v in enumerate(cols)}
            with np.load(run/(arm+".npz"),allow_pickle=False) as f:w={k:f[k] for k in f}
        for row,at,target,prev in zip(rows["validation"],anchors["validation"],targets["validation"],saved,strict=True):
            words=row["words"]
            if arm in ("shape","lexical"):
                use=[ix[k] for k in features(words,row["pair"],at,arm=="lexical") if k in ix]
                ext=[int(w["classes"+str(j)][np.argmax(w["coef"+str(j)][:,use].sum(1)+w["intercept"+str(j)])]) for j in (0,1)]
            elif arm=="one_word":ext=[0,0]
            else:ext=list(mode[row["pair"]])
            a,b=at-ext[0],at+ext[1]+1
            span=[a,b] if max(ext)<4 and 0<=a<b<=len(words) else None
            exact=span==[row["start"],row["end"]]
            if ((prev["id"],prev["anchor"],prev["predicted_extensions"],prev["predicted_span"],prev["exact"])!=(row["id"],at,ext,span,exact)
                    or tuple(prev["reference_extensions"])!=target):raise ValueError("independent checkpoint prediction differs")
            segment=" ".join(words[a:b]) if span else ""
            pp=supported(segment,row["lang"]) if segment else []
            complete=any(p["start"]==0 and p["end"]==len(segment) for p in pp)
            for k in ("all","pair:"+row["pair"],"reading:"+row["lang"]):
                c=slices[k];c["n"]+=1;c["exact"]+=exact;c["valid"]+=span is not None
                c["predicted_group_has_exact_grammar_plan"]+=complete;c["correct_boundary_and_full_grammar_plan"]+=complete and exact
        for k,c in slices.items():
            if c["exact"]!=report["metrics"][arm][k]["exact"]:raise ValueError("incorrect aggregate")
        counts[arm]={k:dict(v) for k,v in slices.items()}
    return {"all_checks_pass": True,"report_sha256": sha(run/"report.json"),"prediction_rows": 2400,"learned_rows": 1200,
                "counts": counts,"grammar_criterion": "one non-COPY plan covers complete predicted surface, with punctuation unchanged",
                "conditional_anchor": True,"reading_correctness_not_estimated": True,"native_ratings": 0}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source-dir","run","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();r=audit(a.source_dir,a.run)
    if a.out.exists():
        if json.loads(a.out.read_text())!=r:raise ValueError("previous audit differs")
    else:write_json(a.out,r)
    print(json.dumps({k:v["pair:ta-en"] for k,v in r["counts"].items()},sort_keys=True))


if __name__=="__main__":main()
