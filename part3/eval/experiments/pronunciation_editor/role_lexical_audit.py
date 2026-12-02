"""Re-fit both lexical controls and account for changed readings on exposed development data."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from dataset_generation.data.pronunciation_editor.role_constructions import (
    audit,
    exclusions,
    sha,
    verify,
)
from dataset_generation.data.retrieval_research.supervision import read
from frontend.editor.facts import atoms
from frontend.experiments.pronunciation_editor.role_lexical import fit, predict
from frontend.experiments.pronunciation_editor.role_study import PACK
from frontend.experiments.retrieval_research.campaign import write_json

from .role_report import contrast, summarize


def inspect(data,run):
    """All rows, no selection, no new predictor or tunable parameter."""
    if sha(data/"manifest.json")!=PACK:raise ValueError("fixed construction pack required")
    cells=verify(data);prior,files=exclusions(data.parent)
    if files!=json.loads((data/"manifest.json").read_text())["prior_constructed_exclusion_files"]:
        raise ValueError("historical exclusions changed")
    audit(cells,prior)
    ref=json.loads((run/"report.json").read_text())
    if (ref["data_manifest_sha256"]!=PACK or any(sha(run/f)!=v for f,v in ref["evidence"].items())):
        raise ValueError("lexical evidence changed")
    preds={}
    for name in ("narrow","broad"):
        w=fit(cells[name]);preds[name]=predict(cells["dev"],w)
        if (w!=json.loads((run/(name+".weights.json")).read_text()) or preds[name]!=read(run/(name+".predictions.jsonl"))
                or summarize(cells["dev"],preds[name])!=ref["runs"][name]):
            raise ValueError("prediction re-fit or complete execution replay failed")
    if contrast(cells["dev"],preds["broad"],preds["narrow"])!=ref["broad_minus_narrow"]:
        raise ValueError("family-cluster comparison did not reproduce")
    rows=[(c,r) for c in cells["dev"] for r in c["rows"]]
    groups=defaultdict(Counter);bags=defaultdict(lambda:defaultdict(Counter))
    for (c,r),n,b in zip(rows,preds["narrow"],preds["broad"],strict=True):
        if not r["id"]==n["id"]==b["id"]:raise ValueError("unaligned pair")
        status={(True,True):"both_correct",(False,True):"fixed",(True,False):"regressed",(False,False):"both_wrong"}[n["complete_edit"],b["complete_edit"]]
        # Give an unordered classifier ALL exact source tokens, digits, case
        # and punctuation. Count its gold-informed majority upper bound per key.
        bag=tuple(sorted(a["text"] for a in atoms(r["text"])))
        for k in ("all",c["lang"],c["lang"]+":"+c["family"],c["lang"]+":"+r["target_operation"]):
            groups[k][status]+=1;bags[k][bag][r["target_operation"]]+=1
    result={}
    for k,h in groups.items():
        n=sum(h.values()); bound=sum(max(counts.values()) for counts in bags[k].values())
        if k.rsplit(":",1)[-1] not in ("DIGITS","QUANTITY") and (2*bound!=n or any(v["DIGITS"]!=v["QUANTITY"] for v in bags[k].values())):
            raise ValueError("an unordered source signature can leak the factual role")
        result[k]={"n": n,"transitions": {s:h[s] for s in ("both_correct","fixed","regressed","both_wrong")},
            "unordered_signatures": len(bags[k]),"unordered_role_oracle_correct": bound}
    return {"scope": "post-hoc descriptive decomposition of the two predeclared lexical controls; no new fit choices or holdout",
        "data_sha256": PACK,"report_sha256": sha(run/"report.json"),"prediction_files": ref["evidence"],"replayed_decisions": 2*len(rows),"slices": result}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    report=inspect(a.data,a.run)
    if a.out.exists():
        if json.loads(a.out.read_text())!=report:raise ValueError("existing audit output differs")
    else:write_json(a.out,report)
    print(json.dumps({k:report["slices"][k] for k in ("all","en","hi","ta")},sort_keys=True))


if __name__=="__main__":main()
