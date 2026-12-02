"""Train two cheap, text-only local-cue controls on the matched construction packs."""
from __future__ import annotations

import argparse
import itertools
import math
from collections import Counter
from pathlib import Path

from dataset_generation.data.pronunciation_editor.role_constructions import (
    ROLES,
    sha,
    verify,
)
from dataset_generation.data.retrieval_research.supervision import write
from eval.experiments.pronunciation_editor.report import prediction
from eval.experiments.pronunciation_editor.role_report import contrast, summarize
from frontend.editor.facts import atoms, plans
from frontend.experiments.retrieval_research.campaign import write_json


def features(text,lang,*,radius=4):
    masked=text
    for term,sign in zip(ROLES[lang],("◇","◆")):
        if masked.count(term)!=1: raise ValueError("lexical control requires both literal role terms")
        masked=masked.replace(term,sign)
    items=[a["text"].casefold() if a["kind"]!="number" else "NUMBER" for a in atoms(masked)]
    if radius is not None and (type(radius) is not int or radius<1):raise ValueError("positive lexical window or whole sentence required")
    width=len(items) if radius is None else radius
    result=[]
    for sign in ("◇","◆"):
        i=items.index(sign)
        clean=["FIELD" if x in ("◇","◆") else x for x in items]
        fs=[]
        for side,tokens in (("left",clean[max(0,i-width):i][::-1]),("right",clean[i+1:i+1+width])):
            fs.extend(f"{side}:{j}:{x}" for j,x in enumerate(tokens));fs.extend(f"{side}:{j}:{x} {y}" for j,(x,y) in enumerate(itertools.pairwise(tokens)))
        result.append(fs)
    return result


def fit(cells,*,radius=4):
    counts={}
    for c in cells:
        pos,neg=counts.setdefault(c["lang"],(Counter(),Counter()))
        for r in c["rows"]:
            for op,fs in zip(("DIGITS","QUANTITY"),features(r["text"],r["lang"],radius=radius)):
                (pos if op==r["target_operation"] else neg).update(fs)
    weights={}
    for lang,(pos,neg) in counts.items():
        vs=set(pos)|set(neg);denp=sum(pos.values())+len(vs);denn=sum(neg.values())+len(vs)
        weights[lang]={k:math.log((pos[k]+1)/denp)-math.log((neg[k]+1)/denn) for k in sorted(vs)}
    return weights


def predict(cells,weights,*,radius=4):
    preds=[]
    for c in cells:
        for row in c["rows"]:
            a,b=[sum(weights[row["lang"]].get(k,0.) for k in f) for f in features(row["text"],row["lang"],radius=radius)]
            chosen="DIGITS" if a>=b else "QUANTITY"
            plan=next(p for p in plans(row["text"],row["lang"]) if p["operation"]==chosen)
            preds.append(dict(prediction(row,plan),scores=[a,b]))
    return preds


def main():
    import json
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--data",type=Path,required=True);parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args();cells=verify(a.data);a.out.mkdir(parents=True,exist_ok=False)
    runs={};preds={}; mistakes=[]
    for arm in ("narrow","broad"):
        w=fit(cells[arm]);p=predict(cells["dev"],w);preds[arm]=p;runs[arm]=summarize(cells["dev"],p)
        write_json(a.out/(arm+".weights.json"),w);write(a.out/(arm+".predictions.jsonl"),p)
        rows=[r for c in cells["dev"] for r in c["rows"]]
        for row,choice in zip(rows,p):
            if choice["complete_edit"]: continue
            want=next(pl for pl in plans(row["text"],row["lang"]) if pl["operation"]==row["target_operation"])
            mistakes.append({"policy": arm,"id": row["id"],"input": row["text"],"got": choice["spoken"],"want": prediction(row,want)["spoken"],
                                 "cause": choice["plan"]["operation"]+" selected for "+row["target_operation"],"lang": row["lang"]})
    write(a.out/"wrong_cases.jsonl",mistakes)
    out={"policy": "matched_role_lexical_control_v1","runs": runs,"broad_minus_narrow": contrast(cells["dev"],preds["broad"],preds["narrow"]),
        "evidence": {f.name:sha(f) for f in sorted(a.out.iterdir())},"data_manifest_sha256": sha(a.data/"manifest.json"),
        "error_memberships": len(mistakes),"scope": "constructed development; lexicon of both role mentions supplied; no speech evaluation"}
    write_json(a.out/"report.json",out)
    print(json.dumps({arm:{k:runs[arm][k] for k in ("all","lang:ta")} for arm in runs},sort_keys=True))

if __name__=="__main__": main()
