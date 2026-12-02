"""Complete construction, per-role and matched-intervention scores for the role study."""
from __future__ import annotations

from collections import defaultdict

from dataset_generation.data.pronunciation_editor.role_constructions import edges
from frontend.editor.facts import transform_operation, transform_record
from shared.rng import rng_for

from .report import prediction


def row_report(rows, predictions):
    if [r["id"] for r in rows] != [r["id"] for r in predictions] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("complete ordered unique predictions required")
    out = {}
    for row,p in zip(rows,predictions):
        actual=prediction(row,p["plan"])
        if any(actual[k]!=p[k] for k in actual): raise ValueError("saved plan, source execution or correctness changed")
        out[row["id"]]=actual
    return out


def summarize(cells, predictions):
    rows=[r for c in cells for r in c["rows"]]; table=row_report(rows,predictions)
    by=defaultdict(list); pairs=defaultdict(list)
    for c in cells:
        keys=("all","lang:"+c["lang"],"family:"+c["family"],c["lang"]+":"+c["family"])
        for key in keys:
            by[key].extend((r,table[r["id"]]) for r in c["rows"])
            for i,j,rel in edges(c):
                a,b=[table[c["rows"][n]["id"]] for n in (i,j)]
                consistent=(a["plan"]["fact"] is not None and transform_record(a["plan"]["fact"],rel)==b["plan"]["fact"]
                            and transform_operation(a["plan"]["operation"],rel)==b["plan"]["operation"])
                pairs[key].append((rel["kind"],a["complete_edit"] and b["complete_edit"],consistent))
    result={}
    for key,part in by.items():
        op={t:{"correct":sum(p["complete_edit"] for r,p in part if r["target_operation"]==t),
               "n":sum(r["target_operation"]==t for r,p in part)} for t in ("DIGITS","QUANTITY")}
        pair_scores={kind:{"n": len(items),"both_correct": sum(a for _,a,_ in items),"relation_satisfied": sum(v for _,_,v in items)}
                     for kind in sorted({k for k,_,_ in pairs[key]}) if (items:=[x for x in pairs[key] if x[0]==kind])}
        result[key]={"n": len(part),"correct": sum(p["complete_edit"] for _,p in part),"by_role": op,"pairs": pair_scores}
    return result


def interval(effects):
    if not effects: raise ValueError("nonempty complete construction effects required")
    values=list(effects.values()); rng=rng_for("role_construction_cluster",*sorted(effects))
    draws=sorted(sum(rng.choice(values) for _ in values)/len(values) for _ in range(4000))
    return {"mean_delta": sum(values)/len(values),"ci95": [draws[99],draws[3900]],"blocks": len(values),
                "effects": effects,"scope": "descriptive finite constructed families","seed": 4}


def contrast(cells,left,right):
    a,b=summarize(cells,left),summarize(cells,right); result={}
    for lang in ("en","hi","ta"):
        effect={}
        for fam in sorted({c["family"] for c in cells}):
            ka=a[lang+":"+fam];kb=b[lang+":"+fam]
            effect[fam]=(ka["correct"]-kb["correct"])/ka["n"]
        result[lang]=interval(effect)
    return result
