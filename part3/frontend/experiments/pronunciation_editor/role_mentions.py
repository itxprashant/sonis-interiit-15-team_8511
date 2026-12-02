"""Source-only role mention binding; first check coverage and token offsets."""
from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path

from dataset_generation.data.pronunciation_editor.build import LANGS
from dataset_generation.data.pronunciation_editor.role_frames import DEV, ROLES, TRAIN
from frontend.editor.facts import plans
from frontend.experiments.retrieval_research.campaign import write_json

from .role_study import GUARDS, PACK, load_inputs

POLICY="source_mention_pointer_compatibility_v1"
OPS=("DIGITS","QUANTITY")


def locate(text,lang):
    phrases=ROLES[lang]
    if any(text.count(p)!=1 for p in phrases):return None
    spans=[(text.index(p),text.index(p)+len(p)) for p in phrases]
    for a,b in spans:
        neighbors=(text[a-1:a] if a else "",text[b:b+1])
        if any(c and (c=="_" or unicodedata.category(c)[0] in "LMN") for c in neighbors):return None
    if max(s[0] for s in spans)<min(s[1] for s in spans):return None
    try:legal={p["operation"] for p in plans(text,lang)}
    except ValueError:return None  # e.g. compound/unanchored number: do not use the pointer.
    if not set(OPS).issubset(legal):return None
    return spans


def token_binding(text,lang,prepared):
    spans=locate(text,lang)
    if not spans:raise ValueError("missing or ambiguous source roles")
    escaped=lambda s:json.dumps(s,ensure_ascii=False)[1:-1]
    origin,end=prepared["source_char_span"]
    if end-origin!=len(escaped(text)):raise ValueError("incorrect serialized source length")
    offsets=prepared["source_token_offsets"];result=[]
    for a,b in spans:
        left=origin+len(escaped(text[:a]));right=origin+len(escaped(text[:b]));literal=escaped(text[a:b])
        ii=[i for i,(x,y) in enumerate(offsets) if x<right and y>left]
        if not ii or any(not c.isspace() and not any(offsets[i][0]<=left+j<offsets[i][1] for i in ii)
                         for j,c in enumerate(literal)):raise ValueError("mention characters omitted from actual tokenizer coverage")
        result.append(ii)
    if set(result[0])&set(result[1]):raise ValueError("ambiguous shared role token")
    return result


def select(groups):
    out={}
    for name,families,rep in (("broad",TRAIN,8),("dev",DEV,4)):
        out[name]=[c for c in groups[name] if c["replicate"]==(families.index(c["family"])+LANGS.index(c["lang"]))%rep]
        if len(out[name])!=36 or any(len(c["rows"])!=4 for c in out[name]):raise ValueError("complete 144-row pilot slice required")
        # Eight contiguous rows per (family, language), preserving full development padding.
        table={r["id"]:i for i,r in enumerate([r for c in groups[name] for r in c["rows"]])}
        indices=[table[r["id"]] for c in out[name] for r in c["rows"]]
        if any(indices[i]%8 or indices[i:i+8]!=list(range(indices[i],indices[i]+8)) for i in range(0,len(indices),8)):
            raise ValueError("pilot selection changed the canonical batch geometry")
    return out


def coverage(data):
    groups,_,evaluation,*_=load_inputs(data,False);result={};chosen=select(groups)
    inputs={name:[r for c in groups[name] for r in c["rows"]] for name in ("narrow","broad","dev")}
    inputs.update({co:evaluation[co] for co in GUARDS})
    for co,rows in inputs.items():
        counts={lang:Counter() for lang in LANGS}
        for r in rows:
            v=counts[r["lang"]];v["n"]+=1;spans=locate(r["text"],r["lang"])
            if not spans:continue
            v["eligible"]+=1
            if r["target_operation"] not in OPS:v["other_target"]+=1;continue
            chosen_span=spans[OPS.index(r["target_operation"])]
            v["active_first" if chosen_span==min(spans) else "active_last"]+=1
        result[co]={l:{"n": z["n"],"eligible": z["eligible"],"active_first": z["active_first"],"active_last": z["active_last"],"other_target": z["other_target"]}
                    for l,z in counts.items()}
        if co in groups and any(z["eligible"]!=z["n"] or z["active_first"]!=z["active_last"] for z in counts.values()):
            raise ValueError("generated role supervision has incomplete, order-biased coverage")
    return {"policy": POLICY,"pack": PACK,"coverage": result,"pilot_cells": {n:[c["id"] for c in cs] for n,cs in chosen.items()},
                "speaker_ratings": 0,"scope": "availability of literal source spans and supervision; not selector accuracy"}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data-root",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();r=coverage(a.data_root)
    if a.out.exists():
        if json.loads(a.out.read_text())!=r:raise ValueError("existing coverage differs")
    else:write_json(a.out,r)
    print(json.dumps(r["coverage"],sort_keys=True))


if __name__=="__main__":main()
