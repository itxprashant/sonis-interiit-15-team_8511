"""Check Tamil read-out amounts by independently decoding their actual spoken words."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from frontend.common.reading.pipeline import Frontend, detag

from dataset_generation.data.retrieval_research.supervision import write
from frontend.common.reading.parse import parse_fact
from frontend.common.reading.readings import canonical
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

# Independent small vocabulary for the authored 0..7 coefficient probes.
DIGITS=dict(zip(["பூஜ்யம்", "ஒன்று", "இரண்டு", "மூன்று", "நான்கு", "ஐந்து", "ஆறு", "ஏழு", "எட்டு", "ஒன்பது"],"0123456789",strict=True))
SCALE={"லட்சம்":100_000,"கோடி":10_000_000}
HALVES={"அரை":"0.5","ஒன்றரை":"1.5","இரண்டரை":"2.5","ஏழரை":"7.5"}
REGULAR=("","5","25","75","10","01")
PRECISE=("125","005","499","501","995","999","009","001","0049","0001","2499","7501")


def decode_words(spoken):
    words=spoken.split()
    if len(words)<3 or words[-1]!="ரூபாய்" or words[-2] not in SCALE:
        return None
    stem=words[:-2]
    if len(stem)==1 and stem[0] in HALVES:
        n=Decimal(HALVES[stem[0]])
    else:
        integer={**DIGITS,"ஒரு":"1"}.get(stem[0])
        if integer is None:return None
        frac=""
        if len(stem)>1:
            if len(stem)<3 or stem[1]!="புள்ளி" or any(x not in DIGITS for x in stem[2:]):return None
            frac="."+"".join(DIGITS[x] for x in stem[2:])
        n=Decimal(integer+frac)
    return n*SCALE[words[-2]]


def run(out):
    if out.exists():raise ValueError("use a new result directory")
    result=[];metrics={}
    fe=Frontend(None)
    for name,fracs in (("precision",PRECISE),("regular",REGULAR)):
        c=Counter()
        for ip in (0,1,2,7):
            for frac in fracs:
                amount=str(ip)+("."+frac if frac else "")
                for scale,mult in SCALE.items():
                    for marker in ("ரூ. ","₹"):
                        written=marker+amount+" "+scale;truth=Decimal(amount)*mult
                        spec=parse_fact("AMT",written)
                        if not spec or Decimal(str(spec["v"]))*mult!=truth:
                            raise ValueError("sample not exactly represented by the input parser")
                        full="கட்டணம் "+written+"; முடிந்தது."
                        labels=["TA","B-MONEY.ta"]+["I-MONEY.ta"]*(len(written.split())-1)+["TA"]
                        cells={}
                        for mode in ("reader","full_with_supplied_tags"):
                            got=err=value=None
                            try:
                                if mode=="reader":
                                    got=canonical(spec,"ta");value=decode_words(got)
                                else:
                                    tagged,_=fe.render_labels(full,"ta-en",labels);got=detag(tagged)
                                    left,right="கட்டணம் ","; முடிந்தது."
                                    if got.startswith(left) and got.endswith(right):value=decode_words(got[len(left):-len(right)])
                            except (ValueError,IndexError,ArithmeticError) as e:err=type(e).__name__+": "+str(e)
                            status="crash" if err else "unverified" if value is None else "correct" if value==truth else "wrong_value"
                            cells[mode]={"spoken": got,"error": err,"decoded": str(value) if value is not None else None,"status": status}
                            c[mode+":"+status]+=1
                        result.append({"cohort": name,"input": full,"expected_amount": str(truth),"currency": "INR","cells": cells})
                        c["n"]+=1
        metrics[name]=dict(c)
    out.mkdir(parents=True);write(out/"decisions.jsonl",result)
    res={"policy": "tamil_decimal_spoken_inverse_v1","counts": metrics,"hash": sha(out/"decisions.jsonl"),
             "descriptions": "authored amounts, rule reader plus full no-fallback renderer with supplied tags; no inferred tags or listening"}
    write_json(out/"report.json",res);return res


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    print(json.dumps(run(p.parse_args().out),ensure_ascii=False))
