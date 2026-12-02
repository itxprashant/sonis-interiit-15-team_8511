"""Coverage only: give the existing single-number grammar each archived span boundary."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from dataset_generation.data.retrieval_research.build import digest
from dataset_generation.data.retrieval_research.supervision import read
from frontend.editor.facts import plans
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .role_mention_scope import VALIDATION


def supported(text,lang):
    try:return [p for p in plans(text,lang) if p["operation"]!="COPY"]
    except ValueError:return []


def bounds(words,start,end):
    if not (0<=start<end<=len(words)) or any(not w for w in words):raise ValueError("bad span boundaries")
    left=sum(len(w)+1 for w in words[:start]);right=left+len(" ".join(words[start:end]))
    return left,right


def audit(path):
    if path.name!="validation.jsonl" or sha(path)!=VALIDATION:raise ValueError("only the pinned exposed file")
    rows=read(path);counts=defaultdict(Counter);totals=Counter()
    if len(rows)!=600 or len({x["id"] for x in rows})!=600 or {x["split"] for x in rows}!={"validation"}:raise ValueError("not the exposed 600")
    for x in rows:
        txt=" ".join(x["words"]);l=x["lang"];a,b=bounds(x["words"],x["start"],x["end"]);span=txt[a:b]
        if digest(txt)!=x["raw_text_sha256"] or span!=x["orig"]:raise ValueError("archived boundary misalignment")
        whole=[p for p in supported(txt,l) if a<=p["start"]<p["end"]<=b]
        local=supported(span,l);number_ops={"DIGITS","QUANTITY"}
        def stats(pp,offset):
            for p in pp:
                i,j=p["start"]+offset,p["end"]+offset
                if not (a<=i<j<=b and txt[i:j]==span[i-a:j-a] and p["number"] in txt[i:j]):  # noqa: B023 - closure left as written (frozen study)
                    raise ValueError("candidate escapes its original source group")
            exact=[p for p in pp if p["start"]+offset==a and p["end"]+offset==b]  # noqa: B023 - closure left as written (frozen study)
            return {"any_edit": bool(pp),"exact_span": bool(exact),"both_roles": number_ops<={p["operation"] for p in pp},  # noqa: B023 - closure left as written (frozen study)
                        "money_anywhere": any(p["operation"]=="MONEY" for p in pp),"exact_money": any(p["operation"]=="MONEY" for p in exact)}
        old=stats(whole,0);new=stats(local,a);totals["mapped_local_candidates"]+=len(local)
        flags=dict(n=1,**{"whole_"+k:v for k,v in old.items()},**{"anchored_"+k:v for k,v in new.items()},
                   newly_reachable=new["any_edit"] and not old["any_edit"],lost_by_crop=old["any_edit"] and not new["any_edit"])
        for key in ("all","pair:"+x["pair"],"reading:"+l,"tag:"+x["tag"],x["pair"]+":tag:"+x["tag"]):
            for metric,val in flags.items():counts[key][metric]+=int(val)
    return dict(policy="supplied_span_anchor_coverage_v1",validation_sha256=VALIDATION,counts={k:dict(v) for k,v in sorted(counts.items())},
                **totals,boundaries="archived tagger-derived word span; supplied to the diagnostic, not predicted",
                inference_accuracy_measured=False,no_choice_or_audio_generated=True,natural_holdout_opened=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--validation",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();r=audit(a.validation)
    if a.out.exists():
        if json.loads(a.out.read_text())!=r:raise ValueError("existing bound differs")
    else:write_json(a.out,r)
    print(json.dumps({k:r["counts"][k] for k in ("all","pair:ta-en","reading:ta")},sort_keys=True))


if __name__=="__main__":main()
