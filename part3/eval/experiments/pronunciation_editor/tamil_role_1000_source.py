"""Measure the frozen selectors' choices without mistaking abstention for a spoken error."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_reader_report import FROZEN_MODEL
from .tamil_role_1000_packet import GOLD
from .tamil_role_1000_report import selector


def run(camp):
    diag=camp/"diagnostics";p=diag/"tamil_role_1000_v1";f=diag/"tamil_role_1000_features_v1";o=diag/"tamil_role_1000_source_v1"
    m=diag/"tamil_reader_fit_v1/model.json"
    if (sha(p/"sentences.jsonl")!=GOLD or sha(m)!=FROZEN_MODEL or
        sha(f/"predictions.jsonl")!=json.loads((f/"report.json").read_text())["predictions_sha"]):
        raise ValueError("unbound source choices")
    model=json.loads(m.read_text());scores={r["id"]:r for r in read(f/"predictions.jsonl")}
    summary=defaultdict(lambda:defaultdict(Counter));sites=[]
    for r in read(p/"sentences.jsonl"):
        for t in r["targets"]:
            if t["role"] not in ("ID","Q","KEEP"):continue
            a,b=t["bounds"];c0={}
            for k in ("char_agree","mask","mask_agree"):
                chosen,pr=selector(k,r["text"],a,b,model,scores)
                scopes=[t["role"],"keep" if t["role"]=="KEEP" else "explicit","style:"+r["language_style"]]
                if t["role"]=="KEEP":scopes.append("keep:"+r["frame"].rsplit("_",1)[0])
                outcome=(("held" if chosen is None else "unsupported") if t["role"]=="KEEP" else
                         "abstained" if chosen is None else "correct" if chosen==t["role"] else "opposite")
                for s in scopes:summary[s][k][outcome]+=1
                c0[k]={"role": chosen,"probability_quantity": pr,"outcome": outcome}
            sites.append({"id": r["id"],"bounds": t["bounds"],"want": t["role"],"choices": c0})
    write(o/"choices.jsonl",sites)
    report={"n_positive_sites": 800,"n_keep_sites": 200,"source_only": True,"full_render_measured": False,
                "counts": {s:{a:dict(c) for a,c in ss.items()} for s,ss in summary.items()},
                "gold_sha": GOLD,"features_sha": sha(f/"predictions.jsonl"),"choices_sha": sha(o/"choices.jsonl")}
    write_json(o/"report.json",report);return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--campaign",required=True,type=Path)
    r=run(p.parse_args().campaign);print(r["counts"]["explicit"],r["counts"]["keep"])
