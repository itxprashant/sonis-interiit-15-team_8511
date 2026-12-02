"""Matched numeral-script counterfactual using the original GPU-predicted money labels."""
import json
from collections import Counter, defaultdict
from pathlib import Path

from frontend.common.reading.pipeline import Frontend, detag

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_repair_result import amount_status


def run(prior,out):
    target=prior/"decimals.jsonl";receipt=json.loads((prior/"report.json").read_text())
    if out.exists() or sha(target)!=receipt["decimals_sha"] or receipt["after_job"]!="190716.cluster":
        raise ValueError("new output and actual prior A100 labels required")
    script=str.maketrans("0123456789","௦௧௨௩௪௫௬௭௮௯")
    rows=[];counts=defaultdict(Counter);fe=Frontend(None)
    for r in read(target):
        s=r["raw"];native=s.translate(script)
        if native==s or len(native.split())!=len(s.split()):raise ValueError("not a digit-script mutation")
        def render(text):return detag(fe.render_labels(text,"ta-en",r["labels"])[0])  # noqa: B023 - closure left as written (frozen study)
        base=render(s)
        if base!=r["after"]:raise ValueError("ordinary raw reply no longer reproduces GPU output")
        spoken=render(native);status,amount=amount_status({"plain": spoken},r["truth"]);c=counts[r["cohort"]]
        c["n"]+=1;c[status]+=1;c["same_full_text"]+=spoken==base
        rows.append({"source": native,"baseline": s,"got": spoken,"truth": r["truth"],"decoded": amount,"status": status,"identical": base==spoken})
    out.mkdir(parents=True);write(out/"decisions.jsonl",rows)
    rep={"prior_gpu": receipt["after_job"],"prior_decimals": sha(target),"counts": {k:dict(c) for k,c in counts.items()},
             "decisions_sha": sha(out/"decisions.jsonl"),"conditions": "fixed original predicted tags; Tamil numeral glyphs only; no new neural inference"}
    write_json(out/"report.json",rep);return rep


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--prior",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();print(run(a.prior,a.out))
