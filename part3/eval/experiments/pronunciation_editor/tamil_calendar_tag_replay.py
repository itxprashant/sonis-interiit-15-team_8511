"""Replay the corrected native date boundary, keeping observed GPU spellings elsewhere."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from inspect import getsource
from pathlib import Path

from frontend.common.reading.pipeline import detag

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.experiments.pronunciation_editor.tamil_full_frontend import rejoin
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_calendar_result import POST, PRE, TARGET
from .tamil_policy_actual import NAT
from .tamil_reader_report import bind
from .tamil_repair_result import replay


def _worker():
    import json
    import sys
    from pathlib import Path

    import frontend.common.reading.pipeline as m
    if not Path(m.__file__).resolve().is_relative_to(Path.cwd()):
        raise ValueError("renderer import outside checkout")
    fe = m.Frontend(None)
    rows = []
    for r in json.load(sys.stdin):
        trace = {}
        tagged, _ = fe.render_labels(r["raw"], "ta-en", r["labels"], trace=trace)
        rows.append({"id": r["id"], "items": trace["source_items"], "plain": m.detag(tagged)})
    print(json.dumps(rows, ensure_ascii=False))


def trace_at(wt, commit, data):
    if subprocess.check_output(["git","rev-parse","HEAD"],cwd=wt,text=True).strip()!=commit:
        raise ValueError("incorrect worktree")
    subprocess.run(["git","diff","--quiet",commit,"--","frontend/regex_based"],cwd=wt,check=True)
    result=subprocess.run([sys.executable,"-c",getsource(_worker)+"\n_worker()"],cwd=wt,
                          input=json.dumps(data),capture_output=True,text=True,check=True)
    return {r["id"]:r for r in json.loads(result.stdout)}


def run(a):
    if a.out.exists() or sha(a.pack/"targets.jsonl")!=TARGET:
        raise ValueError("new results and pinned source targets required")
    raw, gpu, rr=bind(a.prior_run,a.prior_sources,NAT)
    if rr["git_sha"]!=PRE:
        raise ValueError("incorrect baseline")
    jobs=[{"id": i,"raw": s,"labels": gpu[i]["word_labels"]} for i,s in raw.items()]
    before=trace_at(a.old_checkout,PRE,jobs);after=trace_at(a.new_checkout,POST,jobs)
    counts=Counter(); records=[]
    def span(g):
        return g["start"],g["end"],g["kind"]
    for i,s in raw.items():
        old,new,actual=before[i]["items"],after[i]["items"],gpu[i]["items"]
        if list(map(span,old))!=list(map(span,actual)) or len(set(map(span,old)))!=len(old):
            raise ValueError("baseline item boundaries differ from previous CUDA output")
        pairs={span(x):(x,y) for x,y in zip(old,actual,strict=True)}
        retained=set();parts=[]
        for x in new:
            key=span(x)
            if key in pairs and pairs[key][0]==x:
                parts.append(pairs[key][1]);retained.add(key)
            else:
                if re.search("[a-zA-Z]",s[x["start"]:x["end"]]) or x["kind"] not in ("DATE.ta","ta"):
                    raise ValueError("new item would need unknown actual transliteration")
                parts.append(x)
        for key,(x,y) in pairs.items():
            if key not in retained and (x!=y or re.search("[a-zA-Z]",s[x["start"]:x["end"]])):
                raise ValueError("changed old item has a different GPU realization")
        result=detag(rejoin(parts));prior=gpu[i]["plain"];changed=prior!=result
        if changed and (s.count("தேதி")!=1 or prior.count("தேதி தேதி")!=1 or prior.replace("தேதி தேதி","தேதி",1)!=result):
            raise ValueError("unexpected difference beyond the written ordinal noun")
        counts["n"]+=1;counts["changed"]+=changed
        records.append({"id": i, "plain": result, "changed": changed})
    matrix=read(a.pack/"targets.jsonl")
    texts={r["id"]:r["text"] for r in read(a.pack/"sources.jsonl")}
    testjobs=[];mc={}
    for t in matrix:
        if t["cohort"]=="year_role":continue
        s=texts[t["id"]];words=s.split()
        first=int(words[0]=="அறிவிப்பு:")
        day=next(k for k,v in enumerate(words) if re.match(r"\d+(?:ஆம்|ம்)",v))
        labels=["TA"]*len(words);labels[first]="B-DATETIME.ta"
        for k in range(first+1,day+1):labels[k]="I-DATETIME.ta"
        testjobs.append({"id": t["id"],"raw": s,"labels": labels});mc[t["id"]]=t
    b=replay(a.old_checkout,PRE,testjobs);a2=replay(a.new_checkout,POST,testjobs)
    mcounts={}
    for i,t in mc.items():
        c=mcounts.setdefault(t["cohort"],Counter());c["n"]+=1
        c["before_exact"]+=b[i]["plain"]==t["expected"];c["after_exact"]+=a2[i]["plain"]==t["expected"]
    a.out.mkdir(parents=True);write(a.out/"natural_replay.jsonl",records)
    result={"prior_gpu": rr["job_id"],"prior_gpu_sha": rr["predictions_sha256"],"same_inferred_tags_natural": dict(counts),
                "deliberately_supplied_single_date_span": {k:dict(c) for k,c in mcounts.items()},
                "natural_replay_sha": sha(a.out/"natural_replay.jsonl"), "new_raw_gpu_inference": False}
    write_json(a.out/"report.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("prior-run","prior-sources","pack","old-checkout","new-checkout","out"):
        p.add_argument("--"+k,type=Path,required=True)
    print(json.dumps(run(p.parse_args()),indent=2))
