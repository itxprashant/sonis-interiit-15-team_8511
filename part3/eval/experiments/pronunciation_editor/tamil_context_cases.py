"""Register proved source/role mistakes from the complete contextual comparison."""
import json
from collections import defaultdict
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read
from frontend.common.reading.verbalisers import tamil as ta
from frontend.experiments.retrieval_research.llm import sha

from .tamil_case_registry import register
from .tamil_reader_report import integer_forms, surface


def run(root):
    camp=root/"outputs/retrieval_research";d=camp/"diagnostics/tamil_context_actual_v1";r=json.loads((d/"report.json").read_text())
    path=d/"opposite_role.jsonl";groups=defaultdict(dict)
    if sha(path)!=r["files"][path.name]:raise ValueError("expected exact checked wrong readings")
    whole={t["id"]:t for t in read(d/"whole_replies.jsonl")}
    if sha(d/"whole_replies.jsonl")!=r["files"]["whole_replies.jsonl"]:raise ValueError("wrong full-reply receipt")
    for t in read(path):
        if t["cohort"] not in ("fresh","development") or whole[t["id"]]["cohort"]!=t["cohort"]: raise ValueError("not a source-labeled case")
        e,=[x for x in whole[t["id"]]["arms"][t["arm"]]["sites"] if x["bounds"]==t["span"]]
        a,b=t["span"];digs=t["digits"];role=t["role"];got=t["got"];forms=integer_forms(digs)
        if not (e["status"]=="opposite_role" and e["got"]==got and e["role"]==role and t["source"][a:b]==digs and
                surface(got) in forms["Q" if role=="ID" else "ID"] and surface(got) not in forms[role]):raise ValueError("wrong-site certificate failed")
        want=ta.digits(digs) if role=="ID" else ta.cardinal(int(digs))
        groups[t["source"],got,want][f'{t["cohort"]}:{t["arm"]}:{t["id"]}:{a}']=role
    return register(camp,root/"docs/wrong_cases.md",d/"case_map.json",groups,{"readings_sha": sha(path)},
                    title="Frozen MuRIL Tamil contextual role comparison",date="2026-11-19")


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True)
    r=run(p.parse_args().root.resolve());print({k:v for k,v in r.items() if k!="bindings"})
