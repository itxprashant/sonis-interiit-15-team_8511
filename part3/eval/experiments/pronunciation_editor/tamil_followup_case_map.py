"""Bind concrete opposite-role follow-up outputs without registering valid alternatives."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read
from frontend.common.reading.verbalisers import tamil as ta
from frontend.experiments.pronunciation_editor.tamil_reader_union import render
from frontend.experiments.retrieval_research.llm import sha

from .tamil_calendar_result import ARMS as CALENDAR_ARMS
from .tamil_calendar_result import role_status
from .tamil_reader_report import FROZEN_MODEL, ROLE_SOURCE, TARGETS, bind, verdict


def run(root):
    camp=root/"outputs/retrieval_research";d=camp/"diagnostics";pack=root/"dataset_generation/data/pronunciation_editor/out/tamil_reader_roles_v1"
    saved=d/"tamil_calendar_actual_v1/followup_case_map.json";cases=root/"docs/wrong_cases.md"
    cal=d/"tamil_calendar_actual_v1/year_roles.jsonl";role=d/"tamil_date_handoff_roles_v1/decisions.jsonl"
    cm=json.loads((cal.parent/"report.json").read_text());rm=json.loads((role.parent/"report.json").read_text())
    model=d/"tamil_reader_fit_v1/model.json"
    if (sha(cal)!=cm["evidence"][cal.name] or sha(role)!=rm["decisions_sha"] or sha(model)!=FROZEN_MODEL
            or sha(pack/"development.jsonl")!=TARGETS["development"]):
        raise ValueError("audited and pinned results required")
    m=json.loads(model.read_text());m["support"]=json.loads((d/"tamil_reader_fit_v1/support.json").read_text())
    _,base,_=bind(camp/"runs/tamil_practical_reader_full_01",pack/"sources.jsonl",ROLE_SOURCE)
    raw_cal=read(cal);reviews={r["id"]:r for r in read(role)}
    groups=defaultdict(dict)
    for r in read(pack/"development.jsonl"):
        for arm in ("evidence_only","evidence_agreement","date_veto","date_licensed"):
            out=render(r["text"],base[r["id"]],arm,m)
            if out["plain"]!=reviews[r["id"]]["arms"][arm]["plain"]:raise ValueError("full role output drift")
            for t in r["targets"]:
                if t["role"] not in ("ID","Q"):continue
                status,got=verdict(r["text"],out,t)
                if status=="opposite_role":
                    want=ta.digits(t["digits"]) if t["role"]=="ID" else ta.cardinal(int(t["digits"]))
                    key=(r["text"],got,want)
                    groups[key][f'role:{arm}:{r["id"]}:{t["bounds"][0]}']=t["role"]
    gpu={r["id"]:r for r in read(camp/"runs/tamil_practical_calendar_full_01/out/frontend.jsonl")}
    for r in raw_cal:
        t=r["target"]
        for arm in CALENDAR_ARMS:
            out=render(r["source"],gpu[r["id"]],arm,m)
            status,got=role_status(r["source"],out,t)
            if status!=r["arms"][arm]["status"] or out["plain"]!=r["arms"][arm]["plain"]:raise ValueError("calendar score drift")
            if status=="opposite_role":
                want=ta.digits(t["digits"]) if t["role"]=="ID" else ta.cardinal(int(t["digits"]))
                groups[r["source"],got,want][f'calendar:{arm}:{r["id"]}:{t["bounds"][0]}']=t["role"]
    from .tamil_case_registry import register
    return register(camp,cases,saved,groups,{"role_sha": sha(role),"calendar_sha": sha(cal)},
                    title="Tamil evidence and date handoff controls (190713, 190741)",date="2026-11-18")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True)
    r=run(p.parse_args().root.resolve());print({k:x for k,x in r.items() if k!="bindings"})
