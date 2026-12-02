"""Measure experimental reader policy edits in the actual final Tamil replies."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.experiments.pronunciation_editor.tamil_reader_support import fit_support
from frontend.experiments.pronunciation_editor.tamil_reader_union import (
    DATE_HANDOFF,
    EVIDENCE,
    WHOLE,
    part_of_digit_group,
    render,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_reader_reach import calendar
from .tamil_reader_report import FROZEN_MODEL, ROLE_SOURCE, TARGETS, bind, verdict

NAT = "80414f8a89b9352b144fadd595d6b3398d627ec5d0f2d66abd05e0a8109c8c0c"
ARMS = ("money","fixed","word","subword","head_only","supported") + EVIDENCE + tuple(WHOLE)


def run(a):
    if a.out.exists() or sha(a.model) != FROZEN_MODEL:
        raise ValueError("frozen model and fresh output required")
    natural = a.study == "natural"
    texts, base, meta = bind(a.run, a.sources, NAT if natural else ROLE_SOURCE)
    if meta["git_sha"][:7] != ("0c81136" if natural else "b24d345"):
        raise ValueError("unrecognized practical model snapshot")
    m = json.loads(a.model.read_text())
    m["support"] = json.loads(a.support.read_text())
    if m["support"] != fit_support(a.role_pack / "train.jsonl", m["phrases"]):
        raise ValueError("unrecognized support index")
    gold = {}
    if not natural:
        for k in ("development","guards"):
            f = a.role_pack / (k+".jsonl")
            if sha(f) != TARGETS[k]:
                raise ValueError("gold changed")
            gold.update({r["id"]:r for r in read(f)})
        if {k:v["text"] for k,v in gold.items()} != texts:
            raise ValueError("gold does not describe this packet")
    stats = defaultdict(lambda: defaultdict(Counter))
    proofrows, results = [], []
    for i, raw in texts.items():
        reference = render(raw,base[i],"money",m)
        sites = {} if natural else {tuple(t["bounds"]):t for t in gold[i]["targets"]}
        bucket = "natural" if natural else gold[i]["stratum"]
        record = {"id": i, "stratum": bucket, "arms": {}}
        for arm in ARMS + (DATE_HANDOFF if a.date_handoff else ()):
            out = reference if arm=="money" else render(raw,base[i],arm,m)
            c = Counter(replies=1, changed_vs_money=int(reference["plain"]!=out["plain"]))
            events = []
            for d in out["decisions"]:
                if d["offer"]!="integer":
                    continue
                l,r = d["bounds"]
                flagged = []
                if calendar(raw,l,r): flagged.append("year")
                if part_of_digit_group(raw,l,r): flagged.append("digit_block")
                s = d["status"]
                c["sites"] += 1; c["decision:"+s] += 1
                for k in flagged:
                    c[k+":sites"] += 1; c[k+":"+s] += 1
                    if d["role"]: c[k+":"+d["role"]+":"+s] += 1
                if d["role"] or flagged:
                    events.append({"bounds": [l,r],"markers": flagged,"role": d["role"],"status": s})
            if c["changed_vs_money"] and not c.get("decision:replaced"):
                raise ValueError("output changed outside integer intervention")
            integer = []
            for t in sites.values():
                status, _got = verdict(raw,out,t)
                c[t["role"]+":"+status] += 1
                if t["role"] in ("ID","Q"):
                    integer.append(status)
            if integer:
                if len(integer)!=2: raise ValueError("must evaluate both integer targets")
                c["both_integer_roles"] += all(s=="proved" for s in integer)
            record["arms"][arm]={"changed": bool(c["changed_vs_money"]), "plain": out["plain"], "events": events,
                                     "both": bool(c["both_integer_roles"]) if integer else None}
            stats[bucket][arm].update(c)
            if integer: stats["all_roles"][arm].update(c)
        if natural and any(e["markers"] for e in record["arms"]["money"]["events"]):
            proofrows.append({"id": i, "reference": reference["plain"],
                                  "arms": {k:r for k,r in record["arms"].items() if r["events"]}})
        results.append(record)
    if natural and stats["natural"]["money"]["sites"]!=104:
        raise ValueError("missing natural proposals")
    a.out.mkdir(parents=True)
    write(a.out/"decisions.jsonl",results)
    if natural:
        write(a.out/"calendar_and_digit_blocks.jsonl",proofrows)
    pairs = {}
    if not natural:
        for arm in EVIDENCE+tuple(WHOLE):
            both = [(r["arms"][arm]["both"],r["arms"]["subword"]["both"]) for r in results if r["stratum"]!="guard"]
            pairs[arm+"-subword"] = {"n": len(both),"fixed": sum(a and not b for a,b in both),"regressed": sum(b and not a for a,b in both)}
        if a.date_handoff:
            for arm in DATE_HANDOFF:
                both = [(r["arms"][arm]["both"], r["arms"]["whole_number_evidence"]["both"])
                        for r in results if r["stratum"] != "guard"]
                pairs[arm+"-whole_number_evidence"] = {"n": len(both), "fixed": sum(a and not b for a,b in both),
                                                          "regressed": sum(b and not a for a,b in both)}
    result = {"study": a.study, "job": meta["job_id"], "source_sha": meta["source_sha256"], "predictions_sha": meta["predictions_sha256"],
                  "decisions_sha": sha(a.out/"decisions.jsonl"), "model_sha": FROZEN_MODEL,
                  "counts": {s:{k:dict(c) for k,c in arm.items()} for s,arm in stats.items()}, "both_role_contrasts": pairs,
                  "listener_ratings": 0, "broad_natural_accuracy_estimated": False}
    write_json(a.out/"report.json",result)
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date-handoff",action="store_true")
    p.add_argument("--study",choices=("natural","role"),required=True)
    for k in ("role-pack","run","sources","model","support","out"):
        p.add_argument("--"+k,type=Path,required=True)
    result=run(p.parse_args())
    for arm,c in result["counts"]["natural" if result["study"]=="natural" else "all_roles"].items():
        print(arm,{k:c.get(k,0) for k in ("changed_vs_money","decision:replaced","year:ID:replaced","digit_block:ID:replaced","both_integer_roles")})
