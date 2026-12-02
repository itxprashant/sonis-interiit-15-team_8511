"""Prepare a small blinded text handoff for later Tamil Part 2 listening; no audio scoring."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.rng import rng_for


def build(d,out):
    if out.exists():raise ValueError("fresh handoff required")
    rep=d/"tamil_repair_actual_v1";cal=d/"tamil_calendar_actual_v1"
    rm=json.loads((rep/"report.json").read_text());cm=json.loads((cal/"report.json").read_text())
    files={"money":(rep/"natural.jsonl",rm["natural_sha"]),"decimals":(rep/"decimals.jsonl",rm["decimals_sha"]),
           **{k:(cal/k,v) for k,v in cm["evidence"].items()}}
    data={}
    for name,(p,h) in files.items():
        if sha(p)!=h:raise ValueError("prediction artifact changed")
        data[name]=read(p)
    pairs=[]
    def add(label,source,first,second,reason,kind):
        if not first or not second:raise ValueError("empty spoken text")
        pairs.append({"label": label,"source": source,"first": first,"second": second,"reason": reason,"kind": kind})
    money,=[r for r in data["money"] if r["changed"] and len(r["sites"])==2 and all(s["target"]["mutation"]=="original" and s["target"]["notation"]=="native" for s in r["sites"])]
    add("adjacent_corpus_amounts",money["raw"],money["before"],money["after"],"A full stop was synthesized from the next rupee abbreviation.","practical")
    day,=data["natural_changes.jsonl"]
    add("repeated_corpus_date",day["text"],day["before"],day["after"],"A source-written date noun should occur once.","practical")
    for i,w in enumerate(("ரூ. 2.125 கோடி","₹2.499 லட்சம்")):
        x,=[r for r in data["decimals"] if r["raw"]=="கட்டணம் "+w+"; முடிந்தது."]
        if (x["before_status"],x["after_status"])!=("wrong_value","correct"):raise ValueError("not a semantic precision contrast")
        add("precise_amount_"+str(i),x["raw"],x["before"],x["after"],"Independent inverse recovered INR "+x["truth"]+" only after correction.","practical")
    roles=data["year_roles.jsonl"]
    k=next(r["target"]["digits"] for r in roles if r["target"]["role"]=="ID" and r["arms"]["date_veto"]["status"]=="opposite_role")
    for role,old in (("ID","date_veto"),("year","whole_number_evidence")):
        r,=[t for t in roles if t["target"]["digits"]==k and t["target"]["role"]==role]
        add("same_value_"+role,r["source"],r["arms"][old]["plain"],r["arms"]["date_licensed"]["plain"],
            "Same four digits: this source calls for the "+role+" reading.","experimental")
    date_forms=data["date_matrix.jsonl"]
    for dayword in ("ஐந்தாம்","இருபத்திரண்டாம்"):
        x=next(r for r in date_forms if r["cohort"]=="date" and r["after"]!=r["expected"] and dayword in r["expected"].split())
        add("ordinal_"+dayword,x["source"],x["expected"],x["after"],"Both Tamil ordinals encode the same day; preference is unknown.","equivalent_styles")
    regular=next(r for r in data["decimals"] if r["cohort"]=="regular" and r["raw"].startswith("கட்டணம் ரூ. 2.") and r["before"]==r["after"])
    control=next(r for r in date_forms if r["cohort"]=="keep_repetition" and r["before"]==r["after"]==r["expected"])
    for tag,x,skey in (("ordinary_amount",regular,"raw"),("real_punctuation",control,"source")):
        add("equal_"+tag,x[skey],x["before"],x["after"],"Identical text: assessment consistency control.","identical")
    rng=rng_for("tamil_part2_audited_pairs_v1");rng.shuffle(pairs);public=[];key=[]
    for n,p in enumerate(pairs,1):
        pair=f"T{n:02d}";ab=["first","second"];rng.shuffle(ab)
        for pos,side in zip(("A","B"),ab,strict=True):
            public.append({"pair": pair,"position": pos,"text": p[side]})
        key.append(dict(pair=pair,first_position="AB"[ab.index("first")],second_position="AB"[ab.index("second")],
                        **{k:v for k,v in p.items() if k not in ("first","second")}))
    out.mkdir(parents=True)
    with (out/"blind_tts_inputs.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["pair","position","text"]);w.writeheader();w.writerows(public)
    write_json(out/"private_key.json",key)
    report={"pairs": len(pairs),"texts": len(public),"hash": sha(out/"blind_tts_inputs.csv"),"key_sha": sha(out/"private_key.json"),
                "generated_audio": 0,"listener_responses": 0,"source_receipts": {name:h for name,(p,h) in files.items()}}
    write_json(out/"manifest.json",report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--diagnostics",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();print(build(a.diagnostics,a.out))
