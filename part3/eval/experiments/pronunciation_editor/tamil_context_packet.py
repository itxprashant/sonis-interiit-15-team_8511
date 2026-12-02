"""Make a source-only MuRIL context packet and a separate local role ledger."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.experiments.pronunciation_editor.tamil_full_frontend import fingerprint
from frontend.experiments.pronunciation_editor.tamil_reader_support import TRAIN
from frontend.experiments.pronunciation_editor.tamil_reader_union import (
    context,
    proposals,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.rng import rng_for

from .tamil_evidence_audit import FRESH, STRESS
from .tamil_policy_actual import NAT
from .tamil_reader_report import TARGETS

CUES=(("வாசலின் கடவுச்சொல்","மீதமுள்ள இருக்கைகள்"),("பூட்டின் பாஸ்கோடு","அச்சிட்ட பக்கங்கள்"),
      ("கோப்பின் சுட்டெண்","நிலுவையிலுள்ள கோரிக்கைகள்"),("சீட்டின் வரிசையெண்","திரும்பிய பயணிகள்"))
FRAMES=("அட்டவணையில் {cue}: {n}.","பதிவில் {n} என்பது {cue}.","இப்போது {cue} {n} எனக் காட்டப்படுகிறது.")


def masked(text,a,b):
    left,right=context(text,a,b)
    key=" ".join(left+["[MASK]"]+right)
    if any(c.isdigit() for c in key) or key.count("[MASK]")!=1:
        raise ValueError("numeral leaked or missing target mask")
    return key


def build(pack,stress,control,natural,out):
    if out.exists():raise ValueError("new packet directory required")
    pins={pack/"train.jsonl":TRAIN,pack/"development.jsonl":TARGETS["development"],stress:STRESS,control:FRESH,natural:NAT}
    if any(sha(f)!=h for f,h in pins.items()):raise ValueError("prior inputs changed")
    ledger=[];used=set();old_ids=set()
    def add(group,sub,text,span,role,site,head=None):
        a,b=span;c=masked(text,a,b);digits=text[a:b]
        if not digits.isascii() or not digits.isdigit():raise ValueError("non-integer anchor")
        offered=any((p["a"],p["b"],p["type"])==(a,b,"integer") for p in proposals(text))
        ledger.append({"group": group,"subset": sub,"raw": text,"id": fingerprint(text),"span": [a,b],"context": fingerprint(c),
                           "masked": c,"want": role,"digits": digits,"offered": offered,"site": site,"head": head})
        return digits
    for k in ("train","development"):
        for r in read(pack/(k+".jsonl")):
            old_ids.add(r["id"])
            for t in r["targets"]:
                if t["role"] in ("Q","ID"):
                    used.add(int(add(k,r["stratum"],r["text"],t["bounds"],t["role"],r["id"]+":"+str(t["bounds"][0]))))
    for k,f in (("stress",stress),("neutral_control",control)):
        for r in read(f):
            old_ids.add(r["id"])
            used.add(int(add(k,r["family"],r["text"],r["span"],r["want"],r["id"])))
    for r in read(natural):
        for p in proposals(r["text"]):
            if p["type"]=="integer":
                add("natural","natural",r["text"],[p["a"],p["b"]],None,r["id"]+":"+str(p["a"]))
    rng=rng_for("tamil_semantic_cue_new_heads_v1");fresh=[]
    for pi,pair in enumerate(CUES):
        for fi,frame in enumerate(FRAMES):
            for n in range(4):
                while (num:=rng.randrange(111,9999)) in used:pass
                used.add(num);digits=str(num).zfill(5) if n%2==0 else str(num)
                for role,cue in zip(("ID","Q"),pair,strict=True):
                    left,right=frame.replace("{cue}",cue).split("{n}");raw=left+digits+right;i=fingerprint(raw);span=[len(left),len(left)+len(digits)]
                    if i in old_ids:raise ValueError("duplicate fresh raw")
                    old_ids.add(i);add("fresh","new_head",raw,span,role,i,cue.split()[-1])
                    fresh.append({"id": i,"text": raw,"span": span,"digits": digits,"role": role,"head": cue.split()[-1],"pair": pi,"frame": fi})
    n=Counter(r["group"] for r in ledger)
    if dict(n)!={"train":512,"development":576,"stress":144,"neutral_control":96,"natural":104,"fresh":96}:
        raise ValueError(str(n))
    inputs={r["context"]:r["masked"] for r in ledger};neutral_id=fingerprint("[MASK]");inputs[neutral_id]="[MASK]"
    train_keys=sorted({r["context"] for r in ledger if r["group"]=="train"}-{neutral_id})
    # Pilot requires no development text or labels.
    pick={neutral_id,*train_keys[:11]};out.mkdir(parents=True)
    for fname,ks in (("sources.jsonl",inputs),("pilot.jsonl",pick)):
        write(out/fname,[{"id": k,"text": inputs[k]} for k in sorted(ks)])
    write(out/"ledger.jsonl",ledger);write(out/"fresh.jsonl",fresh)
    report={"n": dict(n),"n_unique": len(inputs),"neutral": neutral_id,
                "hashes": {k:sha(out/k) for k in ("sources.jsonl","pilot.jsonl","ledger.jsonl","fresh.jsonl")}}
    write_json(out/"manifest.json",report);return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("pack","stress","control","natural","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();print(build(a.pack,a.stress,a.control,a.natural,a.out))
