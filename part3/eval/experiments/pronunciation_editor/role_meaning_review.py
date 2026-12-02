"""Prepare a blind written check of the six exposed Hindi/Tamil constructions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from dataset_generation.data.pronunciation_editor.role_constructions import sha, verify
from dataset_generation.data.pronunciation_editor.role_frames import DEV
from dataset_generation.data.retrieval_research.supervision import write
from frontend.experiments.pronunciation_editor.role_study import PACK
from frontend.experiments.retrieval_research.campaign import write_json
from shared.rng import rng_for

POLICY="written_role_meaning_blind_v1"
COLUMNS=("item_id","source_text","reading","wording","notes")
INSTRUCTIONS="""Written meaning review — Hindi and Tamil

Review the sheet in your own language independently. Each line is a short
written context containing one number. Decide what the text instructs the
reader to do with that number. Enter one value in the reading column:
digits (read the individual digits, preserving any leading zeros);
quantity (read a numerical count, where leading zeros do not change its value);
unclear (more than one interpretation is reasonable); or other (explain).
For wording enter natural, awkward, or unsure. You can add a short correction
or an alternative interpretation in notes. Do not guess what an author or
model intended. An unclear reading is a valid answer.

Edit a copy of the sheet. Leave item IDs and sources intact. No recordings,
names, personal details or judgments of synthesized speech are requested.
"""


def sheet(lang,dev):
    selected=[]
    for i,family in enumerate(DEV):
        for order in (0,1):
            replicate=(i+order)%4;mutation=(i//2+order)%2
            c=next(c for c in dev if (c["lang"],c["family"],c["order"],c["replicate"])==(lang,family,order,replicate))
            for role in (0,1):
                r=c["rows"][2*role+mutation]
                uid=hashlib.sha256((POLICY+"|"+r["id"]).encode()).hexdigest()[:14]
                selected.append({"item_id": uid,"id": r["id"],"source_text": r["text"],"lang": lang,"family": family,"order": order,
                    "cell": c["id"],"target_role": r["target_operation"],"fact": r["target_fact"],"surface_format": r["format"]})
    rng=rng_for(POLICY,lang)
    for _ in range(2000):
        rng.shuffle(selected);positions={}
        for j,e in enumerate(selected):positions.setdefault(e["cell"],[]).append(j)
        if all(b-a>=3 for a,b in positions.values()):break
    else:raise ValueError("could not separate twins in the fixed blind sheet")
    if (Counter(e["target_role"] for e in selected)!={"DIGITS":12,"QUANTITY":12} or
            len({(e["family"],e["order"],e["target_role"]) for e in selected})!=24):
        raise ValueError("all families, both mention orders and intended readings required")
    return selected


def build(data,out):
    if sha(data/"manifest.json")!=PACK:raise ValueError("only the already exposed construction development pack is permitted")
    cells=verify(data)["dev"];sheets={l:sheet(l,cells) for l in ("hi","ta")}
    rows=[r for rr in sheets.values() for r in rr]
    if len({r["item_id"] for r in rows})!=48:raise ValueError("ambiguous reviewer key")
    out.mkdir(parents=True,exist_ok=False);review=out/"reviewer";review.mkdir()
    (review/"instructions.txt").write_text(INSTRUCTIONS,encoding="utf-8")
    for lang,records in sheets.items():
        f=review/(lang+".tsv")
        with f.open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,delimiter="\t",fieldnames=COLUMNS,lineterminator="\n")
            writer.writeheader()
            for r in records:writer.writerow({k:r[k] for k in COLUMNS[:2]})
        with f.open(encoding="utf-8",newline="") as stream:
            reader=csv.DictReader(stream,delimiter="\t");actual=list(reader)
            if tuple(reader.fieldnames)!=COLUMNS or [e["item_id"] for e in actual]!=[e["item_id"] for e in records] or any(
                    e["source_text"]!=r["source_text"] or any(e[k] for k in COLUMNS[2:]) for e,r in zip(actual,records,strict=True)):
                raise ValueError("reviewer sheet exposed answers or changed the source")
    write(out/"organizer/key.jsonl",rows)
    receipt={"policy": POLICY,"source_manifest_sha256": PACK,"scored_model_outputs_read": False,
        "n_per_language": {l:len(rr) for l,rr in sheets.items()},"uses_only_exposed_development": True,"reviewer_responses": 0,
        "audio_generated": False,"not_a_listening_test": True,"files": {str(f.relative_to(out)):sha(f) for f in sorted(out.glob("*/*")) if f.is_file()}}
    write_json(out/"organizer/manifest.json",receipt);return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args();print(json.dumps(build(a.data,a.out),sort_keys=True))


if __name__=="__main__":main()
