"""Count source-only pointer eligibility on separately stored, already-exposed raw validation replies."""
from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from dataset_generation.data.pronunciation_editor.role_frames import ROLES
from dataset_generation.data.retrieval_research.build import digest
from dataset_generation.data.retrieval_research.supervision import read
from frontend.editor.facts import atoms
from frontend.experiments.pronunciation_editor.role_mentions import locate
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

VALIDATION="927639bb742cfd4599d5356c96adac5970469286699b0555b38ad803af639bbb"


def audit(file):
    if file.name!="validation.jsonl" or sha(file)!=VALIDATION:raise ValueError("only the previously exposed validation file")
    rows=read(file)
    if len(rows)!=600 or len({x["id"] for x in rows})!=600 or {x["split"] for x in rows}!={"validation"}:
        raise ValueError("previous 600 source records required")
    counters=defaultdict(Counter);unique={};fingerprints={}
    for x in rows:
        text=" ".join(x["words"])
        if digest(text)!=x["raw_text_sha256"] or " ".join(x["words"][x["start"]:x["end"]])!=x["orig"]:
            raise ValueError("source reconstruction failed")
        f=x["raw_text_sha256"];unique.setdefault((x["pair"],f),{"text": text,"langs": set()})["langs"].add(x["lang"])
        if x["reply_id"] in fingerprints and fingerprints[x["reply_id"]]!=f:raise ValueError("source ID collision")
        fingerprints[x["reply_id"]]=f
        for name in ("spans:all","spans:pair:"+x["pair"],"spans:reading:"+x["lang"]):
            record(counters[name],text,{x["lang"]})
    for (pair,_),rec in unique.items():
        for name in ("unique_replies:all","unique_replies:pair:"+pair):
            record(counters[name],rec["text"],rec["langs"])
    return {"policy": "raw_validation_mention_scope_v1","validation_sha256": VALIDATION,"observed_reply_ids": len(fingerprints),
                "counts": {n:dict(v) for n,v in sorted(counters.items())},"wording": "previously exposed raw validation text; not TTS input after transliteration",
                "raw_source_only": True,"no_new_predictions": True,"no_quality_estimated": True,"natural_holdout_opened": False}


def record(c,text,langs):
    matched={l for l in ROLES if locate(text,l)}
    folded=unicodedata.normalize("NFC",text).casefold()
    # Generous upper bound: ignore boundaries, role order, duplicates and parser limits.
    # Includes code-switched labels from different supported languages as well.
    present=[any(unicodedata.normalize("NFC",role[i]).casefold() in folded for role in ROLES.values()) for i in range(2)]
    n=sum(a["kind"]=="number" for a in atoms(text))
    flags={"n": 1,"at_least_two_numeric_anchors": n>=2,"one_numeric_anchor": n==1,
               "actual_eligible": bool(matched&langs),"eligible_with_any_language": bool(matched),
               "any_identifier_literal": present[0],"any_quantity_literal": present[1],"both_even_with_generous_crosslanguage_match": all(present)}
    for k,v in flags.items():c[k]+=int(v)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--validation",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();r=audit(a.validation)
    if a.out.exists():
        if json.loads(a.out.read_text())!=r:raise ValueError("previous scope audit differs")
    else:write_json(a.out,r)
    print(json.dumps(r["counts"],sort_keys=True))


if __name__=="__main__":main()
