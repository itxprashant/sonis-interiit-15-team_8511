"""Build the frozen 1,000-sentence Tamil numeric-role challenge without using model predictions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from decimal import Decimal
from pathlib import Path
from string import Formatter

from dataset_generation.data.retrieval_research.supervision import write
from shared.rng import rng_for

TOPICS = Path(__file__).with_name("tamil_1000_topics.tsv")
# Positive pairs share the digit string and frame. All other contexts are separate.
# A role marker inserts its value *and* records its exact source offsets.
SINGLE = (
    "{place} புதுப்பித்த பதிவில் {cue}: {n}.",
    "{place} உள்ள திரையில் {n} என்பது {cue} என்று தெரிகிறது.",
    "{place} இன்று {cue} என்ற இடத்தில் {n} என்று எழுதப்பட்டுள்ளது.",
    "{place} இறுதியாக உறுதி செய்த விவரம் இதுதான்: {cue} {n}.",
    "{place} நேற்று எழுதிய {n} என்ற மதிப்பு {cue} என்ற தலைப்புக்குக் கீழே உள்ளது.",
    "{place} கையெழுத்துப் பதிவேட்டைப் பார்த்தேன்; {cue} என்ற நிரலில் {n} உள்ளது.",
    "{place} அலுவலர் காட்டிய வரியில் {cue} எனக் குறிக்கப்பட்ட மதிப்பு {n}.",
    "{place} சரிபார்ப்பதற்காகச் சொல்கிறேன்: {n} என்பது இங்குள்ள {cue}.",
    "{place} update வந்ததும் பார்த்தேன்; {cue} என்று காட்டும் மதிப்பு {n}.",
    "{place} {cue} என்ற field-ல் {n} என்று தெரிகிறது.",
    "{place} இறக்குமதி செய்த report-இல் {n} என்பது {cue} என்ற தலைப்பின் கீழ் இருக்கிறது.",
    "{place} இப்போது வந்த message படி {cue}: {n}.",
)
DUAL = (
    "{place} {id_cue}: {i}; அடுத்த நெடுவரிசையில் {q_cue}: {q}.",
    "{place} {q_cue} என்ற நிரலில் {q} உள்ளது; அதே பதிவில் {id_cue} என்பது {i}.",
    "{place} முதலில் {i} என்பது {id_en}; ஆனால் இன்றைய {q_en} {q} எனக் காட்டப்பட்டுள்ளது.",
    "{place} புதிதாக வெளியான அறிக்கையில் {q_en}: {q}; தனி வரியில் {id_en}: {i}.",
)
KEEP = (
    ("neutral", "{place} இந்தப் பெட்டியில் {k} என்று மட்டும் தெரிகிறது; தலைப்பைக் காணவில்லை."),
    ("neutral", "{place} {k} என எழுதிய சீட்டு கிடைத்தது; எதைக் குறிக்கிறது என்று தெரியவில்லை."),
    ("negated", "{place} {k} என்பது {id_cue} அல்ல என்று மட்டும் கூறினார்கள்."),
    ("negated", "{place} {k} என்பது {q_cue} என்ற தகவலை அதிகாரி மறுத்தார்."),
    ("conflict", "{place} {k} என்பது {id_cue} அல்லது {q_cue} எனக் கூறுகிறார்கள்; எது சரி என்று தெளிவில்லை."),
    ("conflict", "{place} {id_en} என்றும் {q_en} என்றும் ஒரே {k} பற்றி முரண்பட்ட தகவல் வந்தது."),
    ("unbound", "{place} {id_cue} இன்னும் வெளியிடப்படவில்லை; பெயரில்லாத பெட்டியில் {k} என்று மட்டும் உள்ளது."),
    ("unbound", "{place} {q_en} பற்றிய report வரவில்லை; {k} என்று மட்டும் ஓர் unlabeled note வந்தது."),
)
TYPED = (
    ("year", "{place} பழைய குறிப்பேடு திறக்கப்பட்ட ஆண்டு {y} என்று ஆவணத்தில் உள்ளது."),
    ("year", "{place} பராமரிப்புத் திட்டம் தொடங்கிய வருடம் {y} எனப் பலகையில் எழுதப்பட்டுள்ளது."),
    ("money", "{place} பராமரிப்புக்காக {m} ஒதுக்கப்பட்டதாகச் செய்தி வந்தது."),
    ("money", "{place} அடுத்த கட்ட வேலைக்கான மதிப்பீடு {m} எனக் கணக்கில் காட்டப்பட்டுள்ளது."),
)


def fingerprint(s):
    return hashlib.sha256(s.encode()).hexdigest()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def skeleton(s):
    return re.sub(r"\d+", "#", " ".join(unicodedata.normalize("NFC", s).casefold().split()))


def author():
    with TOPICS.open(encoding="utf8", newline="") as f:
        topics = list(csv.DictReader(f, delimiter="\t"))
    if len({t["topic"] for t in topics}) != 25:
        raise ValueError("expected 25 semantic domains")
    rows = []
    # Unique numeric draws apart from deliberately matched role pairs; the model
    # cannot memorize the values since it never sees digits in its role features.
    drawn = set()
    for j,t in enumerate(topics):
        rng = rng_for("tamil_sentence_challenge_1000_v1", t["topic"])
        def number(slot, rng=rng):
            while True:
                # Short and long bare integers are supported by the editor.
                n = rng.randrange(105, 999) if slot%4==0 else rng.randrange(1003, 9876)
                v = str(n).zfill(5) if slot%2==0 else str(n)
                if v not in drawn:
                    drawn.add(v)
                    return v
        def emit(section, frame, template, tx, marked, pair="", style=None, t=t):
            text=""; gold=[]
            for lit,key,_,_ in Formatter().parse(template):
                text+=lit
                if key is None:
                    continue
                if key in marked:
                    value,record=marked[key]
                    a=len(text);text+=value
                    gold.append(dict(**record,bounds=[a,len(text)],written=value))
                else:
                    text+=tx[key]
            row={"id": fingerprint(text),"domain": t["topic"],"section": section,"frame": frame,
                     "matched_pair": pair,"language_style": style or ("ta-en" if re.search("[A-Za-z]",text) else "ta"),
                     "text": text,"targets": gold}
            rows.append(row)
        common={"place": t["place"],"id_cue": t["identifier"],"q_cue": t["quantity"],"id_en": t["identifier_en"],"q_en": t["quantity_en"]}
        def role(key,v):
            return (v,{"role": key,"digits": v})
        for k,template in enumerate(SINGLE):
            v=number(k)
            for tag,field in (("ID","identifier"),("Q","quantity")):
                cue=t[field+("_en" if k>=8 else "")]
                emit("single_"+tag.lower(),f"single_{k:02}",template,dict(common,cue=cue),{"n":role(tag,v)},f"{t['topic']}:single:{k}")
        for k,template in enumerate(DUAL):
            v=number(k+12)
            emit("dual",f"dual_{k}",template,common,{"i":role("ID",v),"q":role("Q",v)})
        for k,(family,template) in enumerate(KEEP):
            v=number(k+16)
            emit("keep",family+"_"+str(k),template,common,{"k":role("KEEP",v)})
        for k,(kind,template) in enumerate(TYPED):
            if kind=="year":
                v=str(1949+(j*3+k*23)%76)
                emit("year",f"year_{k}",template,common,{"y":role("YEAR",v)})
            else:
                # Pre-declare INR values as decimal facts; never use spoken text as gold.
                frac=("125","048","517","75","5")[(j+k)%5]
                coeff=f"{1+(j*7+k)%39}.{frac}"
                scale="crore" if (j+k)%2 else "lakh"
                native="கோடி" if scale=="crore" else "லட்சம்"
                value=("₹" if k==2 else "ரூ. ")+coeff+" "+native
                inr=Decimal(coeff)*(10_000_000 if scale=="crore" else 100_000)
                emit("money",f"money_{k}",template,common,{"m":(value,{"role": "MONEY","currency": "INR",
                     "mantissa": coeff,"scale": scale,"numerator": int(inr),"denominator": 1})})
    return rows


def build(out):
    rows=author()
    expected={"single_id": 300,"single_q": 300,"dual": 100,"keep": 200,"year": 50,"money": 50}
    if dict(Counter(r["section"] for r in rows))!=expected or len({r["id"] for r in rows})!=1000 or len({skeleton(r["text"]) for r in rows})!=1000:
        raise ValueError("duplicate wording or missing section")
    if any(r["text"][t["bounds"][0]:t["bounds"][1]]!=t["written"] for r in rows for t in r["targets"]):
        raise ValueError("authored target lost its source")
    rng_for("tamil_sentence_challenge_1000_v1","order").shuffle(rows)
    out.mkdir(parents=True,exist_ok=True)
    write(out/"sentences.jsonl",rows);write(out/"sources.jsonl",[{"id": r["id"],"text": r["text"]} for r in rows])
    # Standard spreadsheet format. Keep Unicode and all leading zeros in the JSON gold.
    csv_path=out/"sentences.csv"; fields=("id","domain","section","frame","language_style","matched_pair","text","targets")
    import io
    buf=io.StringIO(newline="");w=csv.DictWriter(buf,fieldnames=fields,lineterminator="\n");w.writeheader()
    for r in rows:
        w.writerow(dict(r,targets=json.dumps(r["targets"],ensure_ascii=False,sort_keys=True)))
    payload=buf.getvalue().encode("utf-8")
    if csv_path.exists() and csv_path.read_bytes()!=payload:
        raise ValueError("cannot overwrite a different CSV")
    csv_path.write_bytes(payload)
    return {"n": len(rows),"distinct_digit_masked_sentences": len({skeleton(r["text"]) for r in rows}),
                "domains": len({r["domain"] for r in rows}),"sections": expected,
                "styles": dict(Counter(r["language_style"] for r in rows)),"targets": dict(Counter(t["role"] for r in rows for t in r["targets"])),
                "hashes": {name:sha(out/name) for name in ("sentences.jsonl","sentences.csv","sources.jsonl")}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    print(json.dumps(build(p.parse_args().out),indent=2,ensure_ascii=False,sort_keys=True))
