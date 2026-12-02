"""Check placed text in final Tamil replies, allowing multiple source-faithful readings."""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

import numpy as np
from frontend.common.reading.pipeline import detag

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.common.reading.tags import identifier
from frontend.common.reading.verbalisers import english as en
from frontend.common.reading.verbalisers import tamil as ta
from frontend.experiments.pronunciation_editor.tamil_full_frontend import (
    fingerprint,
    rejoin,
    sources,
)
from frontend.experiments.pronunciation_editor.tamil_reader_union import (
    ARMS,
    FOLLOWUP,
    render,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.rng import rng_for

FROZEN_MODEL = "d71af7c557b2d5fbe6c4e1d83117c5b777aa05c14fd439e0ef7fbf7339a46e69"
ROLE_SOURCE = "e7d87dc800fd19d141ba980b6780f9e35241955c8d551449d99c37647e7e01e5"
MONEY_SOURCE = "3babea1771d010dbce38684d3c8461529c5ad82233225b54571a68c6aa5acb25"
TARGETS = {"development":"080c7ed70681ec796ce35e667198e8b466eb9ea716606d72ff10e1fda80b6695",
           "guards":"c5f854527f60649995305211fc6b1d7990d532e05f67c440131624b2c2cdb69e",
           "natural":"703933c4a731465b8e904f4e5160a9697d28dd127195efa0d90f8054d46a8198"}


def obj(path):
    return json.loads(path.read_text())


def surface(s):
    # General punctuation within an amount, sign, scale or digit group is
    # never removed. Only incidental sentence marks at the outside are trimmed.
    return " ".join(unicodedata.normalize("NFC",s).casefold().strip(" \t\n.,;:!?।…“”‘’\"'()[]{}«»").split())


def locate_output(raw, out, span):
    """Prove offsets in the actual complete output; decline if markers change its text."""
    a,b=span;items=out["items"]
    ix=[i for i,p in enumerate(items) if p["start"]<b and p["end"]>a]
    if not ix or items[ix[0]]["start"]>a or items[ix[-1]]["end"]<b:
        return None
    start,end="⟦","⟧"
    if any(c in out["plain"] or c in raw for c in (start,end)):
        raise ValueError("audit marker collision")
    marked=[dict(z,part=list(z["part"])) for z in items]
    marked[ix[0]]["part"][1]=start+marked[ix[0]]["part"][1]
    marked[ix[-1]]["part"][1]+=end
    variant=detag(rejoin(marked))
    if variant.count(start)!=1 or variant.count(end)!=1 or variant.replace(start,"").replace(end,"")!=out["plain"]:
        return None
    _,rem=variant.split(start);piece,_=rem.split(end)
    # If the tagger grouped an adjacent ordinary word with a fact, it may be
    # removed here only when it is present *verbatim* in the actual output.
    before=raw[items[ix[0]]["start"]:a];after=raw[b:items[ix[-1]]["end"]]
    if not piece.startswith(before) or not piece.endswith(after):
        return None
    return piece[len(before):len(piece)-len(after) if after else None]


@lru_cache(maxsize=4096)
def integer_forms(value):
    ids=identifier.variants(value)+[ta.digits(value),en.digits(value)]
    q={en.cardinal(int(value)),ta.cardinal(int(value))}
    # The ordinary project renderer may return a spaced English hundred with "and".
    q.update(x.replace(" hundred "," hundred and ") for x in list(q) if " hundred " in x)
    return {"Q":{surface(x) for x in q},
            "ID":{surface(x) for x in ids if not re.search(r"[ऀ-ॿ\d]",x)}}


@lru_cache(maxsize=1024)
def money_forms(amount, sc, num, den):
    k={"கோடி":10_000_000,"லட்சம்":100_000}[sc]
    n=Decimal(amount.replace(",",""))
    if n*k!=Decimal(num)/Decimal(den):
        raise ValueError("money gold fails independent decimal check")
    scales=(sc,"crore" if k==10_000_000 else "lakh")
    # Build the decimal reading from the gold digits, not from the renderer
    # we're evaluating: the old renderer rounded 2.125 to 2.12 and 2.499 to 2.5.
    whole,_,frac=format(n,"f").partition(".");frac=frac.rstrip("0")
    coefficients=[ta.cardinal(int(whole)),en.cardinal(int(whole))]
    if frac:
        coefficients=[coefficients[0]+" புள்ளி "+ta.digits(frac),coefficients[1]+" point "+en.digits(frac)]
    if n % 1 in (Decimal(0),Decimal(".25"),Decimal(".5"),Decimal(".75")):
        coefficients+=ta.quantity(float(n))+en.quantity(float(n))
    cores={x+" "+s for x in coefficients for s in scales}
    if den==1:
        cores.update([ta.cardinal(num),en.cardinal(num)])
    return {surface(x) for c in cores for unit in ("rupees","ரூபாய்")
            for x in (c+" "+unit,unit+" "+c)}


def verdict(raw, out, t):
    value=locate_output(raw,out,t["bounds"])
    if value is None:
        return "unresolved_alignment",None
    v=surface(value); role=t["role"]
    if role=="MONEY":
        ok=v in money_forms(t["mantissa"],t["scale"],t["numerator"],t["denominator"])
        return ("proved" if ok else "unverified"),value
    forms=integer_forms(t["digits"])
    if v in forms[role]:
        return "proved",value
    if v in forms["ID" if role=="Q" else "Q"]:
        return "opposite_role",value
    return "unverified",value


def natural_rows(pack, inputs):
    f=pack/"targets.jsonl"
    if sha(f)!=TARGETS["natural"]:
        raise ValueError("natural target receipt changed")
    rows=defaultdict(list)
    for q in read(f):
        a,b=q["bounds"]; raw=inputs[q["id"]][a:b]
        # Independent from the source chunker: reconstruct the corpus amount
        # and mutation metadata off the hash-bound, previously published trace.
        parts=re.fullmatch(r"(?:₹|ரூ\.?)\s*([0-9][0-9,.]*)\s*(கோடி|லட்சம்)",raw)
        if not parts:raise ValueError("unidentified source")
        t=dict(role="MONEY",bounds=[a,b],mantissa=parts[1],scale=parts[2],**q["fact"],
               origin=q["source"]+":"+str(q["original_bounds"]),notation=q["notation"],mutation=q["mutation"],source_split=q["split"])
        rows[q["id"]].append(t)
    return [{"id": k,"text": inputs[k],"stratum": "natural","targets": v} for k,v in rows.items()]


def bind(run, source_path, expected):
    source={r["id"]:r["text"] for r in sources(source_path,expected)}
    rr=obj(run/"out/report.json");ex=obj(run/"execution.json");mm=obj(run/"manifest.json")
    ledger=[j for j in obj(run.parent.parent/"campaign.json")["jobs"] if j["run_id"]==mm["run_id"]==run.name]
    if len(ledger)!=1 or ledger[0]["state"]!="F" or int(ledger[0]["exit_status"])!=0:
        raise ValueError("terminal successful campaign record required")
    base=read(run/"out/frontend.jsonl")
    if not (rr["source_sha256"]==expected and rr["predictions_sha256"]==sha(run/"out/frontend.jsonl")
            and rr["n"]==rr["rejoined"]==len(source)==len(base) and rr["public_speak_checks"]==3
            and rr["git_sha"]==mm["git_sha"]==ex["git_sha"] and ex["exit_status"]==0 and ex["snapshot_verified"]
            and rr["job_id"]==ex["job_id"]==ledger[0]["job_id"] and ledger[0]["git_sha"]==mm["git_sha"]
            and rr["archive"]==mm["code_archive_sha256"]==ex["archive_sha256"]==ledger[0]["code_archive_sha256"]==sha(run/"code.tar")
            and [p["id"] for p in base]==list(source) and "no LLM fallback" in rr["mode"]):
        raise ValueError("invalid actual full frontend baseline")
    for p in base:
        if detag(rejoin(p["items"]))!=p["plain"] or rejoin(p["items"])!=p["tagged"] or fingerprint(source[p["id"]])!=p["id"]:
            raise ValueError("incumbent replay mismatch")
    return source,{b["id"]:b for b in base},rr


def paired(records):
    by=defaultdict(list)
    for r in records:
        if r["stratum"] not in ("guard","natural"):
            by[r["stratum"]].append(r);by["all"].append(r)
    result={}
    for subset,rows in by.items():
        counts={}
        contrasts=[("money","incumbent"),("fixed","money"),("word","fixed"),("subword","fixed"),
                   ("subword","money"),("subword","word")]
        if "supported" in rows[0]["arms"]:
            contrasts.extend([("head_only","money"),("supported","money"),("supported","head_only"),("supported","subword")])
        for left,right in contrasts:
            cells=defaultdict(lambda:[0,0]);fx=reg=0
            for r in rows:
                u,v=(r["arms"][k]["both_integer_roles"] for k in (left,right))
                fx+=u and not v;reg+=v and not u
                x=cells[r["cell"]];x[0]+=int(u)-int(v);x[1]+=1
            rng=rng_for("reader_union_bootstrap",subset,left,right)
            keys=sorted(cells);draws=[]
            for _ in range(2000):
                val=n=0
                for k in rng.choices(keys,k=len(keys)):
                    d,c=cells[k];val+=d;n+=c
                draws.append(val/n)
            counts[left+"-"+right]={"n": len(rows),"cell_clusters": len(keys),"fixed": int(fx),"regressed": int(reg),
                                         "difference": (fx-reg)/len(rows),"ci95": np.percentile(draws,[2.5,97.5]).tolist()}
        result[subset]=counts
    return result


def score(pack, run, model_file, out, *, natural=False, support_file=None):
    if out.exists() or sha(model_file)!=FROZEN_MODEL:
        raise ValueError("frozen fitted model and new output required")
    inputs,base,rr=bind(run,pack/"sources.jsonl",MONEY_SOURCE if natural else ROLE_SOURCE)
    if natural:
        rows=natural_rows(pack,inputs)
    else:
        rows=[]
        for k in ("development","guards"):
            f=pack/(k+".jsonl")
            if sha(f)!=TARGETS[k]:raise ValueError("changed role or guard data")
            rows+=read(f)
    if {r["id"] for r in rows}!=set(base) or any(r["text"]!=inputs[r["id"]] for r in rows):
        raise ValueError("blind data and targets differ")
    models=obj(model_file);counts=defaultdict(lambda:defaultdict(Counter));records=[];money_pairs=defaultdict(list)
    if support_file:
        if natural:raise ValueError("support follow-up uses the authored packet")
        from frontend.experiments.pronunciation_editor.tamil_reader_support import (
            fit_support,
        )
        models["support"]=obj(support_file)
        if models["support"]!=fit_support(pack/"train.jsonl",models["phrases"]):
            raise ValueError("support checkpoint differs from the predeclared train-only bank")
    for row in rows:
        text=row["text"];b=base[row["id"]];outrow={"id": row["id"],"stratum": row["stratum"],"cell": row.get("cell"),"arms": {}}
        for arm in ARMS+(FOLLOWUP if support_file else ()):
            output=render(text,b,arm,models);cc=Counter();sites=[]
            for t in row["targets"]:
                status,got=verdict(text,output,t);role=t["role"];ok=status=="proved"
                cc[role+":n"]+=1;cc[role+":proved"]+=ok;cc[status]+=1
                sites.append({"bounds": t["bounds"],"role": role,"status": status,"got": got})
                if natural:
                    money_pairs[arm,t["source_split"],t["notation"],t["origin"]].append((t["mutation"],ok))
                if t.get("digits","").startswith("0"):
                    cc["zero:"+role+":n"]+=1;cc["zero:"+role+":proved"]+=ok
            n_int=sum(s["role"] in ("ID","Q") for s in sites)
            both=n_int==2 and all(s["status"]=="proved" for s in sites if s["role"] in ("ID","Q"))
            cc.update(replies=1,changed_full_reply=int(output["plain"]!=b["plain"]),both_integer_roles=both,
                      all_facts=bool(sites) and all(s["status"]=="proved" for s in sites))
            cc.update("decision:"+v["status"] for v in output["decisions"])
            if natural:
                target_spans={tuple(t["bounds"]) for t in row["targets"]}
                cc["also_changed_an_unscored_span"]+=any(d["status"]=="replaced" and tuple(d["bounds"]) not in target_spans
                                                          for d in output["decisions"])
            for bucket in (row["stratum"],"all_roles" if n_int==2 else "all_other"):
                counts[arm][bucket].update(cc)
            outrow["arms"][arm]={"plain": output["plain"],"both_integer_roles": both,"sites": sites,"decisions": output["decisions"]}
        records.append(outrow)
    nat=defaultdict(Counter)
    for (arm,split,fmt,_),statuses in money_pairs.items():
        if sorted(x for x,y in statuses)!=["changed","original"]:
            raise ValueError("missing mutation")
        c=nat[arm+":"+split+":"+fmt];c["n"]+=1;c["both"]+=all(v for x,v in statuses)
    out.mkdir(parents=True)
    write(out/"decisions.jsonl",records)
    res={"job": rr["job_id"],"git_sha": rr["git_sha"],"frontend_sha": rr["predictions_sha256"],"model_sha": FROZEN_MODEL,
             "policy": "tamil_reader_union_v1", "source_sha": rr["source_sha256"],"decisions_sha": sha(out/"decisions.jsonl"),
             "counts": {k:{s:dict(c) for s,c in v.items()} for k,v in counts.items()}, "paired": paired(records),
             "natural_mutation_pairs": {k:dict(v) for k,v in nat.items()},"natural_holdout_opened": False,"listener_ratings": 0}
    if support_file:res["support_sha"]=sha(support_file)
    write_json(out/"report.json",res)
    return res


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("pack","run","model","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--support",type=Path);p.add_argument("--natural",action="store_true");a=p.parse_args()
    out=score(a.pack,a.run,a.model,a.out,natural=a.natural,support_file=a.support)
    for k,v in out["counts"].items():
        print(k,{s:{n:c.get(n,0) for n in ("replies","both_integer_roles","MONEY:proved","changed_full_reply")} for s,c in v.items()})
