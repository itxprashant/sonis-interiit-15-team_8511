"""Render audited role results and distinguish canonical edits from proven equivalent readings."""
from __future__ import annotations

import argparse
import fcntl
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from dataset_generation.data.pronunciation_editor.role_constructions import sha
from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.editor.facts import plans, realize
from frontend.experiments.pronunciation_editor.role_study import (
    COHORTS,
    CONTRASTS,
    POLICIES,
    load_inputs,
)
from frontend.experiments.retrieval_research.campaign import write_json

from .report import prediction


def obj(path):
    return json.loads(path.read_text(encoding="utf-8"))


def review(run,data_root):
    out=run/"out";path=out/"report.json";r=obj(path);cert=out/"independent_role_audit_v1.json";a=obj(cert)
    if (not a["all_checks_pass"] or sha(path)!=a["report_sha256"] or a["git_sha"]!=r["git_sha"]
            or a["pilot"]!=r["pilot"] or sha(run/"code.tar")!=a["archive_sha256"]
            or sha(out/"failures.jsonl")!=r["failures_sha256"]):raise ValueError("independent allocated-run audit required")
    _,_,rows,_,_,_=load_inputs(data_root,r["pilot"]);accepted={};targets={}
    for cohort in COHORTS:
        for x in rows[cohort]:
            opts=[p for p in plans(x["text"],x["lang"]) if p["fact"]==x["target_fact"] and p["operation"]==x["target_operation"]
                  and [p["start"],p["end"]]==x["target_span"]]
            if not opts:raise ValueError("no acceptable source-bound target")
            targets[x["id"]]=realize(x["text"],x["lang"],opts[0])
            accepted[x["id"]]={realize(x["text"],x["lang"],p,style=style) for p in opts for style in ("literal","expanded")}
    errors=[];positive=[];seen=[];counts={}
    for n in POLICIES:
        counts[n]={}
        for co,source in rows.items():
            f=f"predictions/{n}/{co}.jsonl"
            if sha(out/f)!=r["prediction_files"][f]:raise ValueError("audited decisions changed")
            cnt=Counter()
            for x,p in zip(source,read(out/f),strict=True):
                truth=prediction(x,p["plan"])
                if any(p[k]!=v for k,v in truth.items()):raise ValueError("source execution changed")
                cnt["canonical"]+=truth["complete_edit"]
                if truth["complete_edit"]:continue
                seen.append({"policy": n,"cohort": co,"id": x["id"]})
                record={"policy": n,"cohort": co,"id": x["id"],"lang": x["lang"],"input": x["text"],"got": p["spoken"],"want": targets[x["id"]],
                    "selected_operation": p["plan"]["operation"],"target_operation": x["target_operation"],
                    "selected_fact": p["plan"]["fact"],"target_fact": x["target_fact"],"selected_span": [p["plan"]["start"],p["plan"]["end"]],
                    "target_span": x["target_span"]}
                if p["spoken"] in accepted[x["id"]]:
                    positive.append(dict(record,accepted_realizations=sorted(accepted[x["id"]])));cnt["additional_proven"]+=1
                else:errors.append(record);cnt["not_proven"]+=1
            counts[n][co]={"n": len(source),"canonical": cnt["canonical"],"additional_proven": cnt["additional_proven"],
                               "verified_union": cnt["canonical"]+cnt["additional_proven"],"not_proven": cnt["not_proven"]}
            if cnt.total()!=len(source):raise ValueError("incomplete accounting")
    if sorted(seen,key=lambda e:(e["policy"],e["cohort"],e["id"]))!=read(out/"failures.jsonl"):
        raise ValueError("program error inventory did not independently reproduce")
    text=[f"# {'Compatibility' if r['pilot'] else 'Full'} construction comparison: {a['job_id']}","",
        (f"Seed 4. Audited snapshot `{r['git_sha']}`; {a['executed_decisions']:,} source-bound decisions replayed. "
        "Canonical edit correctness means the fact, operation and source span are all correct. "
        "Exact equality to one of the permitted full executor realizations is recorded separately as sufficient positive evidence. "
        "A nonmatch is not a human judgment."),""]
    if r["pilot"]:text+=["Three training updates per arm; this report certifies execution and is not a quality comparison.",""]
    else:
        text+=["| Policy | English /192 | Hindi /192 | Tamil /192 | Tamil ID /96 | Tamil quantity /96 | All /576 | Numeric guard /720 | Old context guard /720 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for n in POLICIES:
            z=r["results"][n];d=z["development"];t=d["lang:ta"]["by_role"]
            values=[d["lang:"+l]["correct"] for l in ("en","hi","ta")]+[t["DIGITS"]["correct"],t["QUANTITY"]["correct"],
                    d["all"]["correct"],z["exposed_numeric"]["all"]["correct"],z["exposed_context"]["all"]["correct"]]
            text.append("| "+n+" | "+" | ".join(str(v) for v in values)+" |")
        text+=["","Paired changes on Tamil across six authored construction families (percentage points):",""]
        for left,right in CONTRASTS:
            effect=r["contrasts"][left+"-minus-"+right]["ta"]
            text.append(f"- {left} minus {right}: {100*effect['mean_delta']:+.2f}; descriptive 95% interval "
                        f"[{100*effect['ci95'][0]:+.2f}, {100*effect['ci95'][1]:+.2f}].")
        text+=["",f"Broad adapter minus strongest frozen index control: {r['admission']['tamil_development_vs_best_frozen_index']:+d} correct Tamil edits.",
            f"Meets the preregistered criteria for a *separate* confirmation: **{r['admission']['eligible_for_separate_confirmation']}**. No confirmation opened.",""]
        for k,v in r["admission"]["criteria"].items():text.append(f"- {k}: {v}")
    text+=["",(f"Of {len(seen):,} canonical-error policy memberships, {len(positive):,} have a proven equivalent spoken execution; "
           f"{len(errors):,} remain unverified by this check. Per-policy counts, sources, selected plans and representative target readings "
           "are in the adjacent JSON/JSONL files. All inputs are constructed or previously exposed. No listening or deployment claim."),""]
    dest=out/"reading_review_v1"
    expected_counts={"pilot": r["pilot"],"policies": len(POLICIES),"program_errors": len(seen),"additional_proven": len(positive),
        "not_proven": len(errors),"unique_unverified": len({(x["input"],x["got"],x["want"]) for x in errors})}
    if dest.exists():
        rec=obj(dest/"receipt.json")
        if (rec["audit_sha256"]!=sha(cert) or rec["report_sha256"]!=sha(path) or any(rec[k]!=v for k,v in expected_counts.items())
                or read(dest/"unverified.jsonl")!=errors or read(dest/"proven_equivalent.jsonl")!=positive
                or obj(dest/"policy_counts.json")!=counts or (dest/"results.md").read_text()!="\n".join(text)
                or any(sha(dest/f)!=h for f,h in rec["files"].items())):raise ValueError("existing review changed")
        return rec
    tmp=out/".reading_review_v1.in_progress";tmp.mkdir()
    for f,items in (("unverified.jsonl",errors),("proven_equivalent.jsonl",positive)):write(tmp/f,items)
    write_json(tmp/"policy_counts.json",counts);(tmp/"results.md").write_text("\n".join(text),encoding="utf-8")
    rec=dict(audit_sha256=sha(cert),report_sha256=sha(path),**expected_counts,
        files={f.name:sha(f) for f in sorted(tmp.iterdir())})
    write_json(tmp/"receipt.json",rec);tmp.rename(dest);return rec


def documented_want(case,record):
    fact=record["target_fact"];want=case[5]
    if want==record["want"] or json.dumps(fact,ensure_ascii=False,sort_keys=True) in want:return True
    if fact["kind"]=="quantity" and fact["denominator"]==1:
        return "quantity" in want.lower() and bool(re.search(r"(?<![/0-9])"+str(fact["numerator"])+r"(?:/1)?(?![/0-9])",want))
    if fact["kind"]=="identifier":
        return "identifier" in want.lower() and bool(re.search(r"(?<![0-9])"+fact["digits"]+r"(?![0-9])",want))
    return False


def link_cases(run,registry,lock):
    registry=registry.resolve();lock=lock.resolve();camp=run.resolve().parent.parent
    if registry!=camp.parents[1]/"docs/wrong_cases.md" or lock!=camp/"cycles/editor_source_v1/logbook.lock":
        raise ValueError("only this campaign's shared lock and owning case registry may be used")
    d=run/"out/reading_review_v1";prior=obj(d/"receipt.json");path=d/"case_mapping.json"
    with lock.open("a") as l:
        fcntl.flock(l,fcntl.LOCK_EX)
        if path.exists():
            saved=obj(path)
            if (saved["review_sha256"]!=sha(d/"receipt.json") or len(saved["bindings"])!=prior["not_proven"]
                    or len(set(saved["bindings"].values()))!=saved["unique_cases"]):raise ValueError("case receipt changed")
            return saved
        before=registry.read_text();marker=f"<!-- role_reading_review:{run.name} -->"
        if marker in before:raise ValueError("case rows already present without mapping; reconcile before retry")
        tables=defaultdict(list);index=max(map(int,re.findall(r"^\| WC-(\d+) ",before,re.MULTILINE)))
        for line in before.splitlines():
            if line.startswith("| WC-"):
                fs=[v.strip() for v in line.strip("|").split("|")]
                if len(fs)==7:tables[fs[3],fs[4]].append(fs)
        groups=defaultdict(list)
        for x in read(d/"unverified.jsonl"):groups[x["input"],x["got"],x["want"]].append(x)
        bindings={};added=[];reused=0;date=obj(run/"execution.json")["finished_at"][:10]
        for key,entries in sorted(groups.items()):
            x=entries[0];matched=[c for c in tables[key[0],key[1]] if documented_want(c,x)]
            if matched:tag=matched[0][0];reused+=1
            else:
                index+=1;tag=f"WC-{index}";names=", ".join(sorted({e["policy"] for e in entries}))
                defects=[]
                if x["selected_operation"]!=x["target_operation"]:defects.append(f"{x['selected_operation']} selected for {x['target_operation']}")
                if x["selected_span"]!=x["target_span"]:defects.append(f"selected span {x['selected_span']} rather than {x['target_span']}")
                if x["selected_fact"]!=x["target_fact"]:defects.append("selected fact differs from source target")
                if not defects:raise ValueError("cannot register a correct edit as an open case")
                cause="; ".join(defects)+f"; source-bound role experiment ({names})"
                fields=(tag,date,x["lang"],*key,cause)
                if any("\n" in v or "|" in v for v in fields):raise ValueError("unexpected table delimiter")
                added.append("| "+" | ".join(fields)+" |")
            for e in entries:bindings[e["policy"]+":"+e["cohort"]+":"+e["id"]]=tag
        if len(bindings)!=prior["not_proven"] or len(groups)!=prior["unique_unverified"]:raise ValueError("incomplete case ledger")
        if added:
            with registry.open("a",encoding="utf-8") as f:
                f.write(f"\n## Experimental Sarvam role study: {run.name}\n\n{marker}\n\n")
                f.write("Constructed research sources only. Each row failed the factual program metric and has no exact positive executor-equivalence proof; want gives one accepted reading. These are not human listening judgments or production regressions. The run's reading review retains all policy memberships.\n\n")
                f.write("| ID | Date | Language | Input | Got | Want | Cause |\n|---|---|---|---|---|---|---|\n"+"\n".join(added)+"\n")
        result={"review_sha256": sha(d/"receipt.json"),"bindings": bindings,"new": len(added),"reused_distinct": reused,
            "unique_cases": len(set(bindings.values()))}
        write_json(path,result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run",type=Path,required=True);p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--registry",type=Path);p.add_argument("--registry-lock",type=Path)
    p.add_argument("--after-cycle",type=Path,help="wait for the existing full-run audit; never submit or retry a job");a=p.parse_args()
    if (a.registry is None)!=(a.registry_lock is None):p.error("registry and shared lock must be supplied together")
    if a.after_cycle:
        status=a.after_cycle.resolve();run=a.run.resolve()
        if status!=run.parent.parent/"cycles/editor_role_lora_v1/status.json" or run.name!="editor_role_lora_full_01":
            raise ValueError("only the existing full comparison can be watched")
        while True:
            state=obj(status)
            if state["terminal"]:
                if state["status"]!="complete_needs_review":raise ValueError("role cycle stopped without an audited full result")
                break
            time.sleep(30)
    rec=review(a.run,a.data_root)
    if a.registry:
        mapped=link_cases(a.run,a.registry,a.registry_lock);rec=dict(rec,open_cases=mapped["unique_cases"],new=mapped["new"])
    print(json.dumps(rec,sort_keys=True),flush=True)


if __name__=="__main__":main()
