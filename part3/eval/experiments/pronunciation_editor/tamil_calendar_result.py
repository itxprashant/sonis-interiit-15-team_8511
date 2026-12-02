"""Measure Tamil date boundaries and year/identifier handoffs in actual whole replies."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.common.reading.verbalisers import english as en
from frontend.experiments.pronunciation_editor.tamil_reader_support import fit_support
from frontend.experiments.pronunciation_editor.tamil_reader_union import render
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_policy_actual import NAT
from .tamil_reader_report import (
    FROZEN_MODEL,
    bind,
    integer_forms,
    locate_output,
    surface,
)
from .tamil_repair_result import NEW as PRE
from .tamil_repair_result import replay

POST = "362a1c8cdd5a4d5a9f52aedd638ebb54923fbf15"
SOURCE = "9e3525eb55efecb9f49937ac280c22c35b5ea5487921e51b792e1ac74d0f286a"
TARGET = "53d61adfddeb18adfb2bd64b0c70b498ce066efacfbca9040bf2a2d935e6d89c"
ARMS = ("incumbent","subword","whole_number_evidence","date_veto","date_licensed")


def role_status(text, out, target):
    val = locate_output(text, out, target["bounds"])
    if val is None:
        return "unresolved_alignment", None
    d, role = target["digits"], target["role"]
    vocab = integer_forms(d)
    year = vocab["Q"] | {surface(s) for s in en.year(int(d))}
    want = year if role == "year" else vocab[role]
    opposite = vocab["ID"] if role!="ID" else year
    v = surface(val)
    return ("proved" if v in want else "opposite_role" if v in opposite else "unverified"), val


def run(a):
    if a.out.exists() or sha(a.pack/"targets.jsonl")!=TARGET or sha(a.model)!=FROZEN_MODEL:
        raise ValueError("new output and frozen data/weights required")
    texts, base, mc = bind(a.run, a.pack/"sources.jsonl", SOURCE)
    prior_text, prior, mp = bind(a.prior_run, a.prior_sources, NAT)
    if mc["git_sha"]!=POST or mp["git_sha"]!=PRE or mp["model_files"]!=mc["model_files"]:
        raise ValueError("different practical model or snapshot")
    m=json.loads(a.model.read_text());m["support"]=json.loads(a.support.read_text())
    if m["support"]!=fit_support(a.role_pack/"train.jsonl",m["phrases"]):
        raise ValueError("different licensed head index")
    targets=read(a.pack/"targets.jsonl")
    if {t["id"] for t in targets} & set(prior_text) or set(texts)!=set(prior_text)|{t["id"] for t in targets}:
        raise ValueError("combined packet is not an exact partition")
    natural, authored, role_rows = [], [], []
    nat = Counter()
    for i,s in prior_text.items():
        old, new=prior[i],base[i]
        if texts[i]!=s:
            raise ValueError("natural reply changed")
        changed=old["plain"]!=new["plain"]
        attributable=(changed and s.count("தேதி")==1 and old["plain"].count("தேதி தேதி")==1
                      and old["plain"].replace("தேதி தேதி","தேதி",1)==new["plain"])
        nat["n"]+=1; nat["identical_neural_labels"]+=old["word_labels"]==new["word_labels"]
        nat["changed_full_reply"]+=changed;nat["only_removed_synthetic_date"]+=attributable
        if changed:
            natural.append({"id": i,"text": s,"before": old["plain"],"after": new["plain"],"isolated_repeat": attributable})
    jobs=[{"id": t["id"],"raw": texts[t["id"]],"labels": base[t["id"]]["word_labels"]} for t in targets]
    old_l=replay(a.old_checkout,PRE,jobs);new_l=replay(a.new_checkout,POST,jobs)
    if any(new_l[j["id"]]["error"] or new_l[j["id"]]["plain"]!=base[j["id"]]["plain"] for j in jobs):
        raise ValueError("new CPU renderer must reproduce the actual CUDA predictions on the complete authored block")
    counts=defaultdict(Counter);roles=defaultdict(lambda:defaultdict(Counter))
    for t in targets:
        i=t["id"];s=texts[i];bo=base[i]; prev=old_l[i]; old=prev["plain"]; new=bo["plain"]
        if t["cohort"]=="year_role":
            scores={}
            for arm in ARMS:
                out=render(s,bo,arm,m)
                status,piece=role_status(s,out,t)
                k=roles[arm][t["role"]]
                k["n"]+=1;k[status]+=1;k["changed_whole_reply"]+=out["plain"]!=bo["plain"]
                k["year_veto"]+=any(d["status"]=="kept_incumbent_year" for d in out["decisions"])
                scores[arm]={"status": status,"got": piece,"plain": out["plain"],"decisions": out["decisions"]}
            role_rows.append({"id": i,"source": s,"target": t,"arms": scores});continue
        cohort=t["cohort"];c=counts[cohort];expected=t["expected"]
        c["n"]+=1;c["before_exact"]+=old==expected;c["after_exact"]+=new==expected
        c["fixed_exact"]+=old!=expected and new==expected;c["regressed_exact"]+=old==expected and new!=expected
        c["before_crash"]+=bool(prev["error"])
        if cohort=="date":
            pattern="தேதி "+t["noun"]
            c["before_duplicate"]+=bool(old and pattern in old);c["after_duplicate"]+=pattern in new
            c["after_noun_once"]+=new.count("தேதி")==1 and t["noun"] in new
            c["after_terminal_punctuation"]+=new.endswith(t["trail"])
        else:
            c["before_has_both_nouns"]+=bool(old and old.count("தேதி")==2)
            c["after_has_both_nouns"]+=new.count("தேதி")==2
        authored.append({"id": i,"cohort": cohort,"source": s,"expected": expected,"before": old,"after": new,
                             "labels": bo["word_labels"],"before_error": prev["error"]})
    a.out.mkdir(parents=True)
    files={"natural_changes.jsonl":natural,"date_matrix.jsonl":authored,"year_roles.jsonl":role_rows}
    for k,rows in files.items():write(a.out/k,rows)
    result={"job": mc["job_id"],"previous_job": mp["job_id"],"git_sha": POST,"source_sha": SOURCE,"target_sha": TARGET,
                "frontend_sha": mc["predictions_sha256"], "previous_frontend_sha": mp["predictions_sha256"], "model_sha": FROZEN_MODEL,
                "exact_supplied_predicted_tag_replays": len(jobs), "natural": dict(nat), "date_counts": {k:dict(c) for k,c in counts.items()},
                "year_controls": {k:{s:dict(c) for s,c in r.items()} for k,r in roles.items()},
                "evidence": {k:sha(a.out/k) for k in files}, "listener_ratings": 0}
    write_json(a.out/"report.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("run","prior-run","prior-sources","pack","model","support","role-pack","old-checkout","new-checkout","out"):
        p.add_argument("--"+k,type=Path,required=True)
    print(json.dumps(run(p.parse_args()),ensure_ascii=False,indent=2))
