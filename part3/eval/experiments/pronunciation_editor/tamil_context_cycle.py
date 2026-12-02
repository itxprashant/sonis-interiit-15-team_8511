"""Advance only the declared Tamil MuRIL pilot, full feature extraction and comparison."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from frontend.experiments.retrieval_research.campaign import write_json

from .tamil_context_features import load_run
from .tamil_context_report import run as score

PILOT="tamil_context_probe_pilot_01"
FULL="tamil_context_probe_full_01"
FRESH="tamil_practical_context_fresh_01"


def launch(root, args, *, wd=None):
    cmd=[sys.executable,"-m","frontend.experiments.retrieval_research.campaign","--state",
         str(root/"outputs/retrieval_research/campaign.json"),*args]
    subprocess.run(cmd,cwd=wd or root,stdout=subprocess.DEVNULL,check=True)


def once(root, folder):
    camp=root/"outputs/retrieval_research";d=camp/"diagnostics";runs=camp/"runs";pack=d/"tamil_context_pack_v1"
    wt=camp/"worktrees/tamil_context_probe"
    launch(root,["poll"])
    ledger=json.loads((camp/"campaign.json").read_text());jobs={j["run_id"]:j for j in ledger["jobs"]}
    if PILOT not in jobs or FRESH not in jobs:raise ValueError("missing existing externally preauthorized jobs")
    expected={PILOT:"tamil_context_probe_compat",FRESH:"tamil_context_fresh_practical",FULL:"tamil_context_probe_full"}
    for nm in (PILOT,FRESH,FULL):
        if nm in jobs and (jobs[nm]["phase"]!=expected[nm] or (jobs[nm]["state"]=="F" and int(jobs[nm]["exit_status"])!=0)):
            raise ValueError("job phase mismatch or failed allocation: "+nm)
    info={nm:{"job":jobs[nm].get("job_id"),"state":jobs[nm]["state"]} for nm in (PILOT,FRESH,FULL) if nm in jobs}
    def state(phase):
        stat={"phase": phase,"jobs": info,"updated": datetime.now(UTC).isoformat()}
        write_json(folder/"status.json",stat);return stat
    if jobs[FRESH]["state"]=="F" and not (runs/FRESH/"out/frontend.jsonl").exists():launch(root,["pull",FRESH])
    if jobs[PILOT]["state"]!="F":return state("waiting_for_pilot")
    if not (runs/PILOT/"out/features.npz").exists():launch(root,["pull",PILOT])
    pilot,_,_=load_run(runs/PILOT,pack/"pilot.jsonl","pilot")
    if FULL not in jobs:
        head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=wt,text=True).strip()
        if pilot["git_sha"]!=head:raise ValueError("full extraction requires the successful pilot snapshot")
        seconds=jobs[PILOT]["used_seconds"]
        est=math.ceil(1.25*(seconds+pilot["seconds"]*((math.ceil(451/16)+3)/4-1)))
        duration=max(60,est)
        if duration>600:raise ValueError("unexpected timing; audit before allocation")
        wall=f"00:{duration // 60:02d}:{duration % 60:02d}"
        launch(root,["submit",FULL,"--queue","standard","--walltime",wall,"--phase",expected[FULL],"--",
                     "{python}","-m","frontend.experiments.pronunciation_editor.tamil_context_encoder","--sources",
                     ledger["workspace"]+"/data/tamil_context_probe_v1/sources.jsonl","--mode","full","--out","{out}"],wd=wt)
        return state("submitted_full_after_validated_pilot")
    if jobs[FULL]["state"]!="F" or jobs[FRESH]["state"]!="F":return state("waiting_for_full_data")
    if not (runs/FULL/"out/features.npz").exists():launch(root,["pull",FULL])
    out=d/"tamil_context_actual_v1"
    if not (out/"report.json").exists():
        a=argparse.Namespace(pilot=runs/PILOT,full=runs/FULL,pack=pack,model=d/"tamil_reader_fit_v1/model.json",
              roles=root/"dataset_generation/data/pronunciation_editor/out/tamil_reader_roles_v1",role_run=runs/"tamil_practical_reader_full_01",
              natural_run=runs/"tamil_practical_natural_roles_01",natural_sources=d/"tamil_natural_role_pack_v1/sources.jsonl",
              fresh_run=runs/FRESH,out=out)
        score(a)
    else:
        from frontend.experiments.retrieval_research.llm import sha
        res=json.loads((out/"report.json").read_text())
        if res["feature_job"]!=jobs[FULL]["job_id"] or any(sha(out/k)!=v for k,v in res["files"].items()):
            raise ValueError("existing result receipt differs")
    return state("scored")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True);p.add_argument("--watch",action="store_true")
    a=p.parse_args();root=a.root.resolve();folder=root/"outputs/retrieval_research/cycles/tamil_context_probe_v1";folder.mkdir(parents=True,exist_ok=True)
    with (folder/"cycle.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                st=once(root,folder)
            except Exception as e:
                write_json(folder/"failure.json",{"error": repr(e),"updated": datetime.now(UTC).isoformat()})
                raise
            print(json.dumps(st),flush=True)
            if not a.watch or st["phase"]=="scored":break
            time.sleep(40)
