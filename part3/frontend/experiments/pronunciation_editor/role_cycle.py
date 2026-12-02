"""Collect one Sarvam role pilot and, after runtime verification, run one fixed full comparison."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import shlex
import time
from pathlib import Path

from eval.experiments.pronunciation_editor.role_training_audit import (
    audit,
    measurable,
    obj,
)
from frontend.experiments.retrieval_research.campaign import (
    command,
    now,
    ssh,
    write_json,
)
from shared.paths import ROOT

from .role_study import ARMS, PACK, sha
from .value_binding_cycle import action, invoke

PILOT="editor_role_lora_pilot_01"
FULL="editor_role_lora_full_01"
PHASE=("construction_role_lora_compatibility","construction_role_lora_full")
PILOT_SECONDS=440


def argv(workspace,pilot):
    args=["{python}","-m","frontend.experiments.pronunciation_editor.role_adaptation","--data-root",workspace+"/data",
          "--runs",workspace+"/runs","--out","{out}"]
    return args+(["--pilot"] if pilot else ["--pilot-report",workspace+"/runs/"+PILOT+"/out/report.json"])


def full_seconds(used,r):
    if (not measurable(used) or not r["complete"] or not r["pilot"] or not measurable(r["seconds"])
            or r["seconds"]>used+1 or r["counts"]!={"development":72,"exposed_context":24,"exposed_numeric":24}
            or set(r["performance"])!=set(ARMS) or any(s["steps"]!=3 for s in r["performance"].values())):
        raise ValueError("complete measured compatibility wall and exposure required")
    fits=[s["fit_seconds"] for s in r["performance"].values()]
    evals=[s["eval_seconds"] for s in r["performance"].values()]+[r["reference_seconds"],r["report_seconds"]]
    if any(not measurable(x) for x in fits+evals) or sum(fits+evals)>r["seconds"]+1:
        raise ValueError("inconsistent measured pilot timings")
    requested=60*math.ceil(1.25*(used+(288/3-1)*sum(fits)+(2016/120-1)*sum(evals))/60)
    if requested>96*3600:raise ValueError("single allocation would exceed the standard queue limit")
    return requested


def validate_job(job,snapshot,workspace,pilot):
    if (job["run_id"]!=(PILOT if pilot else FULL) or job["git_sha"]!=snapshot or job["queue"]!="standard"
            or job["ngpus"]!=1 or job["phase"]!=PHASE[0 if pilot else 1] or job["command"]!=argv(workspace,pilot)
            or job["remote_run"]!=workspace+"/runs/"+job["run_id"]
            or job.get("state")=="submitting" or not job.get("job_id")
            or (pilot and job["requested_seconds"]!=PILOT_SECONDS)):
        raise ValueError("only the two confirmed fixed allocations can advance")


def submit(a,state,pilot,seconds,seed_from):
    if command(["git","rev-parse","HEAD"],cwd=ROOT)!=a.snapshot or command(["git","status","--porcelain"],cwd=ROOT):
        raise ValueError("clean pinned worktree required for submission")
    name=PILOT if pilot else FULL; intent=a.out/(name+"_intent.json")
    if intent.exists():raise ValueError("prior submission intent exists: reconcile, never resubmit")
    source=state["workspace"]+"/runs/"+seed_from+"/code.tar"
    write_json(intent,{"run": name,"snapshot": a.snapshot,"phase": PHASE[0 if pilot else 1],"command": argv(state["workspace"],pilot),
        "at": now(),"requested_seconds": seconds,"archive_seed_run": seed_from,"no_pilot_accuracy_selection": True})
    remote=state["workspace"]+"/runs/"+name
    ssh(state,shlex.join(["mkdir","-p",remote]))
    ssh(state,shlex.join(["cp","-n",source,remote+"/code.tar"]))
    wall=f"{seconds//3600:02d}:{seconds%3600//60:02d}:{seconds%60:02d}"
    invoke(a.campaign,"submit",name,"--queue","standard","--walltime",wall,"--phase",PHASE[0 if pilot else 1],"--",*argv(state["workspace"],pilot))
    job=next(j for j in obj(a.campaign)["jobs"] if j["run_id"]==name)
    validate_job(job,a.snapshot,state["workspace"],pilot)
    write_json(a.out/(name+"_submitted.json"),{"run": name,"job_id": job["job_id"],"snapshot": a.snapshot,"archive_sha256": job["code_archive_sha256"],"at": now()})


def log(a,j,receipt,r):
    marker=f"<!-- construction_role_lora_v1:{j['run_id']} -->"
    lines=[f"### {now()[:10]} — constructed role study: {j['run_id']}","",marker,"",
        f"- the cluster **{j['job_id']}**, standard /one A100; snapshot `{j['git_sha']}`, requested {j['requested_seconds']} s, used {j.get('used_seconds')} s, exit {j.get('exit_status')}. Seed 4."]
    if not receipt:
        lines+=["- Allocation failed; partial artifacts retained. No automatic retry, accuracy verdict or full admission."]
    else:
        lines+=[f"- Independent audit replayed {receipt['executed_decisions']:,} decisions ({receipt['policies']} policies); four arms, {receipt['steps_per_arm']} updates each. Complete predictions, errors, checkpoints, source provenance and intervals in `runs/{j['run_id']}/out`."]
        if receipt["pilot"]:lines+=["- Runtime compatibility only. Its accuracy cannot select an arm or change the full experiment."]
        else:
            for n in ("index_consistency","wide_augmentation",*ARMS):
                ta=r["results"][n]["development"]["lang:ta"];roles=ta["by_role"]
                lines+=[f"- {n}: Tamil {ta['correct']}/{ta['n']}, identifier {roles['DIGITS']['correct']}/{roles['DIGITS']['n']}, quantity {roles['QUANTITY']['correct']}/{roles['QUANTITY']['n']}."]
            lines+=[f"- All checks for a *separate* confirmation met: {r['admission']['eligible_for_separate_confirmation']}. Six authored development families, one seed; no natural, listening or deployment claim."]
    with a.logbook_lock.open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX); old=a.logbook.read_bytes()
        if marker.encode() in old:return
        header=b"## Entries\n\n"
        if old.count(header)!=1:raise ValueError("unexpected logbook format")
        dest=a.logbook.with_suffix(".role.tmp");dest.write_bytes(old.replace(header,header+("\n".join(lines)+"\n\n").encode(),1));dest.replace(a.logbook)


def tick(a):
    invoke(a.campaign,"poll");state=obj(a.campaign);jobs={j["run_id"]:j for j in state["jobs"]}
    p=jobs[PILOT];f=jobs.get(FULL);w=state["workspace"];validate_job(p,a.snapshot,w,True)
    if f:validate_job(f,a.snapshot,w,False)
    step=action(p,f)
    if step=="wait":return "waiting_"+(f or p)["state"]
    j=f or p;run=a.campaign.parent/"runs"/j["run_id"]
    invoke(a.campaign,"pull",j["run_id"])
    if step=="failed":
        log(a,j,None,None);return "failed_needs_review"
    ex=obj(run/"execution.json")
    if (ex["job_id"]!=j["job_id"] or ex["git_sha"]!=a.snapshot or ex["archive_sha256"]!=j["code_archive_sha256"]
            or obj(run/"manifest.json")["command"]!=j["command"]):raise ValueError("collected run disagrees with the scheduler")
    if f and (f["code_archive_sha256"]!=p["code_archive_sha256"]
            or f["requested_seconds"]!=obj(a.out/(FULL+"_intent.json"))["requested_seconds"]):
        raise ValueError("full changed the measured request or pilot archive")
    receipt=audit(run,a.data_root,run.parent,f is None);r=obj(run/"out/report.json");log(a,j,receipt,r)
    if f:return "complete_needs_review"
    seconds=full_seconds(p["used_seconds"],r)
    write_json(a.out/"measured_full_request.json",{"seconds": seconds,"used": p["used_seconds"],"report_sha256": receipt["report_sha256"],
        "formula": "ceil60(1.25*(pilot_wall+95*fit+(2016/120-1)*(eval+reference+report)))","pilot_performance": r["performance"],
        "reference_seconds": r["reference_seconds"],"report_seconds": r["report_seconds"],"accuracy_selection": False})
    submit(a,state,False,seconds,PILOT)
    return "full_submitted"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("campaign","data-root","out","logbook","logbook-lock"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--snapshot",required=True);mode=p.add_mutually_exclusive_group()
    mode.add_argument("--once",action="store_true");mode.add_argument("--submit-pilot",action="store_true");a=p.parse_args()
    for k in ("campaign","data_root","out","logbook","logbook_lock"):setattr(a,k,getattr(a,k).resolve())
    if (a.logbook!=a.campaign.parents[2]/"docs/LOGBOOK.md" or a.logbook_lock!=a.campaign.parent/"cycles/editor_source_v1/logbook.lock"
            or a.out!=a.campaign.parent/"cycles/editor_role_lora_v1" or command(["git","rev-parse","HEAD"],cwd=ROOT)!=a.snapshot):
        raise ValueError("pinned worktree and owning campaign paths required")
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/"controller.lock").open("a") as l:
        fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.submit_pilot:
            s=obj(a.campaign); names={j["run_id"] for j in s["jobs"]}
            receipt=obj(a.out/"data_upload.json")
            if (PILOT in names or FULL in names or sha(a.data_root/"role_constructions_v1/manifest.json")!=PACK
                    or receipt["files"]["manifest.json"]!=PACK or receipt["remote"]!=s["workspace"]+"/data/role_constructions_v1"
                    or receipt not in s["asset_events"]):raise ValueError("new fixed pilot and verified remote data required")
            submit(a,s,True,PILOT_SECONDS,"editor_compact_replay_01");return
        while True:
            try:status=tick(a);error={}
            except Exception as e:status="error_needs_review";error={"detail":f"{type(e).__name__}: {e}"}  # noqa: BLE001 - a failing item is recorded, the run goes on
            terminal=status.endswith("needs_review")
            write_json(a.out/"status.json",dict(at=now(),status=status,terminal=terminal,**error))
            print(json.dumps(dict(status=status,**error)),flush=True)
            if status=="error_needs_review":raise RuntimeError(error["detail"])
            if a.once or terminal:return
            time.sleep(45)


if __name__=="__main__":main()
