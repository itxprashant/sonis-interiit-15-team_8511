"""Watch one existing full Tamil allocation, reconstruct its decisions and stop."""
from __future__ import annotations

import argparse
import fcntl
import json
import subprocess
import time
from pathlib import Path

from frontend.experiments.pronunciation_editor.value_binding_cycle import invoke
from frontend.experiments.retrieval_research.campaign import now, write_json
from frontend.experiments.retrieval_research.llm import sha

from .role_mention_audit import obj, require
from .role_mention_report import save
from .role_result_card import link_cases

RUN="editor_role_mention_full_01"
JOB="190676.cluster"
SNAP="1ca6135f6853d53cecb73014f9b03c7040b8ed55"
ARCH="2986a31b783d0dcad47d6990e3bdbd90051bd674e4aabebd849239660a788dd6"
REPAIRED=("editor_role_mention_full_02","190687.cluster","50b87a50b72ad8b1330b7fc72d8c6458656edb12",
          "78919d57bcbcbea8c73ed003608abc7b07b35d7147222f298675ffb5fbfd3a21")


def once(state,work,repaired=False):
    runid,job,snap,archive=REPAIRED if repaired else (RUN,JOB,SNAP,ARCH)
    invoke(state,"poll");s=obj(state);js=[j for j in s["jobs"] if j["run_id"]==runid];require(len(js)==1,"exactly one full run")
    j=js[0];intent=obj(work/("repair_submission_intent.json" if repaired else "full_submission_intent.json"))
    require((j["job_id"],j["git_sha"],j["code_archive_sha256"],j["phase"],j["requested_seconds"],j["ngpus"])
            ==(job,snap,archive,"source_mention_pointer_full",480,1) and intent["command"]==j["command"],"unexpected allocation")
    if j.get("poll_error") or j["state"]!="F":return {"status": "wait","state": j["state"],"used": j.get("used_seconds"),"comment": j.get("scheduler_comment",""),"poll_error": j.get("poll_error")}
    invoke(state,"pull",runid);camp=state.parent;root=camp.parents[1];run=camp/"runs"/runid;ex=obj(run/"execution.json")
    require(ex["git_sha"]==snap and ex["job_id"]==job and ex["archive_sha256"]==archive and ex["exit_status"]==int(j["exit_status"]),"scheduler and run differ")
    lock=camp/"cycles/editor_source_v1/logbook.lock";log=root/"docs/LOGBOOK.md";marker="<!-- mention_full_collection:"+job+" -->"
    lines=[f"### {ex['finished_at'][:10]} — full learned source-mention pointer: {job}","",marker,"",
           f"- Standard / one A100; {j['used_seconds']} s of 480 s, exit {ex['exit_status']}, snapshot {snap}. No fresh confirmation or listening."]
    status="failed";result={}
    if ex["exit_status"]==0:
        audit=camp/"runs/editor_role_mention_pilot_01/out/independent_mention_pilot_v1.json"
        r=save(run,root/"dataset_generation/data/pronunciation_editor/out",audit)
        cases=link_cases(run,root/"docs/wrong_cases.md",lock);status="collected"
        for name in ("broad_head","prototype","actual"):
            t=r["scores"][name]["development"]["lang:ta"];roles=t["by_role"]
            lines.append(f"- {name}: Tamil {t['correct']}/192, identifier {roles['DIGITS']['correct']}/96, quantity {roles['QUANTITY']['correct']}/96.")
        lines.append(f"- CPU verified 6,048 decisions, 288 pilot features and all numerical fallback outputs. Case map: {cases['reused_distinct']} existing distinct and {cases['new']} new. Fixed criteria for a separate confirmation: {r['eligible_for_separate_confirmation']}.")
        result.update(audit=sha(run/"out/independent_mention_full_v1.json"),new_cases=cases["new"],eligible=r["eligible_for_separate_confirmation"])
        if repaired:
            from .role_pointer_intervention import analyze
            dest=camp/"diagnostics/tamil_pointer_fixed_full_v1"
            if dest.exists():
                side=obj(dest/"report.json")
                require(side["full_audit_sha256"]==result["audit"],"other fixed-checkpoint intervention")
            else:side=analyze(root/"dataset_generation/data/pronunciation_editor/out",camp/"runs",run,dest)
            sc=side["slices"];direct=side["paired_actual_minus"]["actual_weights_mean_states"]
            lines.append(f"- Same trained weights, actual Tamil mentions vs training means: {sc['actual']['all']['correct']} vs {sc['actual_weights_mean_states']['all']['correct']}/192, {direct['fixed']} fixed and {direct['regressed']} regressed. Swapping both states negated the correction.")
            result["direct_intervention"]=sha(dest/"report.json")
    else:lines.append("- Partial artifacts retained; review the allocation error before any new run.")
    with lock.open("a") as l:
        fcntl.flock(l,fcntl.LOCK_EX);before=log.read_bytes();h=b"## Entries\n\n";require(before.count(h)==1,"logbook layout")
        if marker.encode() not in before:
            tmp=log.with_suffix(".mention.tmp");tmp.write_bytes(before.replace(h,h+("\n".join(lines)+"\n\n").encode(),1));tmp.replace(log)
        if repaired:
            path=root/"docs/research/editor/tamil_mention_full_result.md";begin="<!-- 190687 result start -->";end="<!-- 190687 result end -->"
            raw=path.read_text();require(raw.count(begin)==raw.count(end)==1,"unexpected editable result section")
            left,rest=raw.split(begin);mid,right=rest.split(end)
            if status=="collected":
                card=(run/"out/reading_review_v1/results.md").read_text().split("\n",1)[1].strip()
                payload=f"the cluster **{job}** finished successfully in **{j['used_seconds']} s**. The independent NumPy replay re-executed **6,048** choices.\n\n{card}\n\n{lines[-1][2:]}\n\n[Full scores and intervals](../../outputs/retrieval_research/runs/{runid}/out/independent_mention_full_v1.json) · [Fixed-weight intervention](../../outputs/retrieval_research/diagnostics/tamil_pointer_fixed_full_v1/report.json)"
            else:payload=f"the cluster **{job}** exited {ex['exit_status']} after {j['used_seconds']} s. No verified full pointer accuracy is available; inspect the job logs."
            formatted="\n\n"+payload+"\n\n"
            require("Awaiting independent" in mid or mid==formatted,"result section already edited; preserve and review")
            if mid!=formatted:
                tmp=path.with_suffix(".collect.tmp");tmp.write_text(left+begin+formatted+end+right);tmp.replace(path)
    return dict(result,status=status,state="F",used=j["used_seconds"],exit_status=ex["exit_status"])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--campaign",type=Path,required=True);p.add_argument("--once",action="store_true")
    p.add_argument("--repaired",action="store_true",help="collect only the confirmed 190687 retry")
    a=p.parse_args();state=a.campaign.resolve();d=state.parent/"cycles/editor_role_mention_v1"
    prefix="repair" if a.repaired else "full"
    with (d/("repair_collector.lock" if a.repaired else "collector.lock")).open("a") as l:
        fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:out=once(state,d,a.repaired)
            except subprocess.CalledProcessError as e:
                if e.returncode not in (12,23,30,35,255):raise
                out={"status": "wait","reason": "transport interrupted","returncode": e.returncode}
            out.update(at=now(),job_id=REPAIRED[1] if a.repaired else JOB);write_json(d/(prefix+"_collection.json"),out);print(json.dumps(out),flush=True)
            if out["status"]!="wait" or a.once:break
            time.sleep(30)


if __name__=="__main__":main()
