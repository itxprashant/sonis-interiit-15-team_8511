"""Independently replay a collected construction experiment from its sources and decisions."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import tarfile
from pathlib import Path

from dataset_generation.data.pronunciation_editor.role_constructions import sha
from dataset_generation.data.retrieval_research.supervision import read
from frontend.experiments.pronunciation_editor.role_adaptation import RUNTIME
from frontend.experiments.pronunciation_editor.role_study import (
    ARMS,
    COHORTS,
    GUARD,
    PACK,
    POLICIES,
    POLICY,
    REHEARSAL,
    WEIGHTS,
    admission,
    bind_heads,
    historical_replay,
    load_inputs,
    reports,
)
from frontend.experiments.retrieval_research.campaign import write_json
from shared.paths import ROOT


def obj(p):
    return json.loads(p.read_text(encoding="utf-8"))


def measurable(x):
    return type(x) in (int,float) and math.isfinite(x) and x>0


def audit(run,data_root,runs,pilot):
    out=run/"out"; file=out/"report.json"; r=obj(file); ex=obj(run/"execution.json"); m=obj(run/"manifest.json")
    if (r["policy"]!=POLICY or r["pilot"] is not pilot or not r["complete"] or r["seed"]!=4
            or r["data_sha256"]!=PACK or r["guard_sha256"]!=GUARD or r["numeric_train_sha256"]!=REHEARSAL
            or r["git_sha"]!=m["git_sha"] or r["git_sha"]!=ex["git_sha"] or ex["exit_status"]!=0
            or m["seed"]!=ex["seed"] or not ex["snapshot_verified"] or ex["verified_source_files"]<len(RUNTIME)
            or ex["archive_sha256"]!=m["code_archive_sha256"] or ex["archive_sha256"]!=sha(run/"code.tar")
            or r["allocated_checks_passed"]!=5 or r["selected_step"]!="fixed_final"
            or not r["zero_adapter_matches_historical_prefix"] or not r["disabled_backbone_exact_after_fitting"]
            or r["natural_holdout_read"] or r["fresh_confirmation_read"] or not measurable(r["peak_gpu_bytes"])
            or any(not measurable(r[k]) for k in ("seconds","reference_seconds","report_seconds"))):
        raise ValueError("successful matching allocated run with full provenance required")
    if set(r["runtime_sources"])!=set(RUNTIME):raise ValueError("runtime inventory changed")
    with tarfile.open(run/"code.tar") as archive:
        for f in RUNTIME:
            if hashlib.sha256(archive.extractfile(f).read()).hexdigest()!=r["runtime_sources"][f] or sha(ROOT/f)!=r["runtime_sources"][f]:
                raise ValueError("runtime differs from the submitted source: "+f)
    _,features=bind_heads(runs)
    if (r["head_digests"]!={n:v[2] for n,v in WEIGHTS.items()} or r["versions"]!=features["versions"]
            or r["model_identity_sha256"]!=hashlib.sha256(json.dumps(features["model"],sort_keys=True).encode()).hexdigest()):
        raise ValueError("old learned controls, tokenizer/model or libraries differ")
    if pilot:
        if r["pilot_report_sha256"] is not None:raise ValueError("pilot cannot depend on another run")
    else:
        p=runs/"editor_role_lora_pilot_01"
        if (r["pilot_report_sha256"]!=sha(p/"out/report.json") or obj(p/"manifest.json")["git_sha"]!=r["git_sha"]
                or obj(p/"out/independent_role_audit_v1.json")["report_sha256"]!=r["pilot_report_sha256"]):
            raise ValueError("full run lacks same-snapshot audited pilot")
    _,dev,evaluation,_,_,schedule=load_inputs(data_root,pilot)
    if (obj(out/"schedule.json")!=schedule or r["schedule_sha256"]!=sha(out/"schedule.json")
            or r["counts"]!={k:len(rows) for k,rows in evaluation.items()}
            or set(r["performance"])!=set(ARMS)):
        raise ValueError("training schedule, exposure or evaluation changed")
    for i,arm in enumerate(ARMS):
        s=r["performance"][arm]; d=out/arm; hist=obj(d/"trajectory.json")
        if (len(schedule)!=(3 if pilot else 288) or not s["head_changed"] or s["steps"]!=len(schedule)
                or [v["step"] for v in hist]!=list(range(1,len(schedule)+1))
                or any(not math.isfinite(v[k]) for v in hist for k in ("context_ce","numeric_ce","js","grad_norm"))
                or not any(v["grad_norm"]>0 for v in hist) or (i<3 and any(v["js"]!=0 for v in hist))
                or (i==3 and not any(v["js"]>0 for v in hist))
                or s["consistency_weight"]!=(.5 if i==3 else 0.) or not s["frozen_parameter_versions_unchanged"]
                or s["head_parameters"]!=1313547 or s["exact_reloaded_probe_rows"]!=2
                or s["adapter_parameters"]!=(245760 if i>=2 else 0)
                or (not measurable(s["adapter_max_abs_gradient"]) if i>=2 else s["adapter_max_abs_gradient"]!=0)
                or not measurable(s["fit_seconds"]) or not measurable(s["eval_seconds"])
                or sha(d/"trained.pt")!=s["checkpoint_sha256"] or sha(d/"trajectory.json")!=s["trajectory_sha256"]):
            raise ValueError("incomplete matched fitting/checkpoint evidence: "+arm)
    preds={}; inventory={}
    for name in POLICIES:
        preds[name]={}
        for cohort in COHORTS:
            f=f"predictions/{name}/{cohort}.jsonl"; inventory[f]=sha(out/f);preds[name][cohort]=read(out/f)
    if inventory!=r["prediction_files"]:raise ValueError("complete immutable decision files required")
    scores,contrasts,failed=reports(dev,evaluation,preds)
    if (scores!=r["results"] or contrasts!=r["contrasts"] or admission(scores,contrasts,pilot)!=r["admission"]
            or historical_replay(runs,preds,pilot)!=r["historical_replay"] or failed!=read(out/"failures.jsonl")
            or len(failed)!=r["failed_rows"] or sha(out/"failures.jsonl")!=r["failures_sha256"]):
        raise ValueError("source execution, comparisons, errors, admission or previous decisions did not replay")
    receipt={"all_checks_pass": True,"pilot": pilot,"git_sha": r["git_sha"],"job_id": ex["job_id"],"archive_sha256": ex["archive_sha256"],
        "report_sha256": sha(file),"source_rows": r["counts"],"policies": len(POLICIES),"prediction_files": len(inventory),
        "executed_decisions": len(POLICIES)*sum(r["counts"].values()),"failed_memberships": len(failed),
        "steps_per_arm": len(schedule),"allocated_projection_and_reload_checks_verified_in_report": True,
        "torch_checkpoints_reloaded_on_local_cpu": False,"admission": r["admission"]}
    destination=out/"independent_role_audit_v1.json"
    if destination.exists():
        if obj(destination)!=receipt:raise ValueError("existing independent audit differs")
    else:write_json(destination,receipt)
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("run","data-root","runs"):p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--pilot",action="store_true");a=p.parse_args()
    print(json.dumps(audit(a.run,a.data_root,a.runs,a.pilot),sort_keys=True))


if __name__=="__main__":main()
