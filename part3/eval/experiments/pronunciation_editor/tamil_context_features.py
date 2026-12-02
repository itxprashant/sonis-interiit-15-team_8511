"""Validate the actual public MuRIL feature artifacts before fitting a probe."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from frontend.experiments.pronunciation_editor.tamil_context_encoder import (
    CONFIG,
    KINDS,
    PUBLIC,
    SOURCES,
)
from frontend.experiments.pronunciation_editor.tamil_full_frontend import sources
from frontend.experiments.retrieval_research.llm import sha


def obj(path):
    return json.loads(path.read_text())


def load_run(run:Path, source:Path, mode:str):
    expected,n=SOURCES[mode]
    ids=[r["id"] for r in sources(source,expected)]
    rr=obj(run/"out/report.json");manifest=obj(run/"manifest.json");ex=obj(run/"execution.json")
    job,=[j for j in obj(run.parent.parent/"campaign.json")["jobs"] if j["run_id"]==run.name]
    artifact=run/"out/features.npz"
    if not (job["state"]=="F" and int(job["exit_status"])==ex["exit_status"]==0 and ex["snapshot_verified"]
            and job["job_id"]==rr["job"]==ex["job_id"] and manifest["git_sha"]==job["git_sha"]==ex["git_sha"]==rr["git_sha"]
            and rr["archive"]==sha(run/"code.tar")==ex["archive_sha256"]==manifest["code_archive_sha256"]==job["code_archive_sha256"]
            and rr["mode"]==mode and rr["source_sha"]==expected and rr["features_sha"]==sha(artifact)
            and rr["model_sha"]==PUBLIC and rr["config_sha"]==CONFIG and rr["n"]==len(ids)==n and rr["feature_kinds"]==list(KINDS)
            and rr["hidden"]==768 and rr["batch_checks"]==3 and rr["max_batch_drift"]<=.001 and not rr["saw_labels"] and not rr["trained_encoder"]):
        raise ValueError("feature receipt mismatch")
    with np.load(artifact,allow_pickle=False) as z:
        f=z["features"]
        if z.files!=["ids","features"] or z["ids"].tolist()!=ids or f.shape!=(n,3,768) or f.dtype!=np.float32 or not np.isfinite(f).all():
            raise ValueError("incomplete features")
    return rr,ids,f


def load_both(pilot,full,pack):
    small,si,sf=load_run(pilot,pack/"pilot.jsonl","pilot")
    complete,ids,f=load_run(full,pack/"sources.jsonl","full")
    if small["git_sha"]!=complete["git_sha"] or small["tokenizer_files"]!=complete["tokenizer_files"]:
        raise ValueError("pilot/full model differs")
    z={k:i for i,k in enumerate(ids)}
    drift=float(np.max(np.abs(sf-f[[z[i] for i in si]])))
    if drift>.001:raise ValueError("independent A100 extractions differ on pilot sources")
    return complete,z,f,drift
