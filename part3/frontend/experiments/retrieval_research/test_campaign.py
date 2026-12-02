import json

import pytest

from .campaign import (
    charged_hours,
    reconcile,
    remaining,
    reserve,
    resume_source,
    set_budget,
)


def state(budget=24):
    return {"budget_gpu_hours": budget, "jobs": []}


def test_reservations_prevent_overspending_and_duplicate_submission():
    s = state(1)
    reserve(s, "pilot", "00:45:00", "standard", "pilot", ["run"])
    assert remaining(s) == 0.25
    with pytest.raises(ValueError, match="cap"):
        reserve(s, "next", "00:30:00", "standard", "pilot", ["run"])
    with pytest.raises(ValueError, match="already"):
        reserve(s, "pilot", "00:10:00", "standard", "pilot", ["run"])


def test_failed_or_unknown_submission_stays_reserved():
    s = state()
    j = reserve(s, "pilot", "01:00:00", "standard", "pilot", ["run"])
    reconcile(j, {"job_state": "R", "resources_used": {"walltime": "00:10:00"}})
    assert charged_hours(j) == 1
    reconcile(j, {"job_state": "F", "Exit_status": 1, "resources_used": {"walltime": "00:15:00"}})
    assert charged_hours(j) == 0.25  # failed compute counts too
    assert j["exit_status"] == 1


def test_explicitly_unlimited_campaign_still_accounts_for_usage_and_duplicate_jobs():
    s = state()
    set_budget(s, None, "User explicitly removed the GPU-hour ceiling")
    assert remaining(s) is None
    j = reserve(s, "long_run", "25:00:00", "standard", "test_only", ["run"])
    assert charged_hours(j) == 25
    with pytest.raises(ValueError, match="already"):
        reserve(s, "long_run", "00:10:00", "standard", "test_only", ["run"])
    reconcile(j, {"job_state": "F", "Exit_status": 1, "resources_used": {"walltime": "01:30:00"}})
    assert charged_hours(j) == 1.5
    assert s["budget_history"][-1]["previous_hours"] == 24
    assert json.loads(json.dumps(s, allow_nan=False))["budget_gpu_hours"] is None
    with pytest.raises(ValueError, match="authorization"):
        set_budget(s, None, "")


def test_finished_without_usage_does_not_release_reservation():
    s = state()
    j = reserve(s, "pilot", "00:30:00", "debug", "smoke", ["run"])
    reconcile(j, {"job_state": "F", "Exit_status": 0})
    assert charged_hours(j) == 0.5


def test_debug_is_bounded_and_identifiers_are_safe():
    with pytest.raises(ValueError, match="30-minute"):
        reserve(state(), "pilot", "01:00:00", "debug", "smoke", ["run"])
    with pytest.raises(ValueError, match="identifier"):
        reserve(state(), "../escape", "00:10:00", "standard", "smoke", ["run"])


def test_resume_preserves_code_outputs_and_refuses_running_or_successful_sources(tmp_path):
    s = dict(state(), workspace="/workspace")
    job = {"run_id": "first", "state": "R", "exit_status": None, "remote_run": "/workspace/runs/first",
               "git_sha": "old_code", "code_archive_sha256": "old_archive"}
    s["jobs"].append(job)
    manifest = dict(job, remote_workspace=s["workspace"], command=["{python}", "--out", "{out}/answers.jsonl"])
    path = tmp_path/"runs/first/manifest.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="confirmed finished"):
        resume_source(s, "first", tmp_path/"campaign.json")
    job.update(state="F", exit_status=0)
    with pytest.raises(ValueError, match="unsuccessful"):
        resume_source(s, "first", tmp_path/"campaign.json")
    job["exit_status"] = -29
    _, previous, argv = resume_source(s, "first", tmp_path/"campaign.json")
    assert previous["git_sha"] == "old_code"
    assert argv == ["{python}", "--out", "/workspace/runs/first/out/answers.jsonl"]
    job["git_sha"] = "new_code"
    with pytest.raises(ValueError, match="snapshot"):
        resume_source(s, "first", tmp_path/"campaign.json")
