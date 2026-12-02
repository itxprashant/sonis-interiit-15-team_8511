from types import SimpleNamespace

import pytest

from .backbone_cycle import action, frozen_job, full_seconds, log_run


def test_full_admission_needs_success_and_never_duplicates_an_existing_job():
    success = {"state": "F", "exit_status": 0, "job_id": "1.cluster"}
    for state in ("Q", "R", "submitting"):
        assert action({"state": state}, None) == "wait"
    assert action(dict(success, exit_status=1), None) == "failed"
    assert action(dict(success, poll_error="transport"), None) == "wait"
    assert action(success, None) == "admit"
    assert action(success, {"state": "Q", "job_id": "2.cluster"}) == "wait"
    assert action(success, {"state": "F", "job_id": "2.cluster", "exit_status": 0}) == "finish"
    with pytest.raises(ValueError, match="ambiguous"):
        action(success, {"state": "submitting"})
    with pytest.raises(ValueError, match="successful pilot"):
        action(dict(success, exit_status=1), {"state": "Q", "job_id": "2.cluster"})


def test_full_walltime_uses_complete_timing_and_has_no_accuracy_gate():
    metrics = {"n": 150, "generated": 150, "complete": True, "seconds": 20}
    assert full_seconds(80, metrics) == 750
    assert full_seconds(80, dict(metrics, accuracy=0)) == full_seconds(80, dict(metrics, accuracy=1))
    for bad in (dict(metrics, n=149), dict(metrics, complete=False), dict(metrics, seconds=float("nan"))):
        with pytest.raises(ValueError, match="complete measured"):
            full_seconds(80, bad)


def test_only_bound_exposed_jobs_can_continue():
    job = {"phase": "exposed_backbone_compatibility", "queue": "standard", "ngpus": 1,
        "command": ["python", "-m", "frontend.experiments.pronunciation_editor.backbone_control", "infer",
                 "--model-role", "judge_qwen35", "--data-sha", "bound"]}
    frozen_job(job, "judge_qwen35", "bound")
    for role, sha in (("judge_large", "bound"), ("judge_qwen35", "different")):
        with pytest.raises(ValueError, match="declared"):
            frozen_job(job, role, sha)


def test_logbook_keeps_history_and_restart_cannot_duplicate_an_entry(tmp_path):
    p = tmp_path/"LOGBOOK.md";old = "# History\n\n## Entries\n\nOld entry bytes.\n";p.write_text(old)
    args = SimpleNamespace(logbook=p, out=tmp_path)
    job = {"run_id": "example", "job_id": "1.cluster", "git_sha": "frozen", "requested_seconds": 100,
               "used_seconds": 20, "exit_status": 1}
    log_run(args, job);first = p.read_text()
    log_run(args, job)
    assert p.read_text() == first and first.endswith("Old entry bytes.\n")
    assert first.count("automatic exposed backbone record") == 1
