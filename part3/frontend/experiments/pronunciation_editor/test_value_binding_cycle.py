from types import SimpleNamespace

import pytest

from .value_binding_cycle import action, frozen_job, full_seconds, log_run


def test_complete_300_request_timing_cannot_select_on_pilot_accuracy():
    metrics = {"n": 300, "generated": 300, "complete": True, "seconds": 20}
    assert full_seconds(80, metrics) == 750
    assert full_seconds(80, dict(metrics, accuracy=0)) == full_seconds(80, dict(metrics, accuracy=1))
    for bad in (dict(metrics, n=150), dict(metrics, generated=299), dict(metrics, seconds=float("nan"))):
        with pytest.raises(ValueError, match="complete measured"):
            full_seconds(80, bad)
    success = {"state": "F", "exit_status": 0, "job_id": "1.cluster"}
    assert action(success, None) == "admit"
    assert action(success, {"state": "R", "job_id": "2.cluster"}) == "wait"
    assert action(dict(success, exit_status=1), None) == "failed"
    with pytest.raises(ValueError, match="ambiguous"):
        action(success, {"state": "submitting"})


def test_only_new_bound_prompt_experiments_can_advance():
    job = {"phase": "exposed_value_binding_compatibility", "queue": "standard", "ngpus": 1,
        "command": ["python", "-m", "frontend.experiments.pronunciation_editor.value_binding", "infer",
                 "--model-role", "baseline", "--data-sha", "bound"]}
    frozen_job(job, "baseline", "bound")
    with pytest.raises(ValueError, match="declared"):
        frozen_job(dict(job, phase="exposed_backbone_compatibility"), "baseline", "bound")
    with pytest.raises(ValueError, match="declared"):
        frozen_job(job, "judge_qwen35", "bound")
    with pytest.raises(ValueError, match="declared"):
        frozen_job(job, "baseline", "changed")


def test_matched_log_records_each_variant_and_preserves_all_prior_history(tmp_path):
    p = tmp_path/"LOGBOOK.md"; old = "# History\n\n## Entries\n\nOld entry bytes.\n"; p.write_text(old)
    args = SimpleNamespace(logbook=p, out=tmp_path)
    job = {"run_id": "example", "job_id": "1.cluster", "git_sha": "frozen", "requested_seconds": 100,
               "used_seconds": 20, "exit_status": 0}
    scores = {n:{"slices": {"all": {"complete_edit": v}}} for n,v in
              (("surface",0),("surface_fixes",1),("masked",2),("masked_fixes",2))}
    result = {"pilot_only": True, "model_role": "baseline",
        "metrics": {"loaded_parameters": 100, "seconds": 2, "peak_memory_bytes": 1000},
        "tasks": {"exposed_context": {"reports": scores,"rows": 2,"valid_json": {"surface": 1,"masked": 2}}}}
    log_run(args, job, result); first = p.read_text(); log_run(args, job, result)
    assert p.read_text() == first and first.endswith("Old entry bytes.\n")
    assert "`surface`: raw **0/2**, shared fixes **1/2**, valid JSON **1/2**" in first
    assert "`masked`: raw **2/2**, shared fixes **2/2**, valid JSON **2/2**" in first
    assert first.count("automatic numeral-visibility record") == 1
