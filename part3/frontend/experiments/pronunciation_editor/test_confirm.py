import copy
import json

import pytest

from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .confirm import ARMS, RUNTIME_FILES, audit_checkpoints, parity


def fixture(tmp_path):
    run, current = tmp_path/"run"/"out", tmp_path/"live"
    for relative in RUNTIME_FILES:
        for root in (run.parent/"code", current):
            p = root/relative; p.parent.mkdir(parents=True, exist_ok=True); p.write_text("fixed code\n")
    write_json(run.parent/"execution.json", {"exit_status": 0, "git_sha": "frozen"})
    write_json(run/"comparison.json", {})
    for arm in ARMS:
        d = run/arm
        cfg = {"git_sha": "frozen", "arm": arm, "caps": {"train": 0, "validation": 0}, "steps": 800,
                   "initial_trainable_sha256": "same", "schedule_sha256": "same", "train_sha256": "train",
                   "validation_sha256": "validation", "encoder_files": {"base": "same"}}
        write_json(d/"config.json", cfg); write_json(d/"heads.pt", {"dummy": "fixture"})
        (d/"validation_predictions.jsonl").write_text("[]\n")
        write_json(d/"freeze.json", {"files": {name: sha(d/name) for name in ("config.json", "heads.pt")},
                   "validation_predictions_sha256": sha(d/"validation_predictions.jsonl")})
    return run, current


def test_confirmation_refuses_changed_runtime_or_checkpoint_before_data_is_opened(tmp_path):
    run, current = fixture(tmp_path)
    cfg, audit = audit_checkpoints(run, current_code=current)
    assert set(cfg) == set(ARMS) and len(audit["runtime_sources"]) == len(RUNTIME_FILES)
    path = run/"consistency"/"heads.pt"; path.write_text("changed")
    with pytest.raises(ValueError, match="checkpoint"):
        audit_checkpoints(run, current_code=current)
    (current/RUNTIME_FILES[0]).write_text("changed")
    with pytest.raises(ValueError, match="runtime source"):
        audit_checkpoints(run, current_code=current)


def test_validation_reload_must_match_choices_and_logits():
    saved = [{"id": "a", "pick": 1, "plan": {"operation": "DIGITS"}, "logits": [.2, .9]}]
    assert parity(saved, saved)["maximum_logit_difference"] == 0
    different = copy.deepcopy(saved); different[0]["logits"][0] += .1
    with pytest.raises(ValueError, match="logits"):
        parity(saved, different)
    different[0]["pick"] = 0
    with pytest.raises(ValueError, match="choices"):
        parity(saved, different)


def test_context_architecture_requires_its_extra_source_and_matched_flags(tmp_path):
    run, current = fixture(tmp_path)
    extra = "frontend/editor/context_model.py"
    for root in (run.parent/"code", current):
        p = root/extra; p.parent.mkdir(parents=True, exist_ok=True); p.write_text("fixed context readout\n")
    for arm in ARMS:
        d = run/arm; cfg = json.loads((d/"config.json").read_text()); cfg["context_attention"] = True
        write_json(d/"config.json", cfg)
        frozen = json.loads((d/"freeze.json").read_text()); frozen["files"]["config.json"] = sha(d/"config.json")
        write_json(d/"freeze.json", frozen)
    _, audit = audit_checkpoints(run, current_code=current)
    assert extra in audit["runtime_sources"]
    (current/extra).write_text("changed context readout\n")
    with pytest.raises(ValueError, match="runtime source"):
        audit_checkpoints(run, current_code=current)
    d = run/ARMS[0]; cfg = json.loads((d/"config.json").read_text()); cfg["context_attention"] = False
    write_json(d/"config.json", cfg)
    with pytest.raises(ValueError, match="architectures"):
        audit_checkpoints(run, current_code=current)


def test_grounded_freeze_binds_extra_supervision_code_and_matched_weights(tmp_path):
    run, current = fixture(tmp_path)
    extras = ("frontend/editor/context_model.py", "frontend/experiments/pronunciation_editor/grounding.py",
              "dataset_generation/data/pronunciation_editor/context_scope.py")
    for relative in extras:
        for root in (run.parent/"code", current):
            p = root/relative; p.parent.mkdir(parents=True, exist_ok=True); p.write_text("frozen supervision\n")
    for arm in ARMS:
        d = run/arm; cfg = json.loads((d/"config.json").read_text())
        cfg.update(context_attention=True, grounding_weight=1.)
        write_json(d/"config.json", cfg)
        frozen = json.loads((d/"freeze.json").read_text()); frozen["files"]["config.json"] = sha(d/"config.json")
        write_json(d/"freeze.json", frozen)
    _, audit = audit_checkpoints(run, current_code=current)
    assert all(name in audit["runtime_sources"] for name in extras)
    (current/extras[1]).write_text("changed supervision\n")
    with pytest.raises(ValueError, match="runtime source"):
        audit_checkpoints(run, current_code=current)
    inference_files = tuple(p for p in RUNTIME_FILES if p != "frontend/experiments/pronunciation_editor/train.py")
    _, inferred = audit_checkpoints(run, current_code=current, runtime_files=inference_files)
    assert extras[0] in inferred["runtime_sources"] and extras[1] not in inferred["runtime_sources"]
    (current/extras[0]).write_text("changed inference\n")
    with pytest.raises(ValueError, match="runtime source"):
        audit_checkpoints(run, current_code=current, runtime_files=inference_files)
    d = run/ARMS[0]; cfg = json.loads((d/"config.json").read_text()); cfg["grounding_weight"] = 0.
    write_json(d/"config.json", cfg)
    with pytest.raises(ValueError, match="grounding"):
        audit_checkpoints(run, current_code=current)


def test_number_masking_requires_its_frozen_source_and_same_encoding_for_every_arm(tmp_path):
    run, current = fixture(tmp_path)
    extra = "frontend/editor/value_mask.py"
    for root in (run.parent/"code", current):
        p = root/extra; p.parent.mkdir(parents=True, exist_ok=True); p.write_text("fixed number masking\n")
    for arm in ARMS:
        d = run/arm; cfg = json.loads((d/"config.json").read_text()); cfg["mask_number"] = True
        write_json(d/"config.json", cfg)
        frozen = json.loads((d/"freeze.json").read_text()); frozen["files"]["config.json"] = sha(d/"config.json")
        write_json(d/"freeze.json", frozen)
    _, audit = audit_checkpoints(run, current_code=current)
    assert extra in audit["runtime_sources"]
    (current/extra).write_text("changed numerical representation\n")
    with pytest.raises(ValueError, match="runtime source"):
        audit_checkpoints(run, current_code=current)
    d = run/ARMS[0]; cfg = json.loads((d/"config.json").read_text()); cfg["mask_number"] = False
    write_json(d/"config.json", cfg)
    with pytest.raises(ValueError, match="numeral encoding"):
        audit_checkpoints(run, current_code=current)
