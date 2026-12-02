import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from dataset_generation.data.pronunciation_editor.build import pair
from dataset_generation.data.pronunciation_editor.group_confirmation import (
    construct,
    numeric_pair,
)
from dataset_generation.data.retrieval_research.supervision import write
from frontend.experiments.pronunciation_editor import program_group_confirm as driver
from frontend.experiments.pronunciation_editor.program_choice import request


def test_validation_only_rejects_confirmation_before_loading_any_inputs(tmp_path, monkeypatch):
    def forbidden(*args):
        raise AssertionError("no input may be loaded before mode validation")
    monkeypatch.setattr(driver, "load_tasks", forbidden)
    with pytest.raises(ValueError, match="no confirmation"):
        driver.run(SimpleNamespace(validation_only=True, confirmation_dir=tmp_path, verification=None))
    with pytest.raises(ValueError, match="separate validation-only"):
        driver.mode_check(False, tmp_path, None)
    with pytest.raises(ValueError, match="no confirmation"):
        driver.mode_check(True, None, tmp_path)
    driver.mode_check(True, None, None)
    driver.mode_check(False, tmp_path, tmp_path)


def test_descriptors_use_only_complete_source_candidates_and_language():
    r = numeric_pair(590804, "hi", "money", 3)["original"]
    prepared = [{"id": r["id"], "plans": request(r)["legal_plans"], "encoding_sha256": "fixture"}]
    result = driver.descriptor_rows([r], prepared)
    poisoned = dict(r, target_fact=None, target_span=[0, 0], target_operation="COPY", kind="poison", provenance={})
    assert driver.descriptor_rows([poisoned], prepared) == result
    reversed_p = [dict(prepared[0], plans=prepared[0]["plans"][::-1])]
    flipped = driver.descriptor_rows([r], reversed_p)
    n = len(prepared[0]["plans"])
    assert flipped[0][0][:n] == result[0][0][:n][::-1]
    with pytest.raises(ValueError, match="complete, unique"):
        driver.descriptor_rows([r], [dict(prepared[0], plans=prepared[0]["plans"][:-1])])
    with pytest.raises(ValueError, match="complete unique source"):
        driver.descriptor_rows([r, r], prepared*2)


def exact_checks():
    checks = {"rows": 2160, "feature_maximum_differences": {"hidden": 0.0, "logits": 0.0}, "models": {}}
    for name in driver.RAW_POLICIES:
        checks["models"][name] = {task: {"rows": n, "picks_identical": True, "maximum_logit_difference": 0.0}
                                  for task, n in (("numeric", 720), ("context", 1440))}
    return checks, {"validation_rows": 2160, "validation_policy_rows": 17280}


def test_all_real_features_and_every_policy_need_exact_full_validation():
    checks, contract = exact_checks()
    driver.check_validation(checks, contract)
    changes = []
    x = deepcopy(checks); x["models"].pop("group_consistency"); changes.append(x)
    x = deepcopy(checks); x["feature_maximum_differences"]["hidden"] = 1e-8; changes.append(x)
    x = deepcopy(checks); x["models"]["descriptor_offsets"]["context"]["maximum_logit_difference"] = 1e-12; changes.append(x)
    x = deepcopy(checks); x["models"]["index_original"]["context"]["rows"] = 1439; changes.append(x)
    for changed in changes:
        with pytest.raises(ValueError, match="validation"):
            driver.check_validation(changed, contract)


def test_contract_checksum_is_checked_before_models_or_data(tmp_path):
    (tmp_path/"contract.json").write_text('{"changed": true}\n')
    with pytest.raises(ValueError, match="submission-pinned"):
        driver.verify_contract(SimpleNamespace(frozen=tmp_path, contract_sha="wrong"), {}, {})


def test_confirmation_opening_keeps_both_complete_hash_bound_cohorts(tmp_path):
    cohorts, balance, _ = construct(set())
    manifest = tmp_path/"manifest.json"
    manifest.write_text(json.dumps({"cue_balance": balance}))
    hashes = {}
    for name, pairs in cohorts.items():
        path = tmp_path/(name+".pairs.jsonl")
        write(path, pairs)
        hashes[name] = driver.sha(path)
    contract = {"files": {"confirmation_manifest.json": driver.sha(manifest)}, "confirmation_sha256": hashes}
    tasks = {"numeric": {"train": [pair(101, "en", "quantity", "train", 0)],
                              "validation": [pair(102, "en", "quantity", "validation", 0)]}}
    assert driver.open_confirmation(tmp_path, contract, tasks) == cohorts
    (tmp_path/"context.pairs.jsonl").write_text((tmp_path/"context.pairs.jsonl").read_text()+"\n")
    with pytest.raises(ValueError, match="confirmation bytes"):
        driver.open_confirmation(tmp_path, contract, tasks)
