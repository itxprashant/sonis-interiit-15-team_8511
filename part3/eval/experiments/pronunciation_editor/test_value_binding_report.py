import json
from types import SimpleNamespace

import pytest

from dataset_generation.data.pronunciation_editor.build import pair
from dataset_generation.data.retrieval_research.supervision import write
from frontend.experiments.pronunciation_editor.value_binding import (
    POLICY,
    decode_for,
    source_requests,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import request_hash, sha

from . import value_binding_report
from .report import prediction


def test_matched_report_preserves_zeros_scores_both_variants_and_rejects_missing_rows(tmp_path, monkeypatch):
    data = tmp_path/"data"; run = tmp_path/"job/out"; run.mkdir(parents=True)
    p = pair(804, "en", "identifier", "validation", 7)
    write(data/"parent/source.pairs.jsonl", [p]); requests = source_requests([p])
    write(data/"requests.jsonl", requests)
    rows = {p[s]["id"]:p[s] for s in ("original", "mutation")}
    responses, refs = [], []
    for req in requests:
        row = rows[req["source_id"]]
        op = "DIGITS" if req["variant"] == "masked" else "QUANTITY"
        index = next(i for i,plan in enumerate(req["legal_plans"]) if plan["operation"] == op)
        responses.append({"id": req["id"], "texts": [json.dumps({"plan": index})], "request_sha256": request_hash(req)})
        if req["variant"] == "masked":
            refs.append(prediction(row, req["legal_plans"][index]))
    write(data/"parent/references.jsonl", refs); write(run/"responses.jsonl", responses)
    config = {"rows": 4, "pilot_only": True, "files": {"requests.jsonl":sha(data/"requests.jsonl")}}
    parent = {"cohorts": {"validation_numeric":{"source": "source.pairs.jsonl", "references": {
        name:{"file": "references.jsonl"} for name in
        ("frozen_prefix","group_augmentation","index_augmentation","descriptor_offsets")}}}}
    write_json(data/"manifest.json", config)
    monkeypatch.setattr(value_binding_report,"load_prepared",lambda _:(config,parent))
    archive=run.parent/"code.tar"; archive.write_bytes(b"checked snapshot fixture")
    write_json(run.parent/"execution.json",{"exit_status": 0,"snapshot_verified": True,"archive_sha256": sha(archive)})
    write_json(run.parent/"manifest.json",{"code_archive_sha256": sha(archive),"git_sha": "snapshot",
                                             "models": {"judge_qwen35":"model"}})
    write_json(run/"responses.config.json",dict(decode_for("judge_qwen35"),
        requests_sha256=sha(data/"requests.jsonl"),git_sha="snapshot",model="model"))
    write_json(run/"protocol.json",{"policy": POLICY,"model_role": "judge_qwen35","pilot_only": True,"no_fitting": True,
        "posthoc_on_exposed_confirmation": True,"deterministic_algorithms": True,
        "prepared_manifest_sha256": sha(data/"manifest.json"),"config_sha256": sha(run/"responses.config.json")})
    write_json(run/"responses.metrics.json",{"complete": True,"n": 4})
    result=value_binding_report.score(SimpleNamespace(data=data,run=run,out=run/"scored"))
    task=result["tasks"]["validation_numeric"]
    for suffix in ("", "_fixes"):
        assert task["reports"]["surface"+suffix]["slices"]["all"]["complete_edit"]==0
        assert task["reports"]["masked"+suffix]["slices"]["all"]["complete_edit"]==2
    invariant=task["value_invariance"]
    assert invariant["surface"]["leading_zero"]["invariant_decisions"]==1
    assert invariant["surface"]["leading_zero"]["both_correct"]==0
    assert invariant["masked"]["leading_zero"]["both_correct"]==1
    assert result["error_source_rows"]==2
    (run/"responses.jsonl").write_text("".join(json.dumps(r)+"\n" for r in responses[:-1]))
    with pytest.raises(ValueError,match="complete unique"):
        value_binding_report.score(SimpleNamespace(data=data,run=run,out=run/"incomplete"))
