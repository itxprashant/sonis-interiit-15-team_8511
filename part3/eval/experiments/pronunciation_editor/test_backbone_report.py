import json
from types import SimpleNamespace

from dataset_generation.data.pronunciation_editor.build import pair
from dataset_generation.data.retrieval_research.supervision import write
from frontend.experiments.pronunciation_editor.backbone_control import (
    DECODE,
    POLICY,
    source_requests,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import request_hash, sha

from . import backbone_report
from .report import prediction


def test_complete_report_reads_relative_reference_paths_and_binds_responses(tmp_path, monkeypatch):
    data = tmp_path/"data"; run = tmp_path/"job/out"; run.mkdir(parents=True)
    p = pair(804, "en", "money", "validation", 7)
    write(data/"source.pairs.jsonl", [p]); requests = source_requests([p])
    write(data/"requests.jsonl", requests)
    rows = [p["original"], p["mutation"]]; responses, refs = [], []
    for row, req in zip(rows, requests):
        index = next(i for i, plan in enumerate(req["legal_plans"]) if plan["fact"] == row["target_fact"]
                     and plan["operation"] == row["target_operation"] and [plan["start"],plan["end"]] == row["target_span"])
        responses.append({"id": row["id"], "texts": [json.dumps({"plan": index})], "request_sha256": request_hash(req)})
        refs.append(prediction(row, next(plan for plan in req["legal_plans"] if plan["operation"] == "COPY")))
    write(data/"references.jsonl", refs); write(run/"responses.jsonl", responses)
    config = {"rows": 2, "pilot_only": True, "files": {"requests.jsonl":sha(data/"requests.jsonl")},
        "cohorts": {"validation_numeric":{"source": "source.pairs.jsonl", "references": {
            name:{"file": "references.jsonl"} for name in
            ("frozen_prefix","group_augmentation","index_augmentation","descriptor_offsets")}}}}
    write_json(data/"manifest.json", config)
    monkeypatch.setattr(backbone_report, "load_prepared", lambda _:config)
    archive = run.parent/"code.tar"; archive.write_bytes(b"checked snapshot fixture")
    write_json(run.parent/"execution.json", {"exit_status": 0,"snapshot_verified": True,"archive_sha256": sha(archive)})
    write_json(run.parent/"manifest.json", {"code_archive_sha256": sha(archive),"git_sha": "snapshot",
                                               "models": {"judge_qwen35":"model"}})
    write_json(run/"responses.config.json", dict(DECODE,requests_sha256=sha(data/"requests.jsonl"),
                                                 git_sha="snapshot",model="model"))
    write_json(run/"protocol.json", {"policy": POLICY,"model_role": "judge_qwen35","pilot_only": True,"no_fitting": True,
        "posthoc_on_exposed_confirmation": True,"deterministic_algorithms": True,
        "prepared_manifest_sha256": sha(data/"manifest.json"),"config_sha256": sha(run/"responses.config.json")})
    write_json(run/"responses.metrics.json", {"complete": True,"n": 2})
    result = backbone_report.score(SimpleNamespace(data=data,run=run,out=run/"scored"))
    task = result["tasks"]["validation_numeric"]
    assert task["rows"] == task["valid_json"] == 2
    assert task["reports"]["candidate"]["slices"]["all"]["complete_edit"] == 2
    assert task["reports"]["frozen_prefix"]["slices"]["all"]["complete_edit"] == 0
    assert result["frozen_inference_unchanged"] and result["scorer_sha256"]
