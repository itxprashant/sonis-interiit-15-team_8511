import json
from types import SimpleNamespace

import pytest

from dataset_generation.data.retrieval_research.supervision import read, write

from . import reader_cycle
from .llm import request_hash


def test_cycle_stops_before_labels_or_training_when_calibration_fails(tmp_path, monkeypatch):
    models = {}
    for name, family in (("baseline", "mistral"), ("judge_gemma31", "gemma4")):
        path = tmp_path / name
        path.mkdir()
        (path / "config.json").write_text(json.dumps({"model_type": family}))
        models[name] = str(path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"models": models, "git_sha": "fixture", "remote_workspace": str(tmp_path)}))
    monkeypatch.setenv("RESEARCH_MANIFEST", str(manifest))
    raw = tmp_path / "raw"
    row = {"orig": "3 kg", "tag": "MEASURE", "lang": "en", "pair": "hi-en", "words": ["3", "kg"],
               "left": [], "right": [], "level": "new_form", "family": "MEASURE", "raw_text_sha256": "query"}
    for split in ("train", "validation"):
        write(raw / f"{split}.jsonl", [dict(row, id=split, split=split)])
    bank = tmp_path / "bank.jsonl"
    write(bank, [dict(row, id="bank", orig="7 kg", raw_text_sha256="bank", reading="seven kilograms",
                     review_status="accepted", provenance={"raw": "public_corpus", "closed_model_review": False,
                     "reading_teacher": "mistral/fixture", "reading_teacher_open": True,
                     "reading_judge": "gemma/fixture", "reading_judge_open": True})])
    controls, expected = tmp_path / "controls.jsonl", tmp_path / "expected.jsonl"
    write(controls, [{"id": "control"}]); write(expected, [{"id": "control", "acceptable": []}])
    out, data = tmp_path / "out", tmp_path / "data"
    calls = []

    def process(argv, **kwargs):
        calls.append(argv[2])
        if argv[2].endswith(".llm"):
            requests = read(argv[argv.index("--requests")+1])
            write(argv[argv.index("--output")+1], [{"id": r["id"], "request_sha256": request_hash(r),
                                                     "texts": ["three kilograms"], "scores": [0.0]} for r in requests])
            return SimpleNamespace(returncode=0)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(reader_cycle.subprocess, "run", process)
    monkeypatch.setattr("sys.argv", ["reader_cycle", "--inputs", str(raw), "--bank", str(bank),
                       "--data-dir", str(data), "--out", str(out), "--control-requests", str(controls),
                       "--control-expected", str(expected), "--retrieval", "character"])
    with pytest.raises(SystemExit, match="candidate_judgments failed"):
        reader_cycle.main()
    assert calls == ["frontend.experiments.retrieval_research.llm", "frontend.experiments.retrieval_research.judge"]
    assert not (data / "decisions").exists()
    assert not (out / "evidence").exists()
    assert json.loads((out / "stages.json").read_text())[-1]["exit_status"] == 1
