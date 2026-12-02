import copy

import pytest

from dataset_generation.data.retrieval_research.supervision import read

from .agentic import synthesis_requests
from .compiler_probe import verify_training_tasks
from .test_agentic_cycle import example


def test_compiler_ablation_binds_tasks_to_original_checked_training(tmp_path):
    checked = [example()]
    synthesis_requests(checked, tmp_path)
    tasks, requests = read(tmp_path/"tasks.jsonl"), read(tmp_path/"synthesis_requests.jsonl")
    verify_training_tasks(tasks, requests, checked)
    wrong = copy.deepcopy(tasks)
    wrong[0]["evidence"]["train"]["orig"] = "4 kg"
    with pytest.raises(ValueError, match="cited source"):
        verify_training_tasks(wrong, requests, checked)
    with pytest.raises(ValueError, match="checked training"):
        verify_training_tasks(tasks, requests, [dict(checked[0], split="heldout")])
    with pytest.raises(ValueError, match="complete unique"):
        verify_training_tasks(tasks, requests+requests, checked)


def test_compiler_ablation_rejects_changed_prompt_and_unbound_citation(tmp_path):
    checked = [example()]
    synthesis_requests(checked, tmp_path)
    tasks, requests = read(tmp_path/"tasks.jsonl"), read(tmp_path/"synthesis_requests.jsonl")
    wrong = copy.deepcopy(requests)
    wrong[0]["messages"][-1]["content"] += " "
    with pytest.raises(ValueError, match="request or training citation"):
        verify_training_tasks(tasks, wrong, checked)
    wrong = copy.deepcopy(tasks)
    wrong[0]["allowed_evidence"].append("validation")
    with pytest.raises(ValueError, match="request or training citation"):
        verify_training_tasks(wrong, requests, checked)
