"""the cluster entry point: the study's answer job (``eval/experiments/questionnaire/job.py answer``) on the Bhojpuri questions.

    python -m eval.experiments.bhojpuri.q_job answer --model sarvam --out DIR [--select REGEX]
    BHO_RECORDS_FILE=<real_records.jsonl> python -m eval.experiments.bhojpuri.q_job answer ...     # round 2: questions from real text

``job.answer`` asks every record of ``items.records()``; here that function is pointed at the Bhojpuri records only (in
memory, for this process), so the study's code runs unchanged: same vLLM generation, sampling, seed 4, Sarvam tokenizer
repair and output format (``<out>/<model>/answers.jsonl``). Needs ``RESEARCH_MANIFEST`` (models.<name>, models.env_vllm).
With ``BHO_RECORDS_FILE`` the records come from that JSONL (round 2, ``real_questions.py build``) instead of the designed set.
"""
from __future__ import annotations

import os
import sys

from eval.experiments.bhojpuri.questionnaire import records
from eval.experiments.questionnaire import items, job

if os.environ.get("BHO_RECORDS_FILE"):
    from eval.experiments.bhojpuri.real_questions import records_from_file
    items.records = records_from_file
else:
    items.records = records

if __name__ == "__main__":
    sys.exit(job.main())
