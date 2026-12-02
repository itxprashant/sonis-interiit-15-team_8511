"""The holy bench CLI. What it measures and how to run it: README.md. The cluster setup and failures: RUNBOOK.md.

    python -m eval.runner.bench <stage> [args]

    items                     the frozen item list                         -> items.json
    tag [rules]               the tagger (a final_v7 .pt or an m_ind folder); rules: tagger/rule_tagger.py -> labels_tagger.json | labels_rules.json
    xlit decode|e2e [rules]   IndicXlit + rerank for that level's tags     -> xlit_<level>.json (xlit_e2e_rules.json)
    run <frontend> [level]    a frontend (frontends.py), default level e2e -> trace_<frontend>@<level>.jsonl, meta_*.json
    tts                       OmniVoice for every text in AUDIO            -> wav/, tts.json
    asr core|flex|whisper|whisper_v3  transcripts (whisper_v3: the PS's CER tool) -> asr_<name>.json
    sv                        speaker similarity, WavLM-SV (the PS's tool) -> sv.json
    judge                     Gemma 4 31B judges every text (JUDGE_URL)    -> judge_gemma.json
    score                     verdicts and the report                      -> rows/*.csv, joined.jsonl, REPORT.md
"""
from __future__ import annotations

import sys

from .audio import stage_asr, stage_sv, stage_tts
from .data import stage_items
from .frontends import stage_run
from .prep import stage_tag, stage_xlit


def stage_judge():
    from .judge import stage_judge as run  # the LLM judge: a vLLM server, stdlib HTTP
    run()


def stage_score():
    from .score import (
        stage_score as run,  # imports eval.scoring + pandas: only this stage needs them
    )
    run()


STAGES = {"items": stage_items, "tag": stage_tag, "xlit": stage_xlit, "run": stage_run, "tts": stage_tts, "asr": stage_asr, "sv": stage_sv,
          "judge": stage_judge, "score": stage_score}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in STAGES: sys.exit(__doc__)
    STAGES[sys.argv[1]](*sys.argv[2:])
