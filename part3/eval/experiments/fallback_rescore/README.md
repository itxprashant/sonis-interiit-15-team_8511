# fallback_rescore

Rescores saved outputs of the fallback reader (`frontend/experiments/escalation/lora/evaluate.py`, set `test_holy`) with the holy `Judge`, so a
reading is judged the way the benchmark judges it: spelling variants folded, day as cardinal or ordinal, currency before or after, ranges by their
two ends, forbidden readings checked. The old score was an exact match against the answer list. No GPU.

    python -m eval.experiments.fallback_rescore.rescore

Input in `outputs/escalation/rescore/`: `<model>.json` (a run's `eval_lora.json`) and `test_holy.jsonl`. Output: `rescore.json`.

Columns: `exact` old score; `judge` holy Judge; `judge_ending` also accepts a Tamil reading that lost only its last word's case ending;
`value_wrong` not accepted and the number does not parse back (the parser is imperfect on Tamil). Hand-added readings cover the test split only, so
validation is the split to decide on.
