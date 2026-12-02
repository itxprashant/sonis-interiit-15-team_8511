# tagger_error_analysis

**Question.** On the last holy-bench run, where is the MuRIL tagger wrong, which of those errors are real and which are a
difference between the eval set's class definitions and the labelling prompt it was trained on, and which errors in the
output text would better tagging fix?

**Inputs.** A finished run folder (`items.json`, `labels_tagger.json`, `rows/spans.csv`): by default
`outputs/holy/v7_rules_judge_smoke/` (run `v7_rules`, test split, rescored 15 Nov). The hand-written run
`outputs/holy_v10_hw/` has only `rows/`, so it gets one table. No models, no GPU.

    python -m eval.experiments.tagger_error_analysis.analyze
    RUN=<run folder> HW=<hand-written run folder> python -m eval.experiments.tagger_error_analysis.analyze

**Outputs.** `outputs/tagger_error_analysis/tables.md` (13 tables) and `examples.json` (every non-exact span, with the
tagger's labels, confidence and context).

**Criterion.** A span is "lost by the tags" when `regex@decode` (gold tags) reads it right and `regex@e2e` (tagger tags)
does not: same readers, only the labels differ.

**Result (2026-11-15).** Report: `docs/archive/reports/tagger_error_analysis.md`. Reported 92.0 % of facts tagged right is 98.4 %
without the word-joined ranges the prompt defines as two facts; the tags cost 17 of 865 test facts in text (10 of them
ranges) and 24 of 292 hand-written facts, 18 of which `tag_ok` marks as tagged right.

**Caveat.** It reads the test split. Use it to choose work, not to write fixes; rerun on a `validation` run for that.
