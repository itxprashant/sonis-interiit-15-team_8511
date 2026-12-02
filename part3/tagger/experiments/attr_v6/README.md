# attr_v6: tagger v6 (goal 2, 2026-11-19)

Plan: `docs/archive/plans/tagger_v6_goal2.md`; live state: `docs/archive/plans/sprint_state.md`; schema: `shared/tags_v6.py`, `docs/components/tags_v6.md`.

**Question.** Does a two-level tagger (level 1 = parent BIO CRF NUM / CODE / ABBR / NAME; level 2 = `leaf.context` subclass per span)
match goal-1's best flat v16 CRF (`e2_v5_plus_v1`) on leaves and add usable context attributes for the renderer?

**Inputs.** v5a-labelled rows (`tagger_v5/data/v5_train.jsonl`, `v5_dev.jsonl`, later `gemma_v1_rule16`) + the Gemma attribute pass
(`dataset_generation/data/tagging_v6/attr.py` -> `tagger_v6/data/attrs_<set>[_i].jsonl`, field `spans`) + D2/D3 synth
(`tagging_v6/write.py`). Open-model data only. Validation for every choice; test untouched.

**Files.**
- `gold_attrs.py` gold subclasses on validation (F1 rules) -> `outputs/tagger_v6/gold_attrs.json` (oracle + acceptance).
- `train.py` the trainer (heads ind / mask / fact / tok / flat16; `--level1 v16 --init --freeze` = goal-1 model + attr head).
- `arms.tsv`, `jobs/train.sh` (`submit -v ARMS=a+b`): train, then eval validation without (`eval/`) and with attributes (`eval_attrs/`).

**Criterion.** Rank arms on dev leaf span F1 and dev level-2 precision (the attribute ceiling, +0.4 others, is below seed noise),
then e2e validation; a v6 arm replaces `e2_v5_plus_v1` only if its leaf F1 / e2e others do not drop beyond seed noise and its
attributes never lose a span (eval_attrs >= eval).

**Results.** See `docs/archive/plans/sprint_state.md` and the report `docs/reports/tagger_v6_goal2.md`.
