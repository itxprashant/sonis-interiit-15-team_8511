# decouple_check: the identity gate for the engine / rules decoupling

**Question.** Does a move of language knowledge from Python into the rule set (docs/plans/rules_decoupling.md) leave every
output unchanged? **Inputs.** eval/data/labels_v7/{val,test,devr,hw} (gold labels), eval/data/bhojpuri validation (gold tags),
clean validation with the shipped tagger B_s4's labels (copy in the ignored outputs/decouple_check/inputs/, from the cluster bench
run `fix_clean_val`). **Criterion.** 0 rows differ for a pure refactor; any intended change is listed and justified.

```
python -m frontend.experiments.decouple_check.check snapshot outputs/decouple_check/base.jsonl   # before the move
python -m frontend.experiments.decouple_check.check compare outputs/decouple_check/base.jsonl    # after: exit 1 on any difference
```

G5 and G7 (same folder, the plan's gates):
```
python -m frontend.experiments.decouple_check.check snapshot-decisions outputs/decouple_check/base.decisions.jsonl
python -m frontend.experiments.decouple_check.check compare-decisions outputs/decouple_check/base.decisions.jsonl
python -m frontend.experiments.decouple_check.check snapshot-tests outputs/decouple_check/base.failing_tests.txt   # runs pytest (slow)
python -m frontend.experiments.decouple_check.check compare-tests outputs/decouple_check/base.failing_tests.txt
```
