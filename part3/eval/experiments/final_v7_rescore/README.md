# final_v7_rescore

**Question.** Before the new (v7) tagger exists: how do the current taggers (m_ind, L_final) score on validation against the
new v7 gold (`eval/data/labels_v7/val.jsonl`) versus the old 14-tag gold the runner used (`eval.runner.data.gold_labels` over
`eval/data/clean/final.jsonl`, split validation)? What does the new gold make them miss?

**Inputs.** `outputs/v5_renderer/bench/{mind_val,lfinal_regex}/labels_tagger.json` (per whitespace word `B-LEAF.lang` labels, V2 form),
the two golds above. No models, no GPU, no network.

    python -m eval.experiments.final_v7_rescore.rescore [--out PATH.md] [--pred NAME=PATH ...]

**Criterion.** Exact span F1 (same start, end, class), micro and per class, in the 14-tag space (`TO14` maps TITLE/SHORT to
ABBREVIATION, SCORE to CARDINAL on both the model output and the v7 gold) and in the v16-leaf space against the new gold only.
Language accuracy on exact matches is the language of the span's first token. Old-gold spans come from `span_runs` on the gold
labels (a language change inside a span starts a new gold span there, as the runner's gold labels do).

**Result.** `rescore.md` (written by the script, copied to this folder by default).
