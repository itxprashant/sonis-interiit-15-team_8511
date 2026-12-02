# rule_audit

**Question.** Which tags can a deterministic rule decide with near-certainty (on clean text), so the tagger never gets
a vote there? For each candidate rule: precision vs the Gemma labels, and fixes/breaks vs V2's predictions.

**Inputs.** `shared.paths.GEMMA_TRAIN` (real rows, all splits, `claude_synth*` excluded); V2 prediction files
(`*_preds_V2_*.jsonl`, passed with `--v2-dir`). Acronym lexicon: `dataset_generation/data/synthetic/v4/lexicon/acronyms_curated.tsv`.

**Run.** `python -m frontend.experiments.rule_audit --rules v2 --v2-dir <folder with V2 preds>` (about 1 min, CPU).
Outputs `outputs/rule_audit/<v1|v2>/{gemma_audit.md,gemma_audit.json,v2_audit.md}` with disagreement samples.
`v1` = first naive rules, `v2` = tightened after reading the disagreements (`rules.py`, `RULES_V2`).

**Criterion.** Keep a rule if precision ≥ 99% after hand-judging who is right in the disagreements.

**Result (2026-11-03, v2 rules).** See LOGBOOK. Keep: handle, UPI, url, title_abbr, money, time_colon, time_ampm,
ordinal_native, acro_L (98.7 vs Gemma, ~all remaining disagreements are Gemma wrong), acro_W (Gemma systematically
wrong: tags NEET/NATO/UNESCO/SEBI LETTERS against its own prompt). Drop: bare 10-digit phone (account vs mobile needs
context), ordinal_en (date vs rank needs context), frac_unicode (no data). Convention decision needed: hashtags.

**Short forms (2026-11-03).** `short_forms_audit.py` checks `frontend/data/short_forms.tsv` (loader
`frontend/common/short_forms.py`): near-certain short forms only, 42k expansions on the real rows, no wrong one in the samples.
