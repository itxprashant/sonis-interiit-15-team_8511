# Eval

Agent map for `eval/`: the Part 3 eval sets, how they are built, cleaned and reviewed, how they are scored, and the benchmark that
runs every system over them. Code is the source of truth.

Scoring of the opt-in research systems (`eval/experiments/pronunciation_editor/`, `eval/experiments/retrieval_research/`) is not part of the benchmark. Its notes and commands are in
[research/editor/eval_commands.md](../research/editor/eval_commands.md).

## Layout

```
eval/
  generator/      builds the Gemma sets (Gemma 4 31B on the cluster via vLLM): prompts, briefs, samplers, traps, abbreviations, rare, balance,
                  contrasts, readings, select_seeds, llm, run (stages; `--set main|balance|devr|extra`), validate, values, const; devr.py +
                  devr_freeze.py (dev-R); extra.py (the test-only `extra` slice). README.md, PLAN.md (strategy), BALANCE_PLAN.md (scarce
                  classes), DEVR_PLAN.md (dev-R)
  curation/       clean.py (raw + raw_balance + reviews + patches + rules -> clean), export.py, export_csv.py (-> data/csv), diversity.py
                  (embeddings + clusters), review.html; the clean-time rules fact_fixes, native_numbers, latin_codes, lang_rule;
                  labels_v7.py, labels_v7n.py (the v7 gold overlays in data/labels_v7*)
                  overlap.py (eval rows sharing an 8-word run or an ID / phone / email value with a training file)
  scoring/        text.py (norm, appears_in), p3bridge.py (fact -> p3 spec), p3_score.py (value scorer, a plain module: fact_said, name_said, reply_score, cer) + p3.py (its namespace view for older scripts),
                  llm_judge.py + appendix_b.md (the Gemma judge's prompt, schema, parsing; PS Appendix B verbatim);
                  appendix_a.py (the PS's seeded select and bootstrap CI), cer.py + ps_tools.py (the PS's CER and speaker-similarity tools);
                  devr_meaning.py (dev-R meaning verdict: was each planted surface read with its planted MEANING, catalogue expect /
                  avoid + value check; `python -m eval.scoring.devr_meaning RUN_DIR...`; the tuning metric for the renderer / planner)
  handwritten/    the 100 hand-written mid-term rows (50 + 50) and their builder (rows_pass1..4.py; pass 4 = the non-SMS situations);
                  attack.py + rows_pass5.py (the 26 `hard/` attack rows)
  runner/         the benchmark: config systems store data prep frontends audio judge score report results_csv bench (systems.py: each system declared once); part2_frozen.py (Part 2's submitted inference,
                  part2/scripts/run_inference.sh --system final: the tts stage's default voice, TTS_VOICE=part2_frozen, and generate's);
                  part2_voice.py (TTS_VOICE=part2, run in Part 2's env by jobs/part2_voice.sh: their long_generate from their development
                  folder, not shipped); generate.py (the end-term outputs: ours and the baseline through part2_frozen.py, in the pooled speaker's voice); appendix_c.txt (baseline prompt); ref_voices/ (FLEURS clips: the TTS_VOICE=omnivoice prompts and part2_frozen's speakers without P2C)
  release/        the code.zip: subset.txt, build_code_zip.py, scrub_report.py; hash_models.py (model hashes for freeze.txt); weights.md
  data/           raw/  raw_balance/  clean/ (current)  devr/ (dev-R)  senses_probe/ (dev-S)  handwritten/  hard/ (26 attack rows)  reviews/
                  labels_v7/ labels_v7n/ (gold overlays)  csv/ (flat exports)  bhojpuri/   (README.md: what each is, splits, class counts)
  jobs/           build.sh (generate on the cluster), holy.sh + run.sh (the benchmark), judge.sh (the LLM judge on a finished run),
                  ablate.sh (ablation arms of the final system), sets.sh (the text bench on every set for one tagger), generate.sh
                  (the end-term outputs), part2_voice.sh (Part 2's development env for TTS_VOICE=part2), latency.sh, hash_models.sh,
                  check_baseline.py / check_schema.py / check_tokenizer.py (server checks the jobs call)
  tests/          test_generator.py  test_runner.py  test_systems.py  test_generate.py  test_tts_stage.py  test_baseline_request.py  test_gold_v7.py
                  test_p3_score.py  test_llm_judge.py  test_text.py  test_appendix_a.py  test_cer.py  test_ps_measures.py
  experiments/    midterm_vs_now, mixed_reading_midterm, scorer_audit, tagger_error_analysis, judge_v2,
                  latency (one reply at a time), gold_rescore (finished runs against the merged gold), compute_ledger (GPU hours),
                  endterm_listening (the listening rehearsal), endterm_eval (the Part 4 evaluator on bench clips),
                  final_v7_rescore, final_vs_midterm, homograph_audit, punct_audit, normaliser_check, bhojpuri,
                  fallback_rescore / fallback_speed (the fallback LLM),
                  omnivoice_lang_tags, input_robustness (the sanitizer study),
                  prosody_research (how a fixed reading is spoken: "Opt-in study code"), prosody_goal, questionnaire,
                  ps_optional (the PS's optional directions: "Opt-in study code"),
                  written_form (the §2 written-form study; ps_optional imports its job runner),
                  retrieval_research, pronunciation_editor (Part 3 research diagnostics, not the benchmark)
  RUNBOOK.md      running the benchmark on the cluster: dependencies with versions, known failures
```

## The sets

`eval/data/` holds the frozen Gemma builds `raw/` and `raw_balance/`, `clean/` (**current**: validation and test, split ids pinned in
`clean/splits.json`), `handwritten/` (the 100 mid-term rows), `hard/` (26 attack rows written by Claude, `rows_pass5.py`, on forms the renderer read wrong),
`reviews/`, the v7 gold overlays `labels_v7/` and `labels_v7n/`, and `csv/` (flat exports). Sets, counts, splits and class counts:
`eval/data/README.md`.

`devr/` is the renderer's development set (Gemma-written, harder than `clean/`, `tune` / `hold` split; built by
`python -m eval.generator.run --set devr` + `python -m eval.generator.devr_freeze`): `eval/data/devr/README.md`.
`senses_probe/` (dev-S) is the test set of the short-form meanings (written by Qwen, not Gemma, which writes the training corpus; frozen before any
resolver was scored on it): `eval/data/senses_probe/README.md`. Its generator and the sense resolver it was built for were removed
(`docs/archive/README.md`).

## Run

```bash
shared/jobs/sync.sh smoke|full                 # generate the main set on the cluster (eval/jobs/build.sh); balance-smoke|balance-full for the balance slice
python -m eval.generator.run all --fake --limit 2    # dry run, no GPU: shape test only
python -m eval.curation.clean                  # raw + raw_balance + reviews + patches + rules -> clean (rewrites clean/, never hand-edit it)
python -m eval.curation.diversity              # embeddings + clusters -> clean/diversity.md and a dedupe proposal (needs sentence-transformers, scikit-learn)
python -m eval.curation.overlap --train F [--split train]   # eval text in a training file (run it on train_v7 on the cluster)
python -m eval.release.hash_models check --out DIR NAME=TABLE   # a hashed model against a pinned revision (eval/release/revisions/)
cd eval && python3 -m http.server              # then open localhost:8000/curation/review.html: browse, review, export
python -m eval.handwritten.build               # the 100 mid-term rows (50 per pair); then: python -m eval.curation.latin_codes handwritten
eval/jobs/run.sh smoke|full                    # the benchmark on the cluster (eval/RUNBOOK.md)
pytest eval                                    # offline tests incl. a full fake generator run
```

## The benchmark

`tagger`, `<frontend>@decode`, `@e2e`, `@oracle`, `oracle`, `raw`, and the LLM judge (`judge` stage, Gemma 4 31B under xgrammar): what each
measures, the verdicts, every stage and every env switch with its default are in `eval/runner/README.md`; The cluster setup and failures in
`eval/RUNBOOK.md`. The systems are declared once in `eval/runner/systems.py` and bound to classes in `eval/runner/frontends.py` (`FRONTENDS`):
`spans` (the final system: sanitizer, tagger, P1 planner, span renderer, fallback; levels `decode` and `e2e`), `spans_noplan` (without the
planner), `rules` (the final frontend on the rules-only tagger, `e2e`), `baseline` (the Appendix C completion unchanged) and
`baseline_clean` (the same completions with the talk around the reply cut). Results are in [docs/results.md](../results.md).

The pipeline and its switches are in [part3_overview.md](../part3_overview.md) and `frontend/settings.py`; the bench has stage switches of its
own in `eval/runner/config.py` (`SANITIZE`, `VOICE_GUARD`, `TTS_VOICE`, ...). The default voice is Part 2's submitted inference (`TTS_VOICE=part2_frozen`,
the voice of the end-term outputs; speakers: Part 2's dev enrollees when `P2C` is set, else the shipped `runner/ref_voices/`);
`TTS_VOICE=part2` needs Part 2's development folder, which is not shipped; `TTS_VOICE=omnivoice` is the base-OmniVoice path behind `frontend/bridge/`. Input robustness study: `eval/experiments/input_robustness/README.md`,
[research/input_robustness.md](../research/input_robustness.md). The LLM judge's v2 prompts (`JUDGE_VERSION=v2`) are calibrated in
`eval/experiments/judge_v2/`.

`eval/jobs/run.sh` and `shared/jobs/sync.sh` need `cluster.env` (`cluster.env.example`): `CLUSTER_REMOTE` and `W` have no default.

## Changing it

- A new frontend: `eval/runner/README.md` ("Adding a frontend").
- A fix to the gold: a line in `data/clean/patches.jsonl` (with a `why`), then `python -m eval.curation.clean`; it refuses to write if the change breaks `validate.check_gold`.
- New rows: generate (`generator`), freeze the build in a new `raw_<name>/`, add it to `curation/clean.py`, audit, rebuild. Existing rows keep their split.
- Moving or renaming code: `docs/maintaining.md` (outputs must stay identical).

## Opt-in study code

Nothing below is a default or part of the benchmark.

- **How a fixed reading is spoken** (`eval/experiments/prosody_research/`): the audio the Part 2 voice system makes from the Part 3 handoff;
  protocol, commands and decision rules in its README, findings in [research/prosody_handoff.md](../research/prosody_handoff.md). Own ledger
  `outputs/prosody_research/campaign.json`, own cluster folder `workdir/member_a/member_c_part3_prosody`.
- **The PS's optional directions** (`eval/experiments/ps_optional/`): fix one word in a recording, sound control across scripts, a
  written-to-spoken rewriter. Rules, commands and results in its README, findings in [research/ps_optional.md](../research/ps_optional.md). Own
  ledger `outputs/ps_optional/campaign.json`, own cluster folder `workdir/member_a/member_c_part3_optional`. It imports the job runner and sound
  keys of the written-form study (`eval/experiments/written_form/`, findings [research/voice_written_form.md](../research/voice_written_form.md));
  that study's `build.py` and `codes.py` need renderer modules of their own branch and are not run on main.
