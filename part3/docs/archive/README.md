# Archive

Docs that no longer describe the current system, and the records of past restructures. The docs index is [../README.md](../README.md).
Files in this folder keep the paths of their day in plain text. Their markdown links were re-pointed when they moved, so the links still
resolve. Apply the "was / now" tables below to any other old path.

## 2026-12-01: frontend deepening (main)

The frontend's runtime seams made deeper, outputs unchanged (`docs/plans/frontend_architecture_deepening.md`; byte-identity and speed:
`eval/experiments/frontend_speed/`, `docs/LOGBOOK.md` 1 Dec). **Everything in this section is at commit `38965528`**, the last commit before:
`git checkout 38965528 -- <path>`.

Moved, still current:

| was | now |
|---|---|
| three MuRIL masked-LM scoring loops: `Transliterator._pieces` / its own model loading (`frontend/common/xlit_rerank.py`), `SenseRanker`'s scorer (`frontend/planner/sense_mlm.py`), `Reranker.pll` (`frontend/fallback/rerank.py`) | `frontend/common/mlm_scorer.py` `MaskedLMScorer` (`Transliterator.scorer`, shared by `SenseRanker`; `spelling_ranker/train/train.py` uses it for its PLL baseline) |
| `tagger.v7.load_tagger`, the bench's own tagger choice in `eval/runner/prep.py` | `tagger.load` (`tagger/__init__.py`) |
| a tagger's `__call__(raw, words, pair)` / `tag(...)` as the frontend's seam, `_LabelsOnly` (`tagger/tests/regress/run.py`) | one method on every tagger, `decode(word_lists, pairs, ids=None) -> [TagResult]` |
| `pair_of`'s `languages.NATIVE` / `DEFAULT_PAIR` / `guess_native` (`frontend/renderer/pipeline.py`), `tokens.py`'s `languages.CODES` / `script_of_char` | `frontend/common/scripts.py` `natives`, `DEFAULT_PAIR`, `guess_native`, `native_of_char`, `native_class` (the renderer's rule book) |
| (2 Dec) `frontend/renderer/scripts.py`, which five `frontend/common` modules imported upward; `short_forms`' `from frontend.renderer.engine import engine` for its two cue lexicons | `frontend/common/scripts.py`: the rule-book lookups call `scripts.provide`'s book, set in `frontend/__init__.py`; `scripts.cue(name, word)` |
| `ExprError`, `_check` of `frontend/common/reading/rulebook/expr.py` (the renderer imported them, loading the legacy rulebook package) | `frontend/common/reading/expr_subset.py` (`check`; the old module re-exports both) |

Removed: `frontend/fallback/rerank.py` (`Reranker`: LLM logprob + 0.2 x MuRIL pseudo-log-likelihood; outside the parse-only path,
only `spelling_ranker/train/train.py` used its scorer).

## 2026-12-01: docs audit (branch `docs/parent-docs`)

Plans and reports written for code that is gone. Paths in current docs and code were rewritten; `docs/LOGBOOK.md` and history files were not.

| was | now | why |
|---|---|---|
| `docs/plans/renderer_v6_plan.md` | `plans/` | written against the regex renderer's `route` (removed 29 Nov); the planner it asked for is built (`frontend/planner/`) |
| `docs/plans/regex_rulebook_next.md` | `plans/` | next steps for the regex renderer's rule book, never started; the regex renderer was removed on 29 Nov |
| `docs/plans/sense_resolver_p2.md` | `plans/` | the learned sense resolver (P2), removed on 29 Nov; its dev-S probe set stays (`eval/data/senses_probe/`) |
| `docs/reports/regex_renderer_audit.md` | `reports/` | structure audit of the removed regex renderer (27 Nov) |
| `docs/reports/tagger_failure_dossier.md` | `reports/` | the V2 tagger's losses through the regex renderer (19 Nov), both replaced; the final tagger's errors are `reports/tagger_problems.md` |

## 2026-11-29: endterm cleanup (branch `endterm`)

Dead and duplicated code removed before the end-term freeze. **Everything below is at commit `58a95763`** (tag `pre-track-merge`
locally), the last commit before the removal: `git checkout 58a95763 -- <path>`. Per-commit detail: `docs/LOGBOOK.md`, 29 Nov.

Moved, still current:

| was | now |
|---|---|
| the bench's own xlit and label/attr merge (`eval/runner/prep.xlit_for` body, `frontends.py`) | `frontend/renderer/pipeline.py` `SpanFrontend` seams (`StoredTags`, `LiveXlit`, `StoredXlit`) |
| scattered `os.environ` reads of `RIME_ATTRS`, `RIME_PLAIN_SHORT`, `RIME_SOURCE_READER`, `RIME_FALLBACK` | `frontend/settings.py` `RenderConfig` |
| `eval/runner/store.p3lib` (exec of `p3_score.py`) | `eval/scoring/p3_score.py` as a plain module |
| `eval/experiments/fallback_interp/check_examples.py` | `frontend/fallback/tests/test_examples.py` |
| `dataset_generation/data/gemma_labels/serve_vllm.py` (same code) | `shared/jobs/serve_vllm.py` |
| the two CRF copies, `tagger/muril.py` and `tagger/experiments/two_level/train.py` (`mind.py` and `final_v7/train.py` imported one) | `tagger/crf.py` |
| `Net`, `label_set`, `batchify`, `predict` of `tagger/experiments/final_v7/train.py` | `tagger/v7.py` (the trainer imports them) |

Removed (code at `58a95763`):

| what | paths at `58a95763` |
|---|---|
| fallback parts outside the parse-only path | the confidence, plain-word and abbreviation triggers in `frontend/fallback/escalator.py`, `frontend/fallback/thresholds.tsv`, `VLLMProposer`, `RecordingProposer`, `CachedProposer`, the renderer's "unsure: LLM first" branch; studies `frontend/experiments/escalation/` (LoRA adapter route), `eval/experiments/fallback_thresholds/`, `eval/experiments/fallback_interp/` |
| reading-library parts the span renderer never called | `frontend/common/reading/tags/{range,score,letters,name,plain,abbreviation}.py`, dead readers in `identifier` / `dates` / `tables`, 53 unread `namespace()` names; `RIME_PLAIN_FIXES` (read only in `tags/plain.py`) |
| frontend small pieces | `frontend/renderer/spans.from_pred_v6`, `Span.min_conf`, `frontend/common/sanitize.speech_problems` |
| frontend data | `frontend/data/third_party/`, `frontend/data/import_tables.py`, `frontend/data/titles_extra.tsv` |
| frontend experiment | `frontend/experiments/fact_inventory/` |
| eval dead code | `p3_score.py` tails, `config.LEVELS`, `judge.CONTROLS`, `Frontend.env`, `llm_judge.reply_changed`, the `prep.py` MurilTagger branch, `eval/runner/tools/omnivoice/` |
| eval experiments that ran removed frontends | `eval/experiments/devr_baseline/`, `eval/experiments/midterm_vs_now/job.sh` (its README and results stay) |
| bench stages | `lat:ours` / `lat:sarvam` in `eval/jobs/holy.sh` (commit eec1b58d; the latency study's imports were already gone) |
| Claude-written synthetic generators (fed only the dropped `claude_synth*` rows and the old markup) | `dataset_generation/data/synthetic/{v3,specs,templates,check_data.py}`, `synthetic/v4/` except `{__init__,acronyms,english_words}.py` and `lexicon/acronyms_curated.tsv` (still read by frozen `rule_audit`); `synthetic/templates_all.jsonl` stays (eval generator dedupe); `dataset_generation/experiments/synth_writer_bakeoff/` |
| labelling prompts never used for training data | `dataset_generation/data/tagging_v2/` (v4a, never run at scale) + `dataset_generation/tests/test_tagging_v2_prompt.py`; `dataset_generation/data/gemma_labels/prompt_compact.py` (only the `cfp8` smoke; gemma_v1's full runs used `prompt.py`, SYSTEM sha1 7547a3a8ac); `dataset_generation/data/senses/` |
| shared | `shared/lid.py`; `shared/semiotic.py` verbalizer attributes and `canonicalize()` (it keeps `TAGGER_CLASSES`, `TAGGER_LANGS`); the re-exports of `shared/__init__.py`; `paths.TAGGER_EXPERIMENTS`, `paths.SENSES_PROBE` |

## 2026-11-29: discontinued on branch `tagger-interim`

The final system is the `m_ind` tagger (`tagger/mind.py`) + the span renderer (`frontend/renderer/`). A final tagger on the v7 schema
(`tagger/experiments/final_v7/`) is in training and will replace m_ind with minimal changes. Everything else that composed or compared
systems was removed. **All of it is on branch `docs/audit` @ commit `b88b2bc`** (pushed to origin), the last commit before the removal:

```bash
git worktree add ../rime-audit b88b2bc               # a full checkout with everything below
git checkout b88b2bc -- frontend/wfst                # or bring one path back into your branch
git show b88b2bc:frontend/regex_based/GUIDE.md
```

Moved, still current:

| was | now |
|---|---|
| `frontend/regex_based/{__init__,parse,readings,tables,tokens,spoken_text}.py`, `tags/`, `verbalisers/`, `rulebook/`, `rules/`, `languages/` | `frontend/common/reading/` (the reading library; imports `frontend.common.reading`) |
| `frontend/regex_based/markup/romaniser.py` | `frontend/common/reading/romaniser.py` |
| `frontend/regex_based/tests/handwritten_eval/`, `tests/test_languages.py` | `frontend/common/reading/tests/` |
| `shared.paths.REGEX_RULES` | `shared.paths.READING_RULES` |
| the m_ind decode in `tagger/experiments/attr_v6/train.py` (`Net --head ind`, `predict_long`) + `two_level/train.py` `CRF` | `tagger/mind.py` `MindTagger` (same parameter names; `tagger/tests/test_mind.py`) |
| `docs/components/regex_frontend.md`, `regex_new_language.md` | `docs/archive/` (this folder) |

Removed (code at `b88b2bc`):

| what | paths at `b88b2bc` |
|---|---|
| WFST frontend | `frontend/wfst/`, `docs/components/wfst_grammars.md`; experiments `frontend/experiments/{wfst_grammar_run,wfst_grammar_iter,wfst_vs_bert_rerank,grammar_spike_money,span_coverage,rulebook_parity}/`; the `wfst` extra |
| regex renderer (the composed frontend) | `frontend/regex_based/{render,route,pipeline,rule_labels}.py`, `markup/`, `GUIDE.md`, `tests/` (run_all.sh, goldens), and the bench frontends `regex`, `rules`, `regex_fb`, `wfst` |
| sense resolver (P2; the P1 planner `frontend/planner/{plan,cues}.py` was restored on 29 Nov, `frontend/experiments/plan_spans/`) | `frontend/planner/{resolver,senses}.py`, `frontend/experiments/sense_p2/`, the tooling in `dataset_generation/data/senses/*.py` (the data files stay), `eval/curation/sense_verify.py`, `eval/generator/senses_probe.py`, `eval/jobs/senses.sh`; bench frontend `plan2` |
| phrase-by-phrase handoff | `frontend/handoff/` |
| synthetic v4 markup tools | `dataset_generation/data/synthetic/v4/{check,labels,service,orchestrate,backend_loop,backend_pi}.py`, `synthetic/validate.py`, `dataset_generation/tests/test_synth_v4.py`, `tagger/data/token_gold_425/build/build_synth.py` |
| old tagger experiments | `tagger/experiments/{tagger_bakeoff,tagger_prompt_probe,tagger_heads_ablation,tagger_pooling,tagger_embedding_style,gold_425_runners}/` |
| eval experiment | `eval/experiments/midterm_eval_attack/` |

Discontinued checkpoints (weights stay on the cluster, nothing loads them by default):

| checkpoint | was | why |
|---|---|---|
| V2_s1234 (the cluster `workdir/member_b/rime-train/out/models/v1/models/V2_s1234`) | the old runtime default (`tagger/muril.py`) | must not ship: trained on `gemma_v1` including Claude-written rows (PS §9) |
| `e2_v5_plus_v1` (`workdir/member_a/tagger_v5/runs/`) | v5 sprint best | superseded by m_ind |
| `L_final` (`workdir/member_a/tagger_v6/runs/`) | goal 2's pre-registered final | superseded by m_ind |
| `out4_1b_r4` (the cluster `workdir/member_b/esc_lora_bundle/out4_1b_r4`) | the regex fallback's LLM adapter | must not ship (PS §9); its frontend is removed |

Frozen experiments that import removed code stay in the tree as records. Their tests are not collected or are skipped (root
`conftest.py`); run them from a `b88b2bc` worktree.

## 2026-11-28: docs reorganised

`docs/` had 22 files at the top level, and finished sprint plans sat next to live ones. On 2026-11-28 (branch `docs/audit`) the current
docs moved into folders and the superseded ones moved here. Links and repo-root `docs/...` paths in code and in current docs were rewritten
to the new places. `docs/LOGBOOK.md` and the files in this folder were not rewritten.

Moved into a folder, still current:

| was | now |
|---|---|
| `docs/{shared,dataset_generation,tagger,tags,tags_v5,tags_v6,frontend,regex_frontend,wfst_grammars,fallback,eval}.md` | `docs/components/`, same names |
| `docs/cluster.md`, `docs/cluster_reference.md`, the cluster usage manual (PDF) | `docs/cluster/cluster.md`, `cluster_reference.md`; the manual was removed (a site document that names the host) |
| `docs/archive.md` | `docs/archive/README.md` (this file) |
| `docs/research/{architectures,book_sections,code-mixed-text-sources,glossary,scoring,text_normalization,track1_part3_literature_raw,track1_part3_reading_start}.md` | `docs/research/literature/` |
| `docs/research/{part3_research_agents_notes,part3_research_checkpoint_2026_11_18,pronunciation_editor,pronunciation_editor_architecture,retrieval_research,sarvam_role_adapter_architecture}.md`, the eight `docs/research/tamil_*.md` role and reader studies (not `tamil_audio_delivery_handoff.md`), `docs/plans/part3_research_resume.md` | `docs/research/editor/` |
| the editor and retrieval research notes and commands inside `docs/frontend.md` (432 lines), `docs/eval.md` (345) and `docs/dataset_generation.md` (116) | moved verbatim to `docs/research/editor/{frontend,eval,data}_commands.md`; each component map keeps a pointer |

Archived:

| was | now | why |
|---|---|---|
| `docs/plans/grammar_build_plan.md` | `plans/` | written against the 500-reply eval and the p3 markup, both obsolete; the grammars it planned are built (`components/wfst_grammars.md`) |
| `docs/plans/wfst_bert_rerank.md` | `plans/` | plan of 2 Nov; the experiment is done and frozen (`frontend/experiments/wfst_vs_bert_rerank/`) |
| `docs/plans/scorer.md` | `plans/` | scorer v4, removed on 2026-11-05; `eval/runner` and `eval/scoring` replaced it |
| `docs/plans/tagging.md` | `plans/` | tagger annotation v1 notes; the labels now live in `components/tags.md`, `tags_v5.md` and `tags_v6.md` |
| `docs/plans/repo_restructure_plan.md` | `plans/` | done on 2026-11-05 (next section) |
| `docs/plans/tagger_two_level_sprint.md`, `docs/plans/sprint_state_v5.md` | `plans/` | the v5 sprint's plan and live state (18-19 Nov); results in `reports/tagger_v5_sprint.md` |
| `docs/plans/tagger_v6_goal2.md`, `docs/plans/sprint_state.md` | `plans/` | goal 2's plan and live state (19 Nov); results in `reports/tagger_v6_goal2.md` |
| `docs/plans/PARALLEL_AGENT_PROMPT_prosody.md` | `plans/` | a one-off brief for the prosody study's agent; the study's notes are `research/prosody_handoff.md` |
| `docs/reports/member_a_history.md`, `PROJECT_CONTEXT.md`, `ESCALATION_CONTEXT.md` | `reports/` | snapshots of 4 Nov: a day log (24 Oct to 4 Nov), the whole project, and the escalation layer that became `frontend/fallback/` |
| `docs/reports/red_team_report.md` | `reports/` | what the mid-term hand-written rows test (4 Nov) |
| `docs/reports/regex_renderer_v2.md` | `reports/` | renderer v2 of 27 Oct; its layers became modules on 6 Nov (last section) |
| `docs/reports/tagger_error_analysis.md` | `reports/` | the MuRIL tagger's errors on the 15 Nov run; it fed prompt v4a (`tagging_v2/`, never run at scale), and `reports/tagger_failure_dossier.md` (19 Nov) redid the analysis |
| `docs/reports/replies_gemini_report.html` | `reports/` | a review page for an early draft of the test set |
| `docs/reports/wfst_bert_rerank_report.{html,pdf}`, `docs/reports/wfst_grammars_real_data.{html,pdf}` | `reports/` | results of finished experiments (2-3 Nov, in LOGBOOK); their `make_report.py` now writes here |
| `docs/midterm/`, `docs/reports/midterm_*` | `midterm/` | the mid-term submission, done |
| `docs/research/harvest_plan.md` | `research/` | the harvest it planned is built (`dataset_generation/data/harvest/`) |
| `docs/reference/baseline.md` | `reference/` | baselines for scorer v4 (`plans/scorer.md`) |
| `docs/reference/Rime.pdf` | `reference/` | the first PS (51 pages), superseded by `Rime_Updated.pdf` (`reference/ps.md`) |
| `docs/reference/part3_research-1.pdf` | `reference/` | the first Part 3 research report (22 Oct) |
| (split out of `docs/wrong_cases.md`) | `wrong_cases_research_2026-11-18.md` | the research branch's notes on wrong cases (18 Nov), moved out so `wrong_cases.md` lists open cases only |

## 2026-11-05: the code restructure

Everything in this section exists at git tag **`pre-restructure`** = commit **`a27ffdb`** (branch `member_a/holy_eval`, the last commit before the
restructure). To read or run any of it:

```bash
git worktree add ../rime-old pre-restructure          # a full checkout of the old layout
git show a27ffdb:frontend_pipeline/eval/eval_v2/bench.py
```

Paths in the left column are as they were at that commit. The old layout is also why history files (`docs/LOGBOOK.md`,
`docs/reports/`, `docs/plans/`) still name `frontend_pipeline/`, `normaliser/` and `eval_set/`: they are not rewritten.

### Removed

| removed | what it was | main result | why it went |
|---|---|---|---|
| `eval/experiments/prosody_research/` (27 files), `frontend/handoff/pause.py`, `frontend/handoff/tests/conftest.py` (left out at the tagger-v5 merge, 2026-11-27) | `tagger-v5-sprint`'s 18 Nov snapshot of the audio-delivery study (`547e148`) and its fitted pause predictor; the conftest marked those tests and two handoff tests as expected failures | The pause predictor did not beat "pause at the comma"; the study's results are in its report | The 18 Nov snapshot was stale; the current study (24 Nov, `2a0063f`) was merged into `main` later on 27 Nov as `eval/experiments/prosody_research/`. `pause.py` came back with it (only the study imports it); the handoff conftest stays out; `main` keeps the promoted handoff of 25 Nov |
| `frontend_pipeline/eval/eval_v2/`, `data/eval_v2/` (5 MB of results in `results_v1/`) | The four-system benchmark of branch `member_b/eval-v2`: ours vs the WFST frontend vs Gemma 31B vs sarvam-m, as text and after TTS → ASR, on 1,088 replies (500 generated + 588 hand-labelled real) and a 64-line lookup-table slice | Run `v1` (2026-11-03), text reply score: ours 95.8 (94.7–96.8), WFST 94.3 (93.2–95.4), raw input 9.3, oracle 99.4. Gemma and sarvam-m did not run (vLLM environment); Whisper did not run either | Replaced by `eval/runner` (the holy bench), which scores the same systems on `eval/data/clean`. Its WFST wrapper moved to `frontend/wfst/pipeline.py` |
| `frontend_pipeline/eval/audio_bench/` | SageMaker-era audio benchmark: text systems → OmniVoice → Whisper + Indic-Transcribe core/flex, on the 500 handwritten replies | Run 1 (2026-10-24), reply score text / heard flex-mixed / heard Whisper: raw 3.1 / 29.3 / 22.5; sarvam-m 82.6 / 87.4 / 83.6; the previous regex system 98.1 / 91.5 / 89.8; oracle 99.9 / 90.5 / 89.1 | Same stages now live in `eval/runner/audio.py` |
| `frontend_pipeline/eval/text_e2e/` | Oracle vs lookup tagger through the renderer on the 500 replies (text only) | The oracle frontend scores above 99 (its test asserts it): the ceiling check | The holy bench's `oracle` row does this on the current set |
| `frontend_pipeline/eval/scorer/`, `data/scorer_val/` (35 MB on disk), `data/recreate_scorer_val.sh`, the `scorer` console script, `pyproject` extra `l1` | The Part 3 scorer v4 (`docs/plans/scorer.md`): L1 span F1, L2 text match, L3 dual-ASR; systems `identity`, `oracle`, `sarvam`, `wfst_tagger`, `frontend`; a frozen val set from public sources plus a human sheet | Frozen decisions are in `docs/plans/scorer.md` | Only the current scorer is kept: `eval/runner` + `eval/scoring`. Kept from it: the baseline prompt (`eval/runner/appendix_c.txt`), the span matcher the tagger bake-off uses (`tagger/experiments/tagger_bakeoff/l1.py`), and the val set's text hashes (`dataset_generation/data/harvest/blocked_hashes.txt`) so a rebuilt training pool is unchanged |
| `frontend_pipeline/data/enroll/hi_enroll.wav` | A Hindi-only voice the old scorer cloned | – | The bench clones the FLEURS clips `eval/runner/ref_voices/ref_{hi,ta}` |
| `normaliser/xlit.py` | The first transliteration model (torch, 241 lines) | Used by `frontend_train_e2e` (97.40 reply score with V1 + xlit, 2026-11-02) | Superseded by the IndicXlit port and rerank in `frontend/common/` |
| `shared`: `scorer_bucket`, `SCORER_BUCKET`, `SCORER_VAL`, `scorer_workdir`, `ENROLL` | The old scorer's coarse class buckets and paths | – | Nothing uses them |

### Moved

| was | now |
|---|---|
| `eval_set/` generator, validators | `eval/generator/` |
| `eval_set/clean.py`, `export.py`, `review.html` | `eval/curation/` |
| `eval_set/text.py`, `p3bridge.py` and `normaliser/p3lib/score.py` | `eval/scoring/` |
| `eval_set/handwritten/`, `eval_set/data/`, `eval_set/jobs/` | `eval/handwritten/`, `eval/data/`, `eval/jobs/` |
| `frontend_pipeline/eval/holy/` | `eval/runner/` (`tools/omnivoice` too) |
| `normaliser/wfst/` | `frontend/wfst/` |
| `normaliser/p3lib/` (the regex frontend), `frontend_pipeline/adapter.py`, `pipeline.py` | `frontend/regex_based/` |
| `frontend_pipeline/eval/eval_v2/wfst_frontend.py` | `frontend/wfst/pipeline.py` |
| `frontend/regex_based/tags/*.canonical_*`, `tags/ordinal.hindi_agree`, the Tamil and Hindi steps in `route.py` / `render.py` (2026-11-27) | the rulebook: readers in `frontend/regex_based/rules/<lang>/<CLASS>.star`, hooks in `rules/<lang>/context.py`; audit `docs/reports/regex_renderer_audit.md` |
| the parse functions of `frontend/regex_based/tags/` (`parse_v1`, `parse_more`, `parse_pre` of dates, clock, cardinal, measure, ordinal, fraction, identifier, email, and money's strict rupee parser) (2026-11-27) | parse rules in `frontend/regex_based/rules/common/<CLASS>.star`; money, clock and date resolvers stay in `tags/` and are named by the rules |
| `normaliser/escalate/` | `frontend/fallback/` |
| `normaliser/{indicxlit,xlit_rerank,short_forms,lexicon}.py`, `normaliser/data/` | `frontend/common/` |
| `frontend_pipeline/data/handwritten_eval/` | `frontend/regex_based/tests/handwritten_eval/` |
| `experiments/<name>/` | `<owner>/experiments/<name>/`: tagger (`tagger_bakeoff`, `tagger_prompt_probe`, `tagger_heads_ablation`), frontend (`fact_inventory`, `grammar_spike_money`, `wfst_grammar_run`, `wfst_grammar_iter`, `wfst_vs_bert_rerank`, `rule_audit`, `frontend_train_e2e`), eval (`midterm_eval_attack`), dataset_generation (`synth_writer_bakeoff`) |
| `tagger/eval/` | `tagger/experiments/gold_425_runners/` |
| `dataset_generation/data/token_gold_425/` | `tagger/data/token_gold_425/` |
| `frontend_pipeline/eval/spans/`, `eval/escalation/` | `frontend/experiments/span_coverage/`, `frontend/experiments/escalation/` |
| `experiments/LOGBOOK.md`, `experiments/README.md` | `docs/LOGBOOK.md`, `docs/experiments.md` |

### Changed behaviour: none

After every phase the regex and WFST outputs on every row of `eval/data/clean`, the score tables and the `clean` rebuild were
byte-identical to the old layout. The WFST grammars now read their number words from `frontend/common/data/numerals.json`
(generated from the regex frontend by `python -m frontend.common.data.build_numerals`, with a test that keeps them equal).

### Older names (the 2026-11-01 restructure)

LOGBOOK entries and research notes before 2026-11-01 use these names. Right-hand paths are **as of the tag** `pre-restructure`; apply the "Moved" table above to get today's location.

| Old | New |
|---|---|
| `tn/semiotic.py`, `tn/preprocess.py`, `tn/harvest/rng.py` | `shared/semiotic.py`, `shared/preprocess.py`, `shared/rng.py` |
| `tn/harvest/` (`python -m tn.harvest`) | `dataset_generation/data/harvest/` (`python -m dataset_generation.data.harvest`) |
| `tn/tag/` (`python -m tn.tag`) | `experiments/tagger_bakeoff/` (`python -m experiments.tagger_bakeoff`) |
| `tn/tag/sample.py`, `from_bench.py`, `probe.py`, `slot.py` | `experiments/tagger_bakeoff/sample_exp.py`, `dataset_generation/data/token_gold_425/from_bench.py`, `experiments/tagger_prompt_probe/{probe,slot}.py` |
| `bench_tag/code/*` | `tagger/eval/` (`tagger_prompt`→`window_codec`, `tagging_rules`→`span_repair`, `tag_eval_sm`→`eval_vllm`) |
| `bench_asr/` | `frontend_pipeline/eval/audio_bench/` |
| `scorer/` (`python -m scorer`) | `frontend_pipeline/eval/scorer/` (`python -m frontend_pipeline.eval.scorer`) |
| `scorer/dataset/`, `data/scorer/` | `frontend_pipeline/data/scorer_val/` |
| `frontend/p3/` | `normaliser/p3lib/` (library), `normaliser/tests/`, `dataset_generation/data/synthetic/`, `frontend_pipeline/data/handwritten_eval/` |
| `frontend/tagger_heads/` | `experiments/tagger_heads_ablation/` |
| `data/tn/` | `dataset_generation/data/tagging_pool/` (`exp.*` → `experiments/tagger_bakeoff/`) |
| `outputs/tn/tag`, `outputs/tn/prompt_probe`, `outputs/scorer` | `outputs/tagger_bakeoff`, `outputs/tagger_prompt_probe`, `outputs/frontend_pipeline/scorer` |
| `research/`, `plans/`, `ps.md`, PDFs | `docs/research/`, `docs/plans/`, `docs/reference/` |
| `llm_tagging_eval/`, `tagging_eval/` | deleted (superseded by `token_gold_425`; in git history) |
| notebook builders (`main_cells.py`, `build_notebooks.py`, ...) | deleted (hard-coded paths, notebooks not in repo; in git history) |
| `dataset-generation/`, `frontend-pipeline/` (hyphens, briefly used) | `dataset_generation/`, `frontend_pipeline/` |
| `tagger/bakeoff/`, `tagger/data/`, `tagger/tools/`, `tagger/heads_ablation/`, `tagger/eval/prompt_probe/` | `experiments/tagger_bakeoff/`, `experiments/tagger_prompt_probe/`, `experiments/tagger_heads_ablation/` |
| `tagger/eval/token_gold_425/{gold,build,from_bench.py,LABEL_GUIDE.md}` | `dataset_generation/data/token_gold_425/` (runners stay in `tagger/eval/`) |
| `docs/LOGBOOK.md` | `experiments/LOGBOOK.md` |

## 2026-11-06: the regex renderer's layers

Before the commit "Regex frontend: one module per tag, a main render file, TSV tables" (branch `member_b/frontend-refactor`) the regex frontend was seven files exec'd into one namespace
(`frontend/regex_based/layers/layer1_verbalisers_markup_render_v1.py` ... `layer7_redteam.py`, each shadowing names of
the one before) plus `adapter.py`. They were consolidated into modules with the same behaviour (0 differences on
`eval/data/clean`, the 500 handwritten replies, 2,100 synthetic replies and every fact spec's readings, checked with a
frozen oracle). Last commit with the layers: main `d0ec159`.

| was | now |
|---|---|
| `layers/layer1` verbalisers (EN/HI/TA number words) | `verbalisers/{english,hindi,tamil}.py` |
| `layers/layer1` + `layer3` + `layer4` + `layer7` parsers and readings (one `parse_fact` / `canonical` / `accepted` chain) | `parse.py`, `readings.py`, one module per tag in `tags/` |
| `layers/layer1` + `layer3..7` `render` chain, `adapter.py` | `render.py` (main), `route.py` (tags -> reader kinds) |
| `layers/layer2_names_table.py` (690 names inline) | `frontend/data/names.tsv` + `frontend/common/names.py` |
| inline dicts (units, scales, currencies, months, titles, UPI handle words, period words, fraction words, suffixes, chat spellings) | `frontend/data/*.tsv` + `regex_based/tables.py` |
| `frontend/common/data/{lexicon/,tables/,short_forms.tsv,numerals.json}`, `frontend/regex_based/data/` (tables in four folders) | `frontend/data/` (one flat folder; `third_party/` for the NeMo / Kenpath copies); `shared.paths.COMMON_DATA` -> `FRONTEND_DATA`; the regex `titles.tsv` / `acronyms.tsv` became `name_titles.tsv` / `acronym_caps.tsv` (the WFST lexicon kept the plain names) |
| markup parser, samplers, builders, romaniser, LookupBaseline (`layer1`, `layer3`, `layer5`) | `markup/` |
| `frontend/regex_based/RENDER_V2.md` | `docs/reports/regex_renderer_v2.md` |
| `namespace()` / `load_into()` (the exec'd dict) | still exist in `frontend/regex_based/__init__.py`, assembled from the modules |
