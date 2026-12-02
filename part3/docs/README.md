# docs

New to Part 3? Read [part3_overview.md](part3_overview.md) first (the task, the pipeline, the components). Then read [architecture.md](architecture.md)
for the repo layout and [maintaining.md](maintaining.md) for the rules. Results live only in [results.md](results.md). **Code is the source of truth.**
If a path, default, model id, quota or seed here disagrees with the Python, trust the Python and fix the doc. Each doc is short on purpose:
load the one for the part you touch.

| Folder | What goes there |
|---|---|
| top level | what every agent reads: overview, architecture, results, rules, the experiment index, the LOGBOOK, open wrong cases |
| [components/](components/) | one map per component: layout, commands, how to change it |
| [cluster/](cluster/) | the GPU cluster: binding rules, account, limits, the manual |
| [plans/](plans/) | plans that steer open work, or that code still cites as its design record |
| [reports/](reports/) | dated reports whose results or decisions still hold |
| [research/](research/) | study notes; `editor/` is the opt-in editor and retrieval research, `literature/` the sources and reading notes |
| `reference/` | the problem statement and the evaluation rules (the organizers' documents: kept in the repository, not redistributed in code.zip) |
| [release/](release/) | end-term submission drafts (Part 3): the data manifest (`data_manifest_part3.md` + csv), the Part 3 freeze section (`freeze_part3.txt`), the code.zip banned-term list. The weights list is `eval/release/weights.md` |
| [archive/](archive/) | superseded docs. [archive/README.md](archive/README.md) maps every old path to its new one |

## Top level

| Doc | What it is |
|---|---|
| [part3_overview.md](part3_overview.md) | Part 3 now: the task and PS rules, the pipeline, current and removed components; no numbers |
| [results.md](results.md) | every result that still holds, with its set, its system and its LOGBOOK entry; the caveats to read before quoting one |
| [architecture.md](architecture.md) | the five components, import direction, the label sets, where to look |
| [maintaining.md](maintaining.md) | where new code goes, naming, data and test rules, docs rules |
| [experiments.md](experiments.md), [LOGBOOK.md](LOGBOOK.md) | the experiment index and the append-only ledger, newest first |
| [wrong_cases.md](wrong_cases.md) | open spoken-form misses: add a case when you find it, delete it when you fix it |

## Components

| Doc | What it covers |
|---|---|
| [shared.md](components/shared.md) | `shared/`: class set, rng, paths, preprocess, jobs |
| [dataset_generation.md](components/dataset_generation.md) | `dataset_generation/`: real pool, synthetic data, Gemma labels, rebuild commands |
| [tagger.md](components/tagger.md) | `tagger/`: the final_v7 tagger and its run, the 425 token gold, the v5 and v6 experiments |
| [tags_v7.md](components/tags_v7.md) | **the final tagger's tags (schema v7)**: `PARENT.LEAF[.VALUE]` labels, five subheads and their gates, reading-language rules, the decided conventions |
| [tags.md](components/tags.md), [tags_v5.md](components/tags_v5.md), [tags_v6.md](components/tags_v6.md) | the 14 classes of the eval gold and their rules; labelling prompt v5a (16 tags); v6 parents, leaves and attributes |
| [frontend.md](components/frontend.md) | `frontend/`: the span renderer, planner, common code, voice bridge, opt-in options |
| [fallback.md](components/fallback.md) | `frontend/fallback/`: the LLM + grammar tail for spans the rules cannot read |
| [eval.md](components/eval.md) | `eval/`: sets, generator, curation, scoring, runner; details in `eval/*/README.md` and `eval/RUNBOOK.md` |

## Cluster

| Doc | What it is |
|---|---|
| [cluster.md](cluster/cluster.md) | binding rules for agents on the cluster; read it before running anything there |
| [cluster_reference.md](cluster/cluster_reference.md) | account, limits, queues and the shared inventory |

## Plans and reports

| Doc | What it is |
|---|---|
| [plans/frontend_v7_planner.md](plans/frontend_v7_planner.md) | the P1 planner's design record (its decisions D7 to D14) and the actor-critic backlog |
| [plans/tags_v8_id_model.md](plans/tags_v8_id_model.md) | `ID.model` (iPhone 15, Dolo 650): planner value D14 in v7, proposed tagger value for v8 |
| [plans/endterm_tagger_renderer_fixes.md](plans/endterm_tagger_renderer_fixes.md) | the 30 Nov tagger and renderer fixes before the freeze; the retrain's go / no-go |
| [plans/rules_decoupling.md](plans/rules_decoupling.md) | moving language knowledge from Python into the rule book: inventory, work packages WP0 to WP9, status in its header |
| [plans/final_tagger_run.md](plans/final_tagger_run.md), [plans/final_tagger_conventions.md](plans/final_tagger_conventions.md) | the final tagger run and its labelling conventions (the data code cites both) |
| [plans/questionnaire_renderer.md](plans/questionnaire_renderer.md) | the language questionnaire that compiles a renderer: architecture, data formats, build order |
| [plans/prosody_goal_run.md](plans/prosody_goal_run.md) | the prosody goal run's plan, decisions D1 to D8 (the run is done; the study cites this as its design record) |
| [plans/frontend_architecture_deepening.md](plans/frontend_architecture_deepening.md) | the frontend's runtime seams made deeper: WP1 / WP2 (1 Dec) and WP3 (2 Dec) done; the design record (`docs/LOGBOOK.md` 1 and 2 Dec; speed: `eval/experiments/frontend_speed/`) |
| [reports/v5_merge_and_ps_audit.md](reports/v5_merge_and_ps_audit.md) | the PS compliance audit of 27 Nov (§4, items A1 to A9, each marked with its fix); the rest is `main` on that day |
| [reports/tagger_v5_sprint.md](reports/tagger_v5_sprint.md) | the tagger v5 sprint (18-19 Nov): why eval-aligned labels; the v5 tagger is replaced |
| [reports/tagger_v6_goal2.md](reports/tagger_v6_goal2.md) | tagger v6 and the attributes (goal 2): why `RIME_ATTRS` is on; the v6 tagger is replaced |
| [reports/tagger_problems.md](reports/tagger_problems.md) | the final tagger's (`final_v7` B_s4) errors that still cost facts on validation and dev-R, with examples and fixes (29 Nov) |
| [reports/prosody_goal.md](reports/prosody_goal.md), [reports/prosody_goal_summary.md](reports/prosody_goal_summary.md) | the prosody goal run (27-28 Nov): report and short summary |
| `reports/part3_architecture/`, `reports/pipeline_history/`, `reports/tagger_report/`, `reports/prosody/`, `reports/endterm_runs/` | LaTeX reports with their PDFs: the whole system (30 Nov), how the pipeline changed, the tagger, pauses and pace, the end-term runs |
| [reports/tn_testset_research.md](reports/tn_testset_research.md) | how the eval set was designed; §4.5 is the reading policy `eval/generator` still uses |

## Research and reference

| Doc | What it is |
|---|---|
| [research/prosody_handoff.md](research/prosody_handoff.md), [research/tamil_audio_delivery_handoff.md](research/tamil_audio_delivery_handoff.md) | how the Part 2 voice speaks Part 3's text: pace, pauses, punctuation |
| [research/ps_optional.md](research/ps_optional.md) | the PS's optional directions: sound control, fixing one word, written to spoken |
| [research/questionnaire_pipeline_architecture.md](research/questionnaire_pipeline_architecture.md), [research/questionnaire_rulebook_bridge.md](research/questionnaire_rulebook_bridge.md) | the questionnaire that writes rules for a new language: pipeline, and what its answers add to the rulebook |
| [research/input_robustness.md](research/input_robustness.md) | the input sanitizer and robustness checks |
| [research/voice_written_form.md](research/voice_written_form.md) | written form learned from how the voice says it |
| [research/proposed_abbreviations.md](research/proposed_abbreviations.md) | where each row of `proposed_abbreviations.csv` (short forms, titles, units) landed in the frontend |
| [research/editor/](research/editor/) | the opt-in editor and retrieval research. Start at [part3_research_agents_notes.md](research/editor/part3_research_agents_notes.md). Its commands, moved out of the component maps: [frontend_commands.md](research/editor/frontend_commands.md), [eval_commands.md](research/editor/eval_commands.md), [data_commands.md](research/editor/data_commands.md) |
| [research/literature/](research/literature/) | papers, reading order, glossary, code-mixed text sources. Start at [track1_part3_reading_start.md](research/literature/track1_part3_reading_start.md) |
| `reference/ps.md` | the problem statement (from `Rime_Updated.pdf`, 22 Oct; not in code.zip) |
| `reference/Evaluation.md` | how evaluation works for both tracks (not in code.zip) |
| `reference/endterm_guidelines.md` | the end-term submission guidelines (not in code.zip) |
