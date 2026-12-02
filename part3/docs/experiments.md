# Experiments

One-off runs live in the `experiments/` folder of the component they are about, **not** in the component's code. An experiment answers one
question, is run once (or a few times), and either stays there as a record or gets promoted into the component. The ledger of every run is
[LOGBOOK.md](LOGBOOK.md) (newest on top, append-only). This page is the index: each row says what the folder asks and what became of it.
Its numbers are in its README and its LOGBOOK entry; the results that still describe the system are in [results.md](results.md).

```
<component>/experiments/
  <experiment_name>/     one folder per experiment
    README.md            the question, how to run it, the result, the decision
    ...                  its code, small inputs, viewers, tests (large outputs -> outputs/<experiment_name>/)
```
A finished experiment is **frozen**: it keeps the imports it had. One that needs code removed since (the 2026-11-05 restructure, branch
`docs/audit` @ `b88b2bc`, commit `58a95763`) says so in its README and names the commit to run it from ([archive/README.md](archive/README.md)).

## Tagger

| Experiment | Question | Outcome |
|---|---|---|
| `tagger/experiments/final_v7/` | with the m_ind architecture on the relabelled and augmented data, is the reading language better predicted in the level-1 CRF (variant A) or by a separate language head (B)? | promoted: B; `B_s4` is the runtime tagger (`STATE.md`) |
| `tagger/experiments/audit_v7/` | where does B_s4 lose spans (per leaf, pair, script, error type) and what would move Tamil-English most? | descriptive, no gate; its `REPORT.md` |
| `tagger/experiments/depth_arms/` | how do B_s4's scores fall when trained on 1/8, 1/4 and 1/2 of `train_v7`? | end-term ablation, the data-size curve |
| `tagger/experiments/two_level/` | do eval-aligned labels (v5a, 16 classes), denser synthetic data and a two-level output beat V2? | `e2_v5_plus_v1` won, since replaced by final_v7; `docs/reports/tagger_v5_sprint.md` |
| `tagger/experiments/attr_v6/` | does a two-level tagger (parent BIO + `leaf.context` head) match the flat v16 CRF and add usable attributes? | `L_final` (since replaced) turned `RIME_ATTRS` on; `docs/reports/tagger_v6_goal2.md` |

## Frontend

| Experiment | Question | Outcome |
|---|---|---|
| `frontend/experiments/plan_spans/` | does the P1 planner still help in front of the span renderer, with the final tagger? | promoted: the planner is in the final system |
| `frontend/experiments/short_sense_rerank/` | who picks a tagged short form's meaning (Dr, St, Dt, Cr, Sec, Pt, Col, Sr, min): cue rules, MuRIL scoring each expansion, or both? | promoted: rules first, then MuRIL (now `RIME_SENSE=l2r`) |
| `frontend/experiments/short_sense_pair/` | can trained choosers (MuRIL pair / span runs, an LLM, LoRA adapters on one MuRIL) read a tagged short form's meaning better than the rules and `short_sense_rerank`? | promoted: L12, one MuRIL + twelve LoRA adapters after the rules (`RIME_SENSE=lora`, the default); B, six fine-tuned MuRIL scorers, opt-in (`RIME_SENSE=pair`) |
| `frontend/experiments/decouple_check/` | does moving language knowledge from Python into the rule book leave every output unchanged? | the identity gate of `docs/plans/rules_decoupling.md` |
| `frontend/experiments/source_reader/` | does a literal MONEY reader for spans with native words beat the AMT reader? | kept opt-in (`RIME_SOURCE_READER=1`) |
| `frontend/experiments/plain_fixes_ablation/` | what did "plain fixes" (short forms only after ABBREVIATION, units only in MEASURE) cost or gain? | done; its switch was removed (it never reached the span renderer) |
| `frontend/experiments/attr_oracle/` | how many more spans does the regex renderer read right with gold v6 attributes (the level-2 ceiling)? | done, on the removed regex renderer |
| `frontend/experiments/renderer_v5/` | where does the regex renderer lose `others` on validation, and can near-certain rules close it? | done, on the removed regex renderer |
| `frontend/experiments/rule_audit/` | which tags can regex / lexicon rules set with near-certainty? short-form table precision | done, see its README |
| `frontend/experiments/frontend_train_e2e/` | train tagger + xlit on the cluster and score the composed pipeline on the 500 hand-written replies | done; frozen at tag `pre-restructure` |
| `frontend/experiments/pronunciation_editor/` | can a learned editor select among rule-enumerated, fact-preserving edits (Tamil readers, role generalisation)? | research, opt-in; `docs/research/editor/tamil_role_generalization.md` |
| `frontend/experiments/retrieval_research/` | does a trained, evidence-conditioned selector improve the retrieved-example reader? | research, opt-in; `docs/research/editor/part3_research_agents_notes.md` |

## Eval

| Experiment | Question | Outcome |
|---|---|---|
| `eval/experiments/input_robustness/` | how much do markdown, emoji, odd digits etc. change our spoken output, and does a sanitizer fix it? | promoted: the input sanitizer; `docs/research/input_robustness.md` |
| `eval/experiments/judge_v2/` | does judge v2 fix the two flaws of the v1 judge, and how often do strict and the judges agree with a hand read? | kept behind `JUDGE_VERSION=v2` (the code default is v1) |
| `eval/experiments/gold_rescore/` | what do finished runs score against the widened eval gold of the 30 Nov merge? | rescores a run folder; nothing is rendered or spoken again |
| `eval/experiments/final_v7_rescore/` | how do the older taggers (m_ind, L_final) score on validation against the v7 gold, and what does the new gold make them miss? | done, no GPU |
| `eval/experiments/final_vs_midterm/` | how does the final system compare with the mid-term submission and the baseline, given that the eval set changed? | descriptive |
| `eval/experiments/endterm_eval/` | what does the team's Part 4 evaluator say about the end-term clips? | end-term runs |
| `eval/experiments/endterm_listening/` | what do ours and the Appendix C baseline score on the PS listening measures when our own listeners follow PS section 4.6? | rehearsal of the organisers' listening |
| `eval/experiments/compute_ledger/` | how many GPU-hours did the Part 3 work use, by phase? | feeds the end-term report |
| `eval/experiments/homograph_audit/` | where do words spelled alike in Hindi / Tamil and English get the wrong language: the tagger's label or a table path that ignores it? | audit, writes `outputs/homograph_audit/` |
| `eval/experiments/punct_audit/` | does the spoken text keep each punctuation mark, and which stage drops the ones it does not? | measurement, no gate |
| `eval/experiments/normaliser_check/` | the final system end to end on a list of reported misreadings, with the tagger's labels, so each fault goes to the tagger or the renderer | a probe, no gate (README) |
| `eval/experiments/bhojpuri/` | does a Bhojpuri sentence set run through the frontend, and what does the Hindi-proxy renderer say on rows with a fact? | plumbing check, no score |
| `eval/experiments/questionnaire/` | what should the questions for a new language be, can the corpus check the answers, and how do answers become rules? | research, `frontend/questionnaire/`; `docs/research/questionnaire_rulebook_bridge.md` |
| `eval/experiments/prosody_research/` | which stage causes bad pace and gaps around facts: the handed-over text or the generator? | research, no default; `docs/research/prosody_handoff.md` |
| `eval/experiments/prosody_goal/` | what makes the spoken reply natural: automatic scores, a pause predictor, a length model, pause tokens? | research, no default; `docs/reports/prosody_goal.md` |
| `eval/experiments/ps_optional/` | the PS optional directions: phoneme control, fix one word, written to spoken | research, no default; `docs/research/ps_optional.md` |
| `eval/experiments/written_form/` | does the written form of a word change how the frozen Part 2 voice says it, and can a small chooser pick the form? | research; `docs/research/voice_written_form.md` |
| `eval/experiments/omnivoice_lang_tags/` | does marking English runs with OmniVoice `<\|lang_start\|>` / `<\|lang_end\|>` change how a reply is spoken? | listening probe, see its README |
| `eval/experiments/latency/` | what does a caller wait for on one reply, models warm, caches cleared? | done; the current numbers are in [results.md](results.md) |
| `eval/experiments/fallback_rescore/` | how do the fallback reader's saved outputs score under the holy judge instead of exact match? | done, no GPU |
| `eval/experiments/fallback_speed/` | how fast can one fallback reading be (`frontend/fallback/fast.py` switched on one by one)? | done |
| `eval/experiments/frontend_speed/` | how much faster is the frontend after the 1 Dec deepening (`docs/plans/frontend_architecture_deepening.md`), spoken text unchanged? Before / after per reply, interleaved, with an A/A floor | done (2 Dec): spoken text identical, after faster; numbers in [results.md](results.md) |
| `eval/experiments/scorer_audit/` | how much of the facts gap on `test` is the scorer and dataset, how much the renderer? | done, on the removed regex renderer |
| `eval/experiments/midterm_vs_now/` | how far had the frontend come since the mid-term, on every eval set? | descriptive, no gate |
| `eval/experiments/mixed_reading_midterm/` | what do ours and Sarvam-M score on `mixed_language_reading` in an in-house blind listening test? | mid-term, built from run `v7_rules` |
| `eval/experiments/tagger_error_analysis/` | where is the MuRIL tagger wrong on the last holy run, and which text errors would better tagging fix? | done; `docs/archive/reports/tagger_error_analysis.md` |
| `eval/experiments/pronunciation_editor/` | numerical evaluation of the pronunciation editor (Tamil construction study) | research, opt-in |
| `eval/experiments/retrieval_research/` | does the trained selector beat the first candidate and a no-evidence selector on the same decisions? | research, opt-in |

`spelling_ranker/` is a top-level research package, not an experiment folder: can the tagger's own MuRIL, with a LoRA adapter and a
scoring head, rank IndicXlit's spellings instead of a second MuRIL? Not in the runtime; see its README.

## Removed experiments

Their code is gone from the tree; the LOGBOOK keeps their results.

| Experiment | Question | Outcome | Code |
|---|---|---|---|
| tagger_bakeoff | which open LLM tags the harvest best (Encoding A atoms, 100 rows per language)? | the windowed codec won on the 425 gold | `b88b2bc` |
| tagger_prompt_probe | which prompt format survives the 30-row probe set? | parked | `b88b2bc` |
| tagger_heads_ablation | one softmax head vs two heads (type + language) for the MuRIL tagger, on Gemma labels | V2 (CRF) picked | `b88b2bc` |
| gold_425_runners | how do LLM endpoints do on the 425-row token gold (windowed codec)? | runners and results | `b88b2bc` |
| grammar_spike_money, wfst_grammar_run, wfst_grammar_iter, span_coverage | can factored WFST grammars cover real spans and beat the regex frontend? | the WFST frontend, removed | `b88b2bc` |
| wfst_vs_bert_rerank | plain weighted WFST vs WFST n-best + BERT context scoring | report in `docs/archive/reports/` | `b88b2bc` |
| midterm_eval_attack | which hand-written mid-term rows break the frontends? | done | `b88b2bc` |
| sense_p2 | does a learned sense head on the tagger's MuRIL beat P1's cue rules on dev-S? | not promoted; `docs/archive/plans/sense_resolver_p2.md` | `b88b2bc` |
| synth_writer_bakeoff | which open model writes the v4 synthetic templates best? | its generators were removed with the Claude-written data | `58a95763` |
| escalation, fallback_thresholds, fallback_interp, devr_baseline, fact_inventory | the fallback's LoRA route and triggers; a dev-R baseline on removed frontends; a fact inventory | replaced by the parse-only fallback | `58a95763` |

## Starting a new experiment

1. `mkdir <component>/experiments/<what_it_tests>` (snake_case, no dates; dates live in the LOGBOOK). Add `__init__.py` if it has a CLI.
2. Write the `README.md` first: question, inputs (point at data through `shared.paths`, never copy datasets), success criterion.
3. Import any component; no component imports an `experiments/` folder (`shared/tests/test_layering.py`).
4. Seed 4, greedy decoding where applicable, pins in a `const.py`; outputs to `outputs/<experiment_name>/`.
5. After the run append `docs/LOGBOOK.md` (git sha, seed, prompt/model ids, n/split, decode, result, notes).
6. Decide: **promote** (move the useful code into the component and say so in the LOGBOOK), **park** (README status), or **delete** (git keeps it; note it in `docs/archive/README.md`).
