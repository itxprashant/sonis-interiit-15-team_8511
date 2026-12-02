# Part 3: the text frontend

What Part 3 builds, how one reply goes through it and which parts make it up. This doc has no results: they are in
[results.md](results.md). The problem statement is `reference/ps.md` (the organizers' document, not redistributed in code.zip); only the 2026 clarified PS counts.

## The task

A voice agent writes a reply in mixed Hindi and English or Tamil and English. The reply can be in Latin script, native
script or romanised Tamil, and it carries amounts, dates, times, IDs, phone numbers, e-mails and names. The voice has to
say all of it right. Two typical failures:

- A Hindi word that looks English: `the` is the Hindi थे ("were").
- An English word with a Tamil ending: `meeting-ல`.

Part 3 is the text frontend that sits in front of the voice: the raw reply goes in, text the voice says right comes out. A
fact keeps its value: `Rs 2.5 cr` becomes ढाई करोड़ रुपये or "two point five crore rupees", never another number.

## Scoring and the PS rules

- Listeners score each reply: 3 points for facts and names said right, 2 for mixed-language naturalness.
- PS Appendix B lists the readings that count as correct: lakh and crore, ढाई and साढ़े, dates in either language, IDs
  digit by digit or in groups of two, "double" and "triple" digits, `@` as "at", `.` as "dot".
- The baseline is `sarvamai/sarvam-m` (24B) prompted with Appendix C.
- Our contribution must be learned. Rules are allowed only next to a trained part, and only with an ablation.
- Every training sentence and label comes from an open model, a licensed human-written source or code (PS §9).

## Design principle

Deciding a word's type and its spoken language needs the whole sentence, so a model does it. Reading `Rs 2.5 cr` as
ढाई करोड़ रुपये is arithmetic with one right answer, so code does it. A prompted LLM rewrites every word of the reply and
can change any of them. The tagger writes no text: its worst mistake sends a span to the wrong reader, and every reading
traces back to the tag, the planner decision and the rule that made it. No model writes a digit.

## The pipeline

```
raw reply
  │
  ├─ 1. CLEAN   input sanitizer: undoes format-only changes (markdown, entities, native and full-width digits,
  │             odd spaces, glued punctuation and capitals); never touches a USSD code, a masked number or an ID
  │
  ├─ 2. TAG     final_v7 tagger, MuRIL with two levels of output:
  │               level 1  a CRF over four families (NUM, CODE, ABBR, NAME) and a language head
  │                        (native or English, relative to the pair)
  │               level 2  per span, a leaf head (15 leaves) and context heads (ORDINAL.fem, ID.as_number, SCORE.by ...)
  │
  ├─ 3. PLAN    P1 planner: rewrites a span whose reading depends on its meaning (2:15 ghante, 5k run, Dr, iPhone 15);
  │             then MuRIL picks the meaning of a short form the rules left as written, and the reply is read again
  │
  ├─ 4. READ    span renderer: the Starlark rule book parses each fact span into a value and says it in the tagged
  │             language; a span no rule can parse goes to the fallback (Gemma 4 E4B, grammar-bound, digits locked);
  │             romanised words go to transliteration (IndicXlit proposes, MuRIL picks), names to the names table;
  │             the sweep reads any leftover digit, and each language's tidy hook applies its morphology
  │
  └─▶ VOICE     Part 2's final system speaks the text
```

`build_frontend` in `frontend/renderer/pipeline.py` composes steps 1 to 4 into one object, `SpanFrontend`: `fe(raw, pair)`
or `fe.batch(raws, pairs)`. The benchmark's `tag`, `xlit` and `spans` stages run the same steps, and a test checks that they
agree. Every switch, its default and its accepted values are in `frontend/settings.py` (`RIME_*`).

## Components

Current code only. The tagger checkpoint that ships is named in [components/tagger.md](components/tagger.md) and set by
`TAGGER_DIR` in `eval/jobs/holy.sh`.

| Part | Code | Model or data |
|---|---|---|
| Input sanitizer | `frontend/common/sanitize.py` | rules only |
| Tagger | `tagger/v7.py`; training run `tagger/experiments/final_v7/`; data `dataset_generation/data/final_v7/`; schema `shared/tags_v7.py` | a LoRA adapter with the two-level head on the shared frozen MuRIL-large (`weights/tagger_lora_large/`, `weights/muril-large-cased/`); real and generated text labelled by open models ([tagger.md](components/tagger.md), [tags_v7.md](components/tags_v7.md)) |
| P1 planner | `frontend/planner/plan.py`, `cues.py` | rules over the tagger's labels and general context cues |
| Short-form meanings | `frontend/planner/sense_pair.py` (`RIME_SENSE=lora`, the default; `pair` is a research option, weights not shipped), `sense_mlm.py` (`l2r`), `frontend/data/short_senses.tsv` | two of L12's LoRA adapters trained by us on the shared frozen MuRIL-large (`weights/sense_lora_large_2/`; human text with its short forms put in by code, and Gemma 4 31B-written replies; `frontend/experiments/short_sense_pair/`) |
| Span renderer | engine `frontend/renderer/`, rule book `frontend/renderer/rules/`, reading library `frontend/common/reading/`, every table in `frontend/data/` | tables written by the team (a few title rows from the NeMo and Kenpath whitelists; romanised function words checked against Dakshina) |
| Transliteration and names | `frontend/common/indicxlit.py`, `xlit_rerank.py`, `names.py`; `frontend/data/function_words.tsv`, `names.tsv` | IndicXlit (11M) proposes spellings, a ranker picks one in context (the jobs: `RIME_XLIT=freq`, a LoRA on the shared MuRIL-large + a frequency MLP, `weights/spell_freq/`; unset: `rerank`, MuRIL-base's masked LM) |
| Fallback | `frontend/fallback/` ([fallback.md](components/fallback.md)) | Gemma 4 E4B, prompted, no adapter, xgrammar grammar, parse-only |
| Voice | `eval/runner/part2_frozen.py` (`TTS_VOICE=part2_frozen`, the default; Part 2's submitted `part2/scripts/run_inference.sh --system final`); `eval/runner/part2_voice.py`, `eval/jobs/part2_voice.sh` (`TTS_VOICE=part2`: Part 2's development folder, not shipped); `frontend/bridge/` for the older path (`TTS_VOICE=omnivoice`) | Part 2's final system, the voice of the end-term outputs, called read-only; speakers: Part 2's dev enrollees with `P2C`, else the shipped reference voices; the older path is base OmniVoice behind our delivery bridge |
| Eval sets | `eval/data/` (`clean/` validation and test, `devr/` the renderer's dev set, `handwritten/`), `eval/generator/`, `eval/curation/` | `clean/` and `devr/` written by Gemma; `handwritten/` by the team ([eval.md](components/eval.md)) |
| Benchmark | `eval/runner/` (systems in `systems.py`), `eval/scoring/` (Appendix A in `appendix_a.py`), `eval/jobs/holy.sh` | text and heard scores (TTS, then ASR); an LLM judge (Gemma 31B) as a second check |
| Rules-only control | `tagger/rule_tagger.py` (bench system `rules`) | a hand-written span finder in place of the tagger: the ablation the PS asks for |
| End-term outputs | `eval/runner/generate.py`, `eval/jobs/generate.sh`, `eval/release/` | ours and the baseline spoken by Part 2's submitted inference |

Off by default or study code, outside the pipeline above: the voice guard (`VOICE_GUARD=1`), `tamil_spelling_punctuation`,
`frontend/retrieval/`, `frontend/editor/`, `frontend/questionnaire/` (adds a language from open models' answers),
`spelling_ranker/` (the spelling rankers' training code: `freq_large/` made the shipped `weights/spell_freq`; the spelling adapter
of `RIME_XLIT=head` is a research option, weights not shipped)
and the frozen studies in each `experiments/` folder.
`tagger/mind.py` still loads `m_ind`, the interim tagger, as a reference, and `tagger/ensemble.py` an ensemble `.json` (research
options, weights not shipped). See [frontend.md](components/frontend.md) "Opt-in options".

## Removed components

Nothing below runs or ships. Removals of 29 Nov are on branch `docs/audit` at `b88b2bc`; the end-term clean-up of 29 and
30 Nov is at commit `58a95763`. [archive/README.md](archive/README.md) lists every path.

| Removed | Replaced by | Code |
|---|---|---|
| WFST frontend | the span renderer | `b88b2bc` |
| Regex renderer (`render`, `route`, `pipeline`, `rule_labels`, `markup/`) and its 31 p3 labels | the span renderer, which reads the tagger's labels directly; its reading library stayed as `frontend/common/reading/` | `b88b2bc` |
| Sense resolver (P2) | the P1 planner and the MuRIL short-form meanings | `b88b2bc` |
| Phrase-by-phrase handoff | the bridge, now itself the older voice path | `b88b2bc` |
| Tagger V2 (MuRIL + CRF, labels from prompt v3e) | final_v7 | weights on the cluster; must not ship (trained on Claude-written rows) |
| v5 tagger `e2_v5_plus_v1` (16 leaf tags, prompt v5a) and v6 `L_final` | final_v7 | weights on the cluster |
| Fallback adapter `out4_1b_r4` and the fallback's confidence, plain-word and abbreviation triggers | the parse-only prompted fallback | adapter on the cluster, must not ship; triggers at `58a95763` |
| Synthetic v4 markup tools and the Claude-written synthetic generators | open-model data in `dataset_generation/data/final_v7/` | `b88b2bc`, `58a95763` |
| Old tagger experiments (bake-off, prompt probe, heads ablation, pooling, embedding style, 425-row runners) | none | `b88b2bc` |
| Unused reading-library readers, dead eval code, the bench's own transliteration and label merge | `SpanFrontend` seams in `frontend/renderer/pipeline.py` | `58a95763` |

## Where to read next

| Topic | Doc |
|---|---|
| Results and where each was measured | [results.md](results.md) |
| Repo layout, import rules, where code goes | [architecture.md](architecture.md), [maintaining.md](maintaining.md), `AGENTS.md` |
| The tagger and its tags | [components/tagger.md](components/tagger.md), [components/tags_v7.md](components/tags_v7.md) |
| How a span is read | `frontend/renderer/README.md`, `frontend/renderer/rules/README.md`, [components/frontend.md](components/frontend.md) |
| The benchmark | `eval/runner/README.md`, `eval/RUNBOOK.md` |
| The whole system as one report | `docs/reports/part3_architecture/` |
