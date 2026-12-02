# The holy bench

The authoritative Part 3 frontend benchmark: one frozen set, every system, scored as text and after TTS → ASR, with every
intermediate saved so each lost fact can be traced to the component that lost it.

Running it on the cluster, dependencies and known failures: [`RUNBOOK.md`](../RUNBOOK.md).

**Input sanitizer.** On by default (`SANITIZE=0` turns it off, for the ablation row): the tagger, the transliteration and every e2e frontend read
`frontend.common.sanitize(text)` (markdown, emoji, native digits, zero-width characters, capitals undone); the decode
level and the baseline (Appendix C: the reply unchanged) read the reply as written. Use a fresh `OUT_DIR`: the stages
resume from files made under the other setting. `VOICE_GUARD=1` (off by default): our systems' texts lose format residue (emoji, list and
markdown marks, zero-width characters) before TTS and scoring (`frontend.common.sanitize.voice_text`); the baseline's text is never touched. Study:
`eval/experiments/input_robustness/`; numbers in [docs/results.md](../../docs/results.md).

**Data.** `eval/data/clean/final.jsonl`, split `test` (`eval/data/README.md`). Never tune on `test`: use
`SPLIT=validation`. `SET=handwritten` runs the 100 hand-written mid-term rows (50 per pair; it has no split).

## Nomenclature

| name | what it measures | input | output scored |
|---|---|---|---|
| `tagger` | the tagger (final_v7, `tagger/v7.py`: the jobs' `TAGGER_DIR`, the shipped LoRA adapter): does each gold span get a run of its class | raw text | tags |
| `spans@decode` | the P1 planner and span renderer (`frontend/planner/`, `frontend/renderer/`) alone: fact accuracy given the ground-truth tags | gold tags | text |
| `spans@e2e`, `baseline@e2e` | end to end: tagged correctly and read in an accepted way | tagger tags (baseline: raw text) | text |
| `spans@oracle`, `baseline@oracle` | e2e plus the speech pipeline: does the fact survive | the e2e text | TTS → ASR transcript |
| `oracle` | the error of TTS + ASR alone | the gold spoken sentence | TTS → ASR transcript |
| `raw` | the floor: the input unchanged | raw text | text |
| `rules@e2e` | the rules-only control (A5): the final frontend on `tagger/rule_tagger.py`'s labels | rule tags | text |
| `spans_noplan@decode`, `spans_noplan@e2e` | the span renderer without the P1 planner (an ablation row; not in the default `STAGES` or `AUDIO`, `eval/jobs/ablate.sh` runs it) | gold tags, tagger tags | text |
| `baseline_clean@e2e` | the baseline with the talk around its reply cut (an extra row, not the PS baseline) | raw text | text |

`baseline` is sarvam-m 24B with the Part 3 baseline prompt (`eval/runner/appendix_c.txt`): one user message, no system message, greedy
(`temperature=0`), thinking off, `max_tokens=1024` (`Baseline.run` in `eval/runner/frontends.py`). Its completion is passed on unchanged and unstripped
(Appendix C; the TTS gets it as is). It reads no tags, so it has no `@decode`, and it never gets the sanitizer or the voice guard.
`baseline_clean@e2e` reads the same completions with the preamble and closing notes ("Note: ...", "Key adjustments made") cut by
`frontends.clean_reply`; the count is `notes_dropped` in `meta_baseline_clean@e2e.json`. The model revision is recorded, not checked:
`holy.sh` reads the hf download record of the `SARVAM` folder into `SARVAM_REVISION`, which `meta_baseline@e2e.json` keeps.
Audio numbers are bounded by `oracle`, not by 100.

**Switches.** A run folder keeps one setting of each; `run` stops when the stored files were made under another.
`RIME_XLIT=freq|rerank|top1|none|head` (`xlit` stage, `frontend/settings.py`): IndicXlit top-16 + the frequency spelling ranker on the
shared MuRIL-large (`SPELL_FREQ`, the jobs' `weights/spell_freq`; the jobs' default) | IndicXlit + MuRIL rerank (the default when
unset) | IndicXlit top-1, no MuRIL | no transliteration (Hindi / Tamil words, names and short forms stay as written) | the spelling
adapter (`SPELL_HEAD`; a research option, weights not shipped); written into `xlit_<level>.json` and the run's meta.
`RIME_SENSE=lora|pair|l2r|0` (`run spans` / `rules`, `frontend/settings.py`): the short-form reader, two of L12's LoRA adapters on the
shared MuRIL-large (`SENSE_LORA`, the jobs' `weights/sense_lora_large_2`; `frontend/planner/sense_pair.py`), picks the meaning of a tagged
short form, over the rules' meaning only when sure (default) |
B, six fine-tuned MuRIL scorers (`SENSE_PAIR`; a research option, weights not shipped), the same reader |
MuRIL's masked-LM score (`MLM`) where the rules left the form as written, when it leads by 2 nats | the rules alone; recorded under
`settings` and `sense` (system, forms, picks, ms per form) in `meta_spans@<level>.json`;
it changes only `run`'s output, so use one OUT_DIR per setting.
`GOLD=v14|v7|v7n` (decode level and the tagger's token score): the eval set's 14-class tags + gold spans (default) | the v7 overlay `eval/data/labels_v7/<set>.jsonl` (`v7n`: `labels_v7n/`, the same with NAME = any proper noun)
(clean validation / test, devr, handwritten) as the final tagger gives it at e2e: v16 labels, the span values as attrs, conf 1.0;
written into `labels_decode.json` (`items` stage), `xlit_decode.json` and `meta_spans@decode.json`.

**Ground-truth tags** (`data.gold_labels`) come from the gold spans (facts, then names, then others) where a token is in
one, and from the eval set's v3e tags elsewhere; the reading language always from v3e.

## Verdicts

- **Span, text:** an accepted reading is in the output and no forbidden one, compared without script, spacing or
  punctuation and with spelling variants and English in Indian script folded (`eval.scoring.text.appears_in`, Appendix B); digits may be in either language inside PHONE, ID and EMAIL. The report also has `numbers (control)`: whether the fact's numbers can be parsed back out in order
  (`fact_said`, digits do not count in text). It is an upper bound, not an accuracy: it ignores units, currency, symbols and clock-vs-range misreadings, and
  skips EMAIL / foreign currency / year-only dates. The strict column is the score; frontends in `SKIP` (default none) are left out of every table, `SKIP=` reports them; `text.CONVENTIONS` adds judgement folds, off by default. `REVIEWED=1` at the score stage adds them plus the hand-found readings (see `eval/experiments/scorer_audit`). An audio verdict can pass on the numbers alone only when the text was right.
- **Span, heard:** the same on the transcript, or for a fact p3lib `fact_said` recovers the value (an ASR may write digits). For a RANGE that fallback counts only if its text verdict was right.
- **Name:** sound-alike match of the native form; as text it must also be in native script.
- **Reply score:** the share of a reply's facts and names that are right (others do not count).
- **LLM judge** (stage `judge`, then `score`): Gemma 4 31B reads Appendix B and the facts rule (`eval/scoring/appendix_b.md`,
  verbatim), the raw reply, the gold spoken reply, the output and every fact and other span with its accepted and not-accepted
  readings, and answers under xgrammar constrained decoding: per span `{said_as, verdict}` with verdict `correct` /
  `wrong_fact` / `missing` / `not_appendix_b`, then `reply: {changes, verdict}` with `same` / `changed` (paraphrased,
  translated, content dropped or added). `llm_ok` = `correct` in a `same` reply. Unlike the list it accepts unlisted readings
  that follow Appendix B, and unlike the list it fails a right number inside a rewritten reply. Names are not judged (they
  need the recording). Controls: `oracle` ~100, `raw` ~0, `cut` (gold minus its last sentence) should be `changed`. Columns
  `llm_verdict`, `llm_said`, `llm_reply`, `llm_ok` in `rows/spans.csv`; strict vs judge in REPORT section 10. A check, not
  the score: read its disagreements with the list by hand. `JUDGE_VERSION=v2` (opt-in): span verdict `out_of_pair` (language outside the pair), reply verdict
  `same|misread|rewritten` (`misread` = a non-item garbled, does not gate its spans); REPORT section 10 adds a v2 table (`eval/experiments/judge_v2/`).
- **`lost_at`** per span: `tagger` (no run of its class), `normaliser` (tagged right, no accepted reading), `frontend` (an
  LLM got it wrong), `tts_asr` (right in text, no ASR view heard it).

## Stages and outputs (`$OUT_DIR`; on the cluster `workdir/member_a/holy_out/<TAG>/`)

| stage | writes |
|---|---|
| `items` | `items.json`: frozen items with gold labels, facts, others, names, oracle text |
| `tag` | `labels_tagger.json`: tagger labels per whitespace word, plus `attrs` and `attr_p` (`TAGGER_DIR` = a final_v7 `ckpt_<step>.pt`, default in the jobs `weights/tagger_lora_large/tagger_lora_large.pt` (a LoRA adapter on the shared MuRIL-large, `ENCODER` = `weights/muril-large-cased`; trained as run `tagger_lora_large_r64`; the earlier C8L and C3 by path: `weights/tagger_v7_C8L/tagger_v7_C8L.pt`, `weights/tagger_v7_C3/tagger_v7_C3.pt`); an `m_ind` run folder or an ensemble `.json` also loads (research options, weights not shipped); all through `tagger.load` and its `decode`) |
| `tag rules` | `labels_rules.json`: the rules-only tagger's labels (`tagger/rule_tagger.py`, no model; attrs None) |
| `xlit decode\|e2e` | `xlit_<level>.json`: native form per word, short-form expansions, names (`LiveXlit.for_batch` of `frontend/renderer/pipeline.py`, the frontend's own xlit seam) |
| `xlit e2e rules` | `xlit_e2e_rules.json`: the same for the rules-only tagger's labels |
| `run spans\|spans_noplan <level>` | `trace_<system>@<level>.jsonl`: labels, output |
| `run rules` | `trace_rules@e2e.jsonl`: the final frontend on the rules-only labels (the A5 control) |
| `run baseline e2e` | `trace_baseline@e2e.jsonl`: prompt, raw completion, decoded text, output = the completion unchanged (Appendix C); `llm_cache_baseline.jsonl` |
| `run baseline_clean` | `trace_baseline_clean@e2e.jsonl`: the same cached completions with the preamble and trailing notes cut (`clean_reply`; `dropped` keeps the cut text) |
| `tts` | `wav/<clip key>.wav`, `tts.json` (key = `md5(pair\|text)[:16]`; texts listed in `AUDIO`) |
| `asr core\|flex\|whisper` | `asr_<name>.json`: transcript per clip per mode |
| `judge` | `judge_gemma.json`: verdict per `system\|id\|group\|k` span and `system\|id` reply; `llm_cache_judge.jsonl` (needs `JUDGE_URL`) |
| `score` | `rows/{spans,replies,tagger}.csv`, `joined.jsonl`, `REPORT.md` (`llm_*` columns and section 10 when `judge_gemma.json` exists) |

`joined.jsonl` holds, per system x reply, the input, output, full trace, transcripts and span verdicts. To debug a fact, find
its row in `rows/spans.csv` (`lost_at`) and read that reply's line in `joined.jsonl`. Each system also writes
`meta_<system>.json` (latency, errors, settings).

## PS automatic measures

The PS names two tools (`docs/reference/Evaluation.md`, "automatic measures"; code `eval/scoring/ps_tools.py`, `cer.py`): whisper-large-v3 for character error rate and `wavlm-base-plus-sv` for speaker similarity. Two stages, both after `tts`:

- `asr whisper_v3` (`WHISPER_V3`): greedy, language forced to the reply's -> `asr_whisper_v3.json`. It is not a heard view; `asr whisper` (faster-whisper) is unchanged.
- `sv` (`WAVLM_SV`): cosine of each clip with its speaker's enrollment wav -> `sv.json` (`sim` per clip key, `enroll` = sha256 per enrollment path).

`score` then adds three columns to `rows/replies.csv` (only where the file exists, `None` for systems not sent to audio): `ps_cer_tts` (the transcript against the exact text sent to the TTS), `ps_cer_gold` (against the gold spoken text) and `sv`. Report section 11 gives each per system and pair as `mean (lo–hi)`, x100, or "not run".

| env | meaning |
|---|---|
| `TTS_VOICE` | `part2_frozen` (default): Part 2's submitted inference, the voice of the end-term outputs (`part2/scripts/run_inference.sh --batch --system final` through `part2_frozen.py`, `P2_REPO` (default `part2/` beside this repository) / `P2_ENV_SETUP` as for `generate`; our bridge off): only the speaker's enrollment wav given, one batch key per reply for every system; the batch and Part 2's log in `$OUT_DIR/part2_frozen/`. Speakers: with `P2C` set, Part 2's dev enrollees rotated per reply as under `part2` (how the reported heard numbers were measured); without it, the shipped reference voices `REF_DIR/ref_hi.wav` / `ref_ta.wav` (two FLEURS clips, CC-BY-4.0), one voice per language, so heard numbers differ from the reported ones; `tts.json` records which. `part2`: Part 2's final system from its development folder (`P2C`, `P2_PY`, `P2_W`; not shipped) speaks each text (their `long_generate`, run in their env by `eval/jobs/part2_voice.sh` -> `part2_voice.py`; our bridge off). Each reply gets one of Part 2's dev enrollees of its language (8 per language, rotated in a seeded order, `audio.part2_speakers`; ours and the baseline share it); `tts.json` records each clip's speaker and enrollment wav and `sv` compares with that wav. `omnivoice`: base OmniVoice with the voice below and the bridge |
| `P2_SYSTEM`, `P2C`, `P2_PY`, `P2_W` | `P_G_beta075_g_lf`; the rest from `cluster.env` (Part 2's development folder: optional, not shipped): the system name in Part 2's `train/pilots/systems_pilot.json`, their code folder (read only; `part2_frozen`'s dev-enrollee speakers when set), their python, their `W` (where their code finds `models/`); `part2` needs all of them |
| `VOICE_DIR` | `TTS_VOICE=omnivoice`: Part 2's voice prompt: `hi.wav hi.txt ta.wav ta.txt`. Unset: `REF_DIR/ref_<lang>.{wav,txt}`. `tts.json` records the folder and each wav's sha256; a run folder with clips of another voice stops (use another `OUT_DIR`) |
| `VOICE_ENROLL` | `TTS_VOICE=omnivoice`: `{hi,ta}.wav`, real recordings of the speaker that `sv` compares with. Default: the prompt wav the clip was made from |
| `CI_SEED` | seed of every CI in the report and the CSV tables (default 4); they are the Appendix A hash bootstrap (`eval/scoring/appendix_a.py`) over reply ids |

CI keys, which fix the draws: `reply_score/<system>`, `reply_heard/<system>`, `reply_score/<a>-<b>` (paired: one key, one set of draws for both systems), `ps_cer_tts|ps_cer_gold|sv/<system>/<pair>`, `facts_and_names/<label>/<pair>` (results CSV). The job's default `STAGES` run `asr:whisper_v3` and `sv` after `asr:flex`.

## Environment

Set in the shell or, on the cluster, in `eval/jobs/holy.sh` (which defaults the model folders from `cluster.env`; `VARS="A=1,B=2"` on `run.sh` adds more). The switches described above (`SANITIZE`, `VOICE_GUARD`, `RIME_BRIDGE`, `RIME_XLIT`, `GOLD`, `JUDGE_VERSION`, `TTS_SEED`, `TTS_VOICE`, `P2_SYSTEM`, `VOICE_DIR`, `VOICE_ENROLL`, `CI_SEED`) are not repeated here.

| env | default | meaning |
|---|---|---|
| `OUT_DIR` | `outputs/holy/run`; `holy.sh`: `$W/holy_out/$TAG` | the run folder; stages resume inside it |
| `SET`, `SPLIT` | `clean`, `test` | `eval/data/<SET>/final.jsonl`; `SPLIT` = `test`, `validation` or `all` (`handwritten` has none) |
| `N_ITEMS` | `0` (all) | smoke: the first N replies per pair x slice |
| `FAKE` | off | `1`: no models (gold tags, identity transliteration, echo LLM, silent TTS, ASR = text) |
| `STRICT` | off | `1`: a failed clip, transcript or render is fatal |
| `AUDIO` | `spans@e2e+baseline@e2e+oracle` | the texts sent to TTS, joined by `+` (from `systems.default_audio`) |
| `PRIMARY_ASR` | `core_native` | the ASR view the summary reports |
| `SKIP` | empty | frontends left out of the score tables, comma separated |
| `REVIEWED` | off | `1` at `score`: the reading conventions plus the readings found by hand (`eval/experiments/scorer_audit`) |
| `TAGGER_DIR` | none by hand; the jobs (`holy.sh`, `generate.sh`, `latency.sh`): `weights/tagger_lora_large/tagger_lora_large.pt` (the shipped tagger, a LoRA adapter on the shared MuRIL-large) | a final_v7 `ckpt_<step>.pt` (also the earlier `weights/tagger_v7_C8L/tagger_v7_C8L.pt`, `weights/tagger_v7_C3/tagger_v7_C3.pt`), or an `m_ind` run folder or an ensemble `.json` (research options, weights not shipped) (`tag`) |
| `ENCODER`, `MLM` | none; the jobs: `ENCODER` = `weights/muril-large-cased`; `MLM` = `MURIL_DIR`, else `ENCODER` | `ENCODER`: the tagger's encoder (the shared MuRIL-large of the adapter tagger, the spelling ranker and the short-form reader; also C8L's); `MLM`: the transliteration reranker's and `l2r`'s MuRIL-base |
| `SENSE_LORA`, `SPELL_FREQ` | none; the jobs: `weights/sense_lora_large_2`, `weights/spell_freq` | the short-form reader (`RIME_SENSE=lora`) and the spelling ranker (`RIME_XLIT=freq`), both shipped |
| `SENSE_PAIR`, `SPELL_HEAD` | none: set it yourself; not shipped | research options, weights not shipped: B's six scorers (`RIME_SENSE=pair`), the spelling adapter (`RIME_XLIT=head`) |
| `XLIT_DIR` | none, required | IndicXlit (`xlit`) |
| `FB_LLM` | none | the fallback LLM folder (Gemma 4 E4B), read by `frontend/fallback/reader.py` while `RIME_FALLBACK` is on |
| `REF_DIR` | none (`part2_frozen` and `holy.sh`: `eval/runner/ref_voices`) | the reference voices: `TTS_VOICE=omnivoice`'s prompts when `VOICE_DIR` is unset, and `part2_frozen`'s speakers when `P2C` is unset |
| `OMNIVOICE`, `WHISPER`, `WHISPER_V3`, `WAVLM_SV`, `INDIC_CORE`, `INDIC_FLEX` | none | model folders of `tts`, `asr whisper`, `asr whisper_v3`, `sv`, `asr core`, `asr flex` |
| `LLM_URL` | none | the baseline server's `/v1` URL (a rerun with every completion cached needs none; `LLM_CACHED=1` in `holy.sh` skips the server) |
| `LLM_MODEL` | `sarvam-m` | the served model name; part of the LLM cache key |
| `LLM_WORKERS` | `32` | parallel baseline requests |
| `SARVAM_REVISION` | empty | written to `meta_baseline@e2e.json` |
| `JUDGE_URL` | none, required by `judge` | the judge server's `/v1` URL |
| `JUDGE_WORKERS` | `64` (`judge.sh`: `96`) | parallel judge requests |

## Code

```
config.py     every env knob and constant          data.py     items, gold labels, tag helpers
systems.py    the systems, declared once
store.py      run-folder I/O                       prep.py     tagger + transliteration stages
frontends.py  the frontend registry                audio.py    TTS + ASR stages
score.py      verdicts, row tables                 report.py   REPORT.md
judge.py      the LLM judge stage                  ../scoring/llm_judge.py  its prompt, schema, parsing
bench.py      CLI                                  ../jobs/    holy.sh, judge.sh, run.sh
```

`config.py` reads the bench's env once, including `JUDGE_VERSION`, `TAGGER_DIR`, `ENCODER`, `MLM` and `REVIEWED`; the other
modules import them from it. The model folders `XLIT_DIR`, `REF_DIR`, `OMNIVOICE`, `WHISPER`, `WHISPER_V3`, `WAVLM_SV`, `INDIC_CORE`, `INDIC_FLEX`, `JUDGE_URL` and `JUDGE_WORKERS` are read in the stage that uses them (`prep.py`, `audio.py`, `judge.py`), and `FB_LLM` by `frontend/fallback/reader.py`. The frontend's own switches (`RIME_*`) are not the bench's. The baseline's request is built by
`shared/llm.py` (`chat_body`, `post_chat`; the Appendix C body is pinned by `eval/tests/test_baseline_request.py`); run files are
read and written with `shared/jsonl.py`.

## Adding a frontend

A system is declared once in `systems.py` (`System`: name, `uses_tags` = its levels, `audio` = in the default `AUDIO`, `group` =
`final` / `baseline` / `variant`, `baseline` = the PS baseline's own handling). A frontend is a class in `frontends.py` with
`spec = <its declaration>` and `run(level)`, which writes a trace with `output` per reply. Add it to `FRONTENDS`; every stage, table and
report column follows from the registry: `config.AUDIO`'s default, the voice guard's exemption (`audio.py`), REPORT section 8 (paired differences: the `final` system against the `baseline`, and gold tags against the tagger's)
and section 9 (the final system's first 25 fact failures) and the results CSV rows (`results_csv.SYSTEMS`).
Then add it to `STAGES` (`../jobs/holy.sh` defaults). Names cannot hold `@` or `+`: `+` joins `STAGES` and `AUDIO`.

## Run

```bash
FAKE=1 N_ITEMS=1 OUT_DIR=/tmp/holy python -m eval.runner.bench items    # no models; then each stage
eval/jobs/run.sh smoke                # The cluster: 1 reply per pair x slice, STRICT
TAG=v2 eval/jobs/run.sh full          # The cluster: the whole test split
eval/jobs/run.sh judge-smoke          # The cluster: the LLM judge on 1 reply per pair x slice of SRC (default v7_rules)
SRC=v7_rules eval/jobs/run.sh judge   # The cluster: the LLM judge on a finished run -> holy_out/v7_rules_judge
VARS=JUDGE_VERSION=v2,SPLIT=validation SRC=v7_rules eval/jobs/run.sh judge   # judge v2 -> holy_out/v7_rules_judge_v2 (eval/experiments/judge_v2/)
```

**Voice bridge on and off (`RIME_BRIDGE`, `TTS_VOICE=omnivoice` only).** Under the default `TTS_VOICE=part2_frozen` and under
`TTS_VOICE=part2` the bridge is off and Part 2's own code cuts and joins the text; `RIME_BRIDGE` is ignored. With `TTS_VOICE=omnivoice` the `tts` stage delivers each text through `frontend.bridge.speak` (`frontend/bridge/README.md`):
one clip at a time with the pair's reference voice, the arrangement picked from the prompt's speed, for every text in `AUDIO`, the baseline's included. **On is the default** there; `RIME_BRIDGE=0`
(or `off`) is one plain `model.generate` per clip (`speak(enabled=False)`). Both seed
torch per text (`rng_for("tts", key, seed=TTS_SEED)`, `TTS_SEED` default 4; another value is the seed-spread run). `tts.json` records
`bridge`, the voice and the seed (and each clip's arrangement, calls, first-audio and generation seconds); the report's first lines say
`voice bridge on|off`. A run keeps one bridge setting, voice and seed (`tts` refuses to mix; clips are keyed by text, so two settings would
share files): use one `OUT_DIR` each, same everything else.

```bash
# on (default) and off, same replies, two folders
VARS="TTS_VOICE=omnivoice" TAG=bridge_on  eval/jobs/run.sh full             # RIME_BRIDGE unset = on
VARS="TTS_VOICE=omnivoice,RIME_BRIDGE=0" TAG=bridge_off eval/jobs/run.sh full   # off
# TTS and ASR only, reusing the text of an earlier run: copy items.json, trace_*.jsonl, labels_*.json, xlit_*.json into the new folder first
VARS="STAGES=tts+asr:core+score,TTS_VOICE=omnivoice" TAG=bridge_on  eval/jobs/run.sh full
VARS="STAGES=tts+asr:core+score,TTS_VOICE=omnivoice,RIME_BRIDGE=0" TAG=bridge_off eval/jobs/run.sh full
# locally with no models (both settings run; the bridge side records its plan)
TTS_VOICE=omnivoice FAKE=1 N_ITEMS=2 OUT_DIR=/tmp/on  python -m eval.runner.bench tts
TTS_VOICE=omnivoice RIME_BRIDGE=0 FAKE=1 N_ITEMS=2 OUT_DIR=/tmp/off python -m eval.runner.bench tts
```

Compare the two runs' `REPORT.md` (`facts` after ASR, per system, and the `lost_at` split `tts_asr`: the bridge only changes the audio, so only the
`@oracle` rows and `tts_asr` move) and the `rtf` / `first_audio_seconds` in `tts.json`: the bridge costs generation time (several calls a reply) and
buys the heard facts and the pauses. The text columns must be identical in both. A listening or ASR difference needs the same seeds' worth of care:
both paths of the bench make one clip at a time and seed each from its text through `shared.rng` (`TTS_SEED`, default 4).

`eval/jobs/run.sh` and `shared/jobs/sync.sh` need a `cluster.env` at the repo root (copy `cluster.env.example`): `CLUSTER_REMOTE` (the login) and `W` (the sandbox) have no default, and jobs run under that account. `TAG` is `v1` unless set; `VARS="A=1,B=2"` adds `submit -v` variables.

## generate

`python -m eval.runner.generate` makes the end-term outputs: the 25 + 25 pooled replies Appendix A selects (`appendix_a.select`, per pair),
in one pooled speaker's voice, for **ours** (the span frontend `build_frontend`) and the **baseline** (the Appendix C request of `Baseline`,
completion unchanged and unstripped). Both texts are spoken by **Part 2's frozen inference**, the one Part 2 submits:
`part2/scripts/run_inference.sh --batch items.csv --system final` (`part2_frozen.py`), in Part 2's own environments (its `P2_*`
variables, or `P2_ENV_SETUP`: a file Part 2's scripts source first). It finds Part 2 at
`P2_REPO`, else in `part2/` beside this repository (the code.zip layout). Part 2's code is called, never copied or changed.

```bash
python -m eval.runner.generate --pick-speaker --seed S --speakers speakers.txt --exclude-team OURS   # the part3_speaker pick: no models
FAKE=1 python -m eval.runner.generate --inputs <released>/ --exclude-team OURS --seed S --prompt-dir voice/ --out out/ \
    [--system ours|baseline|both] [--speakers speakers.txt --speaker-id <pick>] [--code-commit C]   # FAKE=1: tones, no models, no Part 2
python -m eval.runner.generate --out out/ --check          # generates nothing; one FLAG line per problem; exit 1 on any
submit -P <project> -o <log> -e <log> -v INPUTS=<released folder>,SEED=...,EXCLUDE_TEAM=...,SPEAKERS=...,SPEAKER_ID=...,PROMPT_DIR=...,OUT=...,CODE_COMMIT=... eval/jobs/generate.sh   # the cluster; arguments in jobs/generate.sh
```

- Inputs: the released folder, one folder per team (`<released>/<team_id>/[part3/][inputs/]<pair>.jsonl`; only files whose name has
  hi-en / ta-en, a part3 folder's when there is one, nothing under `answers/`), or jsonl / CSV files (`--id-key`, `--text-key`,
  `--pair-key`, `--team-key`; the pair falls back to the file name, then the id prefix). The pooled id (Appendix A) is
  `team_id/item_id`: the team from `--team-key`, else `--team`, else the team folder of a release (a folder given, or files from two or
  more team folders); the id alone only in a dry run. `--exclude-team` with no team on any candidate, and a repeated pooled id, stop
  the run. `selection.json` records the teams found, the replies per team and pair, and how many of ours were left out. A reply is a
  pair's pooled id: the two pairs may reuse an id. No output file names a machine path (inputs relative to the folder given; the
  prompt folder, speakers file and output folder by their own name; `--code-commit` names the commit from an unpacked code.zip).
- The speaker: `--pick-speaker` prints Appendix A's `part3_speaker` pick before anything else, so its enrollment can be fetched;
  `--speaker-id` (generate.sh `SPEAKER_ID`) stops the run when the enrollment given is not the pick's.
- **The voice (`--prompt-dir`).** The pooled speaker's enrollment: `<lang>.wav` for any of hi / ta / en. A pair uses the clip of its own
  language, else the one clip there is (Part 2 clones across languages); two clips and none in the pair's language is an error. Part 2
  transcribes the enrollment, picks bank donors, converts them with its Seed-VC and builds the anchor itself: nothing else is given.
- **What Part 2 is asked.** `out/part2/items.csv`, one row per clip: `enrollment` (a copy in `out/part2/enroll/`), `enroll_lang`, `text` (the
  spoken text, exactly as Part 2 will say it), `lang` (hi / ta), `key`, `out` (`clips/<clip>.wav`); every path is relative, so no machine
  path reaches the outputs. Its console goes to `out/part2/run.log`; `part2_run.json` keeps its return code, time and commit.
- **Seeds.** One per reply, shared by both systems: the key `part3|<seed>|<pair>|<pooled id>`, which Part 2 turns into the clip's seed with
  its own `include/text.py` `seed_for` (`int(sha1("<P2_SEED>|<key>")[:8], 16)`, P2_SEED 42) and seeds chunk i with seed + i. `reply_seed`
  computes the same number for the manifest; `eval/tests/test_generate.py` checks it against Part 2's code when `part2/` is beside us.
- Out: `<system>/<pair>/<pooled id, "/" -> "__">.wav`, `manifest.csv` (sha256, seconds, rate, seed, the text sent to the voice, ms per
  stage; `voice_ms` is the batch's mean, Part 2 reports no per-clip time), `selection.json` (seed, team, input hashes, ids in selection
  order, speaker pick), `generate_meta.json` (commit, settings, the model folders by their last two path parts, Part 2's script, system and
  commit, prompt hashes, argv), `baseline_completions.jsonl` (keyed by pair and pooled id), `part2/` (the batch, the enrollment copies, clips
  not yet moved to their place) and `part2_run.json`.
- **No error stops the run; everything falls back and is recorded** (`generate_meta.json` `fallbacks`; a `WARN` line in the log):
  - *research switches:* a switch whose weights are not shipped (`RIME_SENSE=pair`, `RIME_XLIT=head`, a `TAGGER_DIR` that is an
    `m_ind` run folder or an ensemble `.json`) gets one `WARN` line naming the switch and "weights not shipped"; when its weights
    are missing or fail to load, the run falls back to the shipped default (`RIME_SENSE=pair` -> `RIME_SENSE=lora`,
    `weights/sense_lora_large_2`; `RIME_XLIT=head` -> `RIME_XLIT=freq`, `weights/spell_freq`; an unloadable `TAGGER_DIR` -> the
    shipped tagger `weights/tagger_lora_large/tagger_lora_large.pt`) before any part is turned off, recorded in `fallbacks`. The
    benchmark (`holy.sh`, `bench`) keeps its errors for these switches;
  - *frontend load:* a model of ours that fails to load, or that cannot read two probe replies, is dropped, in the order of
    `LOAD_STEPS` (after the shipped weights: L12, the E4B fallback, the spelling ranker (to the MuRIL rerank), transliteration, then
    the rules-only tagger); the step used and each failed step's error are in `fallbacks.frontend_load`;
  - *ours' text, per reply:* `frontend/renderer/safe.py` `SafeFrontend`, full -> lite (no L12, no E4B fallback) -> rules (the
    rules-only tagger) -> rules_plain (no transliteration) -> sanitized (the reply through the sanitizer) -> raw (the reply as
    given); a level whose output is empty or over ten times the reply is skipped too;
  - *baseline:* a request that fails its five tries, or an empty completion, is spoken as the reply itself (never cached, so a
    rerun asks again); with no server and no cached completion the baseline wav is not made (a flag), and ours is made anyway;
  - *voice:* the clips Part 2 did not make are asked again (`VOICE_RETRIES` rounds, `part2/items_retry<n>.csv`, `part2_run.json`
    `retries`), then once more with the sanitized reply (ours) or the reply (baseline) as the text.
  Errors are recorded by type and a short message with any absolute path replaced by `<path>`. The run's exit code is 1 only when a
  wav is still missing or bad (`--check`). In `generate.sh`, missing weights of ours and a baseline server that fails are `WARN`
  lines; Python, the enrollment and Part 2 are still checked before any work (nothing can be spoken without them).
- Resumable: a finished wav is kept, a rerun makes the missing ones (Part 2 also keeps an output that exists), a wav that differs from the
  manifest stops the run (never overwritten). A clip Part 2 fails on gets no row and `--check` flags it. `--check` flags a missing id, an
  unreadable or silent wav, a sample rate or sha256 that differs from the manifest.
- Without batch: the job is a bash script whose `# scheduler directive` lines are comments. From the repository root, with `cluster.env` filled in
  (`cluster.env.example`: TORCH_PY, VLLM_ENV, W, M and the model folders), run
  `JOB_WORKDIR=$PWD INPUTS="a.jsonl b.jsonl" SEED=S EXCLUDE_TEAM=T SPEAKERS=speakers.txt PROMPT_DIR=voice/ OUT=out/ bash eval/jobs/generate.sh`
  on a machine with one A100-class GPU (the Sarvam-M server, then our frontend, then Part 2's inference).
- `jobs/generate.sh` runs Part 2's own checks first on a batch with no rows (`out/part2/preflight.csv`): environments, public models,
  adapter, Seed-VC checkpoint and donor bank, with nothing generated.
- The bench's `tts` stage speaks through the same submitted Part 2 by default (`TTS_VOICE=part2_frozen`; its speakers are Part 2's dev
  enrollees only when `P2C` is set). `TTS_VOICE=part2` (Part 2's development folder `P2C`, `part2_voice.py`: their `long_generate`
  and dev enrollees; not shipped) stays an explicit option; the end-term outputs use only the submitted Part 2.
- `--completions-only` (used by `jobs/generate.sh` before the voice phase) fetches the baseline completions and stops.
