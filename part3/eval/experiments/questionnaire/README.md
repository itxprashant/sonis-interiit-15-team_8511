# questionnaire: what to ask, how to check answers, how answers become rules

Branch `member_c-questionnaire` (base part-3 `main` 6c71cbd + the plan `docs/plans/questionnaire_renderer.md`). Own
ledger `outputs/questionnaire/campaign.json` (budget 10 h of the cluster walltime, self-set on 27 Nov 2026 as for the other
studies; the user can change it), own cluster folder `workdir/member_a/member_c_part3_questionnaire/`.

**Question.** A renderer for a language pair can be compiled from answers to questions about how written facts are said
(the plan). What should the questions be like, which follow-up questions are needed, can the corpus tell good answers
from bad ones without a native speaker, and how do answer pairs become rules?

**Rules kept throughout.** Rules for each run are written here before it runs. The eval `test` split is never read.
The hand regex (`frontend/regex_based`) and its tables are never shown to an answerer or used to build a rule; it is
scored on the same spans as the incumbent. Gold readings are only used to score. Question pools come from the
`gemma_v1` **train** split, minus any reply whose text equals an eval reply. Answering models are open models
(PS §4.6). Nothing becomes a frontend default.

## Pieces

- `frontend/questionnaire/` (opt-in library): `core.py` fact fields, derived values, number atoms (the declared number
  core = the existing `verbalisers`), predicates, category envelopes; `written.py` recogniser induction (number runs ->
  slots by value; word positions -> value-carrying tables, unified across skeletons that share a word); `spoken.py`
  alignment of a reading to atoms / copied words / literals and the decision-list learner; `pack.py` build, commit
  rule (`miss` / `ambiguous` / `reader_gap` go to the fallback), trace. Tests: `frontend/questionnaire/tests/`.
- `gold.py`: TIME (DATETIME with kind time) and MONEY gold spans of `devr` tune / hold and `clean` validation, the
  reading language of each span, the scorer (`correct`: a reading equals an accepted reading after the eval scorer's
  spelling folds and is not a forbidden one), and the hand-regex incumbent (full render path on the span alone, gold tag
  and language).
- `corpus.py`: DATETIME / MONEY spans of `gemma_v1`, shapes (exp1's shape function), the pool of instance questions
  (`inputs/pool.jsonl`: up to 3 distinct surfaces for each of the most frequent shapes, ~400 per pair and family).
- `packs/*.json` (from `export_pack.py`): compiled packs as plain JSON (every regex with its tables, defaults and
  dropped words; every reading case; the answers behind each; `how_to_read`). Loaded back with
  `frontend.questionnaire.pack.from_json`, each reads all 32,936 corpus forms exactly as the original.
- `answer_spec.json` (from `spec.py`): question types, answer formats, normalised answer records and checks, with real
  answers as examples, for anyone building rules from the answers.
- `prompts.py` question formats I0–I3, P and the answer parser; `probes.py` designed probes; `items.py` every question
  of the first run; `job.py` + `vllm_gen.py` the cluster run.

## Sets and the incumbent

| Set | hi time | hi money | ta time | ta money | use |
|---|---|---|---|---|---|
| `devr_tune` | 82 | 157 | 104 | 179 | answer-quality gold (Exp A, C) |
| `devr_hold` | 36 | 63 | 37 | 73 | compiled-renderer scoring |
| `validation` | 130 | 221 | 61 | 168 | compiled-renderer scoring (final) |

Hand regex on the same spans (full render path, gold tag and language): devr_tune 98.8 / 82.8 / 74.0 / 72.6 %;
devr_hold 91.7 / 74.6 / 70.3 / 76.7 %; validation 94.6 / 92.8 / 90.2 / 89.3 % (hi time / hi money / ta time / ta
money). Misses include gold conventions (bare `10 L` tagged MONEY must add रुपये; Tamil gold says ஒன்று மணி where
the regex says ஒரு மணி). The ruler is fixed and applies to every system alike.

## Experiments

- **A. What should a question be like?** The same gold spans asked four ways (I0 bare, I1 + reply context, I2 + what a
  good answer keeps, I3 + three format examples from the other family), plus designed probes (P) and corpus instances.
  Measured: share of answers that parse, whose meaning agrees with the written digits, and whose reading is accepted;
  then the compiled renderer from each kind of question on held-out spans.
- **B. Which new questions?** Pool-based simulation: start from a core of questions, add follow-ups by a strategy
  (residual by frequency, residual by diversity, conflict / probe-gap triggers, random), compile after each batch,
  measure coverage and accuracy curves on held-out spans. Answers come from the cached pool answers, so strategies
  differ only in which questions they ask.
- **C. Checking answers against the corpus.** Signals per answer (written-side support, digits agree with the stated
  meaning, reading aligns to the meaning with no unexplained number word, self-consistency over 5 samples, cross-model
  agreement, attestation of the reading's words in native-script corpus text) scored against gold acceptance: AUC per
  signal, and precision / yield of auto-approval.
- **D. How answer pairs become rules.** Induction from instance answers (this library) vs rule questions answered as
  templates; learning curves in the number of answered questions; scored against the hand regex.

## Run 1: answers (rules written before the run)

Models: Sarvam-M (24B), Qwen3-4B-Instruct-2507, Gemma-4-E4B-it (vLLM bf16, seed 4, thinking off; greedy for one
answer, temperature 0.8 / top-p 0.95 for 5 samples). Gemma-4-E4B shares a family with the Gemma-4-31B that wrote the
eval replies: its agreement with gold may be inflated; report it separately. 6,082 prompt records per model
(`items.py`): gold 522 x I0–I3 + 522 sampled; pool 1,606 + 1,606 sampled; probes 260. Outputs only: no rule is
compiled on the cluster.

Pre-registered reading of Exp A (gold spans, per model, per pair and family): a format is better if its accepted share
is higher by more than the 95% bootstrap interval of the paired difference (items resampled). The answer-check signals
of Exp C are computed only from the answer, its samples, other models' answers and the corpus, never from gold.

## Run 2: held-out fallback readings and rule questions (rules written before the run)

Same models and settings. `held`: devr_hold + validation spans in format I2, the fallback model's run-time reading
(never used to build rules). `rule`: the 16 rule questions of `rules.py` per pair and reading language.

## Run 3: question design v2 (rules written before the run)

Informed by runs 1–2 (answers add context-only detail, mis-spell, switch script; abstract templates are poor while
concrete exceptions are good). Two formats on the same gold and pool questions: **I4 written-only** (I1 + read only
what the written form shows, no part of the day / am-pm it does not show; money always with its currency; standard
spelling in the requested script) and **I5 seeded** (I4 + four approved same-family answers from other replies: the
stand-in for native-approved seeds; drawn from devr_tune gold preferred readings). Held-out spans also in I0 and I4 (the
fallback in each model's better format). Models: Sarvam-M, Gemma-4-E4B, and Qwen3.8-27B as a larger answerer (if vLLM
0.23 loads it). Reading rules fixed now: I5 on devr_tune is reported on items whose surface differs from every seed
surface of its group (a seed with the same surface would be copied); format comparisons as in run 1; compile settings
fixed at the 28 Nov values (checks parsed, kind, fact, digits, aligned, script; case precision 0.7; support 2;
faithful answers; per-pair packs).

## Run 4: the agentic loop (rules written before the run; approved by the user 28 Nov)

`loop.py`, one cluster job per model (Sarvam-M, Gemma-4-E4B, Qwen3-4B, Qwen3.8-27B in parallel), the model loaded
once. Per pair: round 0 asks the core (the 65 designed probes in the native language and English, and the 20 most
frequent corpus shapes per family); then 6 rounds of 40 questions generated from the current rules' failures on corpus
train surfaces (`corpus.py surfaces`: 32,936 distinct forms with counts and one reply each): residual (12), gap (8),
choice (4), exception (6), retry (4), agent (6, written forms the model proposes after seeing the rules' covered and
missed forms); unfilled quota goes to residual. Questions use I4 (written-only) in round 0 and I5 with the model's own
approved answers as seeds afterwards. **No gold and no eval data enters the loop**: an answer is approved when it passes
the checks (parse, kind, meaning, digits, alignment, script) and agrees with at least 2 of its 3 samples (T = 0.8).
Compile settings as fixed on 28 Nov.

Reading (`loop_eval.py`, offline): after every round, compile that model's approved answers so far and score
validation and devr_hold (pack accuracy / commit / pack → Gemma-4-E4B I0 fallback). Reported: the curve over rounds;
questions and approval rate per trigger; the final pack against the model's own round-0 pack (does generated follow-up
questioning help?) and against run 3's pool answers in I4/I5 compiled the same way (the pool had no samples, so its
approval lacks the self-agreement test: a known difference). The loop is judged useful if its final pack → LLM beats
its round-0 pack → LLM on validation in at least 3 of the 4 groups.

## Run 5: loop v2 (rules written before the run)

Three changes from what run 4 showed (results below): (1) tokeniser: in `Rs.500` the dot ends `Rs.` (it was read as
the number .500, which made every `Rs.`-amount ambiguous and every choice answer fail); (2) declined shapes: a stable
answer (≥ 2 of 3 samples agree) saying a corpus shape is not this family (a date asked as a time) removes the shape
from the residual pool and counts it as declined coverage (run 4 spent 136 of Sarvam's 217 residual questions on
dates); (3) **audit** questions: corpus forms the rules already read, one per case, thinnest cases first, so a wrong
generalisation meets fresh answers and is outvoted at the next compile (run 4 only asked about failures, and its
precision fell as coverage rose). Quotas per round: residual 10, gap 6, choice 2, exception 4, retry 4, agent 6, audit
8. Everything else as run 4; same criterion (final pack → LLM beats round 0 in ≥ 3 of 4 validation groups).

## Run 6: loop v3, a native in the loop (rules written before the run)

Runs 4–5 show the self-approved loop carries the answering model's conventions into its rules and cannot correct
them (audits check rules against the same model). Loop v3 = v2 + (1) **native seeds**: four approved answers per
(pair, family, reading language) shown in every question from round 0, in place of the model's own approved answers
(simulated, as in run 3's I5, by devr_tune gold preferred readings; devr_tune is never scored here); (2) one
language-neutral line in every question: keep any grammatical ending attached to the written form. Models: Sarvam-M,
Gemma-4-E4B, Qwen3.8-27B. Same quotas and criterion as run 5; also compared with run 5 at equal question counts.

## Results

### Runs 1–2 (27–28 Nov; 6 debug jobs, 2,180 s of GPU, all exit 0)

**A. Question format, answers to devr_tune gold spans** (accepted share over the 473 items whose surface is not a
run-3 seed surface; paired bootstrap 95% intervals; `analyze formats`):

| Model | I0 bare | I1 context | I2 guided | I3 + shots | significant differences |
|---|---|---|---|---|---|
| Sarvam-M | 52.0% | 56.7% | 53.5% | 53.1% | I1 − I0 +4.7 [+1.7, +7.6]; I2 − I1 −3.2 [−5.9, −0.4] |
| Gemma-4-E4B | 41.2% | 30.2% | 24.9% | 33.2% | I1 − I0 −11.0 [−14.6, −7.6]; I2 − I1 −5.3; I3 − I2 +8.2 [+5.3, +11.4] |
| Qwen3-4B | 11.0% | 11.0% | 14.0% | 12.9% | I2 − I1 +3.0 [+0.8, +4.9] |

Wording moves acceptance by up to 16 points
and the best format differs by model. Failures seen in the answers: a reading in the wrong script (Gemma with the I2
guidance writes romanised `do bajkar pandrah minute`); detail added from context or invented (`शाम के पाँच बजकर दस
मिनट` for `5:10 baje`, `दो पंद्रह पीएम` for `2.15`); misspelling (`बाजे` for बजे, copying romanised `baje`); wrong
numbers and empty meanings (Qwen3-4B returns `hour: null` in 92% of I2 Hindi time answers). Best cells: Gemma I0
Hindi time 79.3%, Sarvam I2 Hindi money 72.0%; every model is far below the hand regex on the same spans.

**Rule questions vs instance questions.** Asked for a template per case, models return unusable rules: `{number} लाख
{amount}`, `रुपीज़ {amount}`, `{hour} बजकर आधा, {next_hour} बजे`, a template with an example pasted inside it. The
concrete *exceptions* in the same answers are mostly right (`₹2.5 lakh` → இரண்டரை லட்சம், `₹500` → ஐநூறு ரூபாய்).
Compiled on validation (same recognisers in both arms): Sarvam rule templates commit more but at 62% / 53% / 46% / 0%
precision (hi time / hi money / ta time / ta money) against 97% / 85% / 80% / 80% for cases induced from instance
answers. **Ask concrete written forms; let the compiler generalise.**

**C. Checking answers without gold** (1,566 I2 answers, 3 models; AUC for gold acceptance): self-consistency over 5
samples 0.77, alignment cost 0.71, cross-model agreement 0.69 (0.91 on Hindi time), corpus bigram attestation 0.63
(0.81 on Hindi time), script 0.59, digits-agree-with-meaning 0.54 (necessary, but says nothing about phrasing). A
logistic combination (5-fold by item) reaches AUC 0.90: auto-approving p ≥ 0.8 keeps 11% of answers at 92% precision,
p ≥ 0.5 keeps 26% at 79%; the rest would go to a native. (The combination is fitted on gold labels, so a new language
needs a small labelled set to fit it; the single signals need none.)

**D. Compiling answers into rules.** Compiling the raw pool answers failed: most spans ended in a reader gap (Sarvam pool answers, validation Hindi money: 0% committed). Fixes, each found on the
answers and kept: majority cases (precision ≥ 0.7 instead of unanimity); answers must pass parse / kind / meaning /
digits / alignment / script checks; a word carries a value only with ≥ 3 supporting answers (`baj → pm` came from one
answer); an answer whose meaning its own written form does not carry teaches no case (context-imported `pm`);
learned defaults for fields no word carries (≥ 80% agreement: currency INR for bare amounts); cases need ≥ 2 answers;
one pack per language pair (a joint pack let Hindi and Tamil answers fight); copied words exclude punctuation (a bug);
one canonical form per amount (`500`, not `5E+2`: the faithfulness check compared text and dropped every amount ending
in zero, a bug found 28 Nov; fixing it raised Hindi money commit from 83.3% to 91.4%).
Sarvam pool + probe answers, validation spans, fallback Gemma-4-E4B I2:

| Group | commit | precision | pack | pack → LLM | LLM alone | hand regex |
|---|---|---|---|---|---|---|
| hi time | 27.7% | 97.2% | 26.9% | 54.6% | 48.5% | 94.6% |
| hi money | 91.4% | 85.1% | 77.8% | 79.2% | 27.1% | 92.8% |
| ta time | 24.6% | 80.0% | 19.7% | 70.5% | 72.1% | 90.2% |
| ta money | 62.5% | 80.0% | 50.0% | 72.6% | 39.9% | 89.3% |

Pooling the three models' answers lowers commit (conventions conflict). Before these fixes, Sarvam's designed probes alone already gave
Hindi money rules at 88.6% precision (47.5% commit).

**B. Follow-up questions** (Sarvam answers, batches of 25, held-out devr_hold + validation; acc / commit / corpus dev
coverage): Hindi money, residual-driven follow-ups reach 61 / 70 / 82 after 25 questions vs 50 / 55 / 67 for
frequency order (random 61 / 69 / 81: the pool is already one question per shape); frequency order needs 100 questions
to reach 63% accuracy, residual 50 to reach 65%. Times plateau at 23–28% (hi) and at most 17% (ta) under every strategy:
answer quality, not question choice, is the limit there. Tamil money is unstable (48 → 12 → 48 between batches): one
batch of noisy answers can flip a dominant case, so the plan's replay-diff gate is required, not optional.

### Run 3 (28 Nov; Gemma-4-E4B 510 s, Sarvam-M 997 s, exit 0; Qwen3.8-27B still running at writing)

**A, continued: written-only (I4) and seeded (I5) questions** (same 473 items; seed-surface items excluded):

| Model | I0 | I1 | I4 written-only | I5 seeded | I4 − I1 | I5 − I4 | I5 − I0 |
|---|---|---|---|---|---|---|---|
| Sarvam-M | 52.0% | 56.7% | 61.7% | 74.2% | +5.1 [+1.1, +9.1] | +12.5 [+8.0, +17.1] | +22.2 [+17.8, +26.8] |
| Gemma-4-E4B | 41.2% | 30.2% | 47.1% | 66.2% | +16.9 [+11.8, +21.8] | +19.0 [+14.6, +23.3] | +24.9 [+19.9, +30.2] |

I5 Hindi time: Sarvam 92.8%, Gemma 94.2% (hand regex 98.8% on devr_tune). Seeding also fixes Gemma's script
(romanised readings vanish). Caveat: the seeds are gold readings from the same dev set, so they teach the gold's
conventions too; that is what native-approved seeds are for, but it is an upper bound for a first, unreviewed round.

**D, continued: packs from each format's pool answers** (validation, never a seed source; fallback = Gemma-4-E4B in
I0, its best format; LLM alone = that fallback on every span). Pack accuracy (commit / precision) and with fallback:

| Group | best pack (source) | pack → LLM | LLM alone | hand regex |
|---|---|---|---|---|
| hi time | 56.9% (58.5 / 97.4; Gemma I5) | 80.8% | 73.1% | 94.6% |
| hi money | 78.3% (91.4 / 85.6; both models I5) | 83.3% | 45.2% | 92.8% |
| ta time | 29.5% (32.8 / 90.0; Sarvam I4) | 77.0% (both models I4) | 75.4% | 90.2% |
| ta money | 64.9% (79.2 / 82.0; both models I5) | 72.6% | 28.6% | 89.3% |

Better questions raise what the compiler can commit to (Hindi time commit 27.7% with I2 → 58.5% with I5 at the same
precision). On money the compiled rules with an LLM fallback beat the LLM alone by 38–44 points; on time by 2–8. The
hand regex is still ahead everywhere (by 9–17 points with fallback).

### Run 4 (28 Nov; the agentic loop v1)

Sarvam-M and Gemma-4-E4B, 820 questions each (core 340, 6 rounds × 40 per pair). Validation, pack accuracy /
pack → Gemma-4-E4B I0 fallback, round 0 (core only) → final:

| Group | Sarvam r0 | Sarvam final | Gemma r0 | Gemma final |
|---|---|---|---|---|
| hi time | 42.3 / 70.8 | 61.5 / 73.8 | 26.2 / 67.7 | 56.2 / 63.1 |
| hi money | 60.2 / 81.9 | 71.5 / 81.9 | 65.2 / 82.4 | 70.6 / 81.0 |
| ta time | 34.4 / 65.6 | 45.9 / 55.7 | 36.1 / 67.2 | 45.9 / 55.7 |
| ta money | 38.1 / 63.7 | 56.0 / 66.7 | 50.6 / 65.5 | 54.8 / 67.3 |

**Fails the pre-registered criterion** (Sarvam 2 of 4 groups, Gemma 1 of 4). The loop raises the pack alone by 10–30
points (Hindi time commit 36–55% → 75–83%), but on time the newly committed rules (≈ 55–75% precision) are worse than
the fallback alone (Gemma I0: 73–75%), so committing more lowers the combined score. Approval by trigger (asked /
approved, Sarvam; Gemma): exception 35/30; 38/38, retry 48/30; 48/31, gap 96/42; 94/30, agent 55/10; 31/16, residual
217/29; 237/38, choice 29/0; 32/0. Causes found: choice questions came from a tokeniser bug (`Rs.500`); residual
questions went mostly to dates (136 of Sarvam's 217 answered "date") and the same date shapes were asked again; no
question ever checked what the rules already read. The model-proposed questions are genuinely new kinds of form:
Tamil endings glued to times (`3:30 pm-க்கு`, `15:30-க்குள்ள`, `7:45-ல`), `49,750/-`, `₹79L`, `66cr`, `100 करोड़`,
`10,000 rupaye`; some answers to them drop a value (`₹ 17.5 L` → सत्रह दशमलव पाँच रुपये, the lakh lost) and pass the
checks, which do not test that every fact field is spoken.

Qwen3.8-27B (single answers only; its sampled pass hit the 29-min debug wall in a3 and was dropped) on the gold
spans: I4 37.4%, I5 30.9% overall (I5 − I4 −6.6 [−10.6, −2.5]: seeds help its Hindi time, 59.4 → 79.7%, and hurt
its Tamil time, 33.3 → 25.8%). Its loop (run 4): Hindi time pack 40.8 → 73.1% at 92.3% commit, pack → LLM 70.0 →
79.2% (best Hindi time of any system built here; Gemma alone 73.1%, hand regex 94.6%); Hindi money 84.6 → 82.8%; Tamil
time 68.9 → 62.3%; Tamil money 67.3 → 66.7% (criterion: 1 of 4). Qwen3-4B's loop approves only 153 of 820 answers and
its packs stay below the fallback (Hindi money pack 13.6%).

**Tamil time diagnosis** (Sarvam's final run-4 pack on validation: 23 wrong, 13 right of the Tamil-reading spans).
(1) Endings dropped: `4 மணிக்கு` → நான்கு மணி (gold நான்கு மணிக்கு). The answers themselves drop them (`12:00-க்கு` →
பன்னிரண்டு மணி, `7:00-க்குள்ள` → ஏழு மணி, `9:20am-க்கு` → ஒன்பது இருபது), only 9 of 64 approved Tamil time answers
had an ending in the written form, and case conditions could not see whether a word was written. Added (28 Nov):
conditions `nw==0` / `nw>=1` (written words present), so a rule can copy a written ending; this alone moved round-0
Tamil time packs from 34.4 → 47.5% (Sarvam) and 36.1 → 49.2% (Gemma), with the Rs.500 fix, but not the final packs,
whose answers lack endings. A question type is missing: how the reading changes when an ending is attached (the plan's
"local question", e.g. `9:40-க்கு`); and the written-only wording should keep attached endings. (2) Conventions only a
native can settle: 24-hour times (models பதினாறு முப்பது, gold மாலை நாலரை மணி) and am/pm (models பத்து ஏ எம், gold
காலை பத்து மணி).

### Run 5 (28 Nov; loop v2: audit questions, declined shapes, Rs.500 fix)

820 questions per model. Validation, pack / pack → LLM, round 0 → final (run-4 loop v1 final in brackets, re-scored
with the same compiler): Sarvam hi time 38.5 / 71.5 → 60.0 / 72.3 [57.7 / 70.8], hi money 67.9 / 84.2 → 72.4 / 82.4
[same], ta time 47.5 / 68.9 → 47.5 / 55.7 [45.9 / 55.7], ta money 51.8 / 67.3 → 56.0 / 66.7 [same]; Gemma hi time
26.2 / 67.7 → 55.4 / 63.8 [53.1 / 62.3], ta money 50.6 / 65.5 → 54.8 / 67.3. **Fails the criterion again (1 of 4 for
both).** Approval rises (Sarvam 446 vs 367 of 820; audit questions 86 of 96 approved) and 34–40% of Hindi corpus time
forms are now declined as dates instead of re-asked, but audits test rules against the same model's answers: they
catch inconsistency, not a wrong convention.

### Run 6 (28 Nov; loop v3: simulated native seeds + keep endings)

Validation, pack / pack → fallback, round 0 → final; fallback **Gemma-4-E4B I0** (unseeded), as in runs 4–5:
Gemma v3 hi time 49.2 / 77.7 → 53.8 / 78.5 (v2: 26.2 / 67.7 → 55.4 / 63.8), hi money 62.9 / 84.2 → 72.4 / 82.4,
ta time 34.4 / 67.2 → 39.3 / 65.6, ta money 50.6 / 65.5 → 54.2 / 66.7 (criterion 2 of 4). Sarvam v3 is worse than
its v2 on Tamil time (pack 19.7% at 63.9% commit): `9 am` → ஒன்பது மணி (the written am carried no value, so a
whole-hour rule without am/pm applied) and gold accepts `X மணி Y நிமிடம்` for some items but not others.

**Fair comparison: the fallback seeded too** (Gemma-4-E4B I5, the same four approved answers; validation):

| Group | Gemma I5 alone | Gemma v3 loop → Gemma I5 | Gemma v2 loop → Gemma I5 | hand regex |
|---|---|---|---|---|
| hi time | 75.4 | 78.5 | 63.8 | 94.6 |
| hi money | 91.9 | 88.7 | 89.1 | 92.8 |
| ta time | 54.1 | 54.1 | 52.5 | 90.2 |
| ta money | 53.6 | 69.0 | 68.5 | 89.3 |

LLM alone on validation in other formats: Gemma I0 73.1 / 45.2 / 75.4 / 28.6; Sarvam I0 60.0 / 85.1 / 45.9 / 76.8;
Sarvam I4 65.4 / 86.0 / 60.7 / 70.2 (hi time / hi money / ta time / ta money). Seeds make a 4B-effective model nearly
match the hand regex on Hindi money (91.9 vs 92.8). Compiled rules add most where the seeded model is weak (Tamil
money +15.4, Hindi time +3.1) and cost a little where it is strong (Hindi money −3.2): the next step is to choose,
per family, between the rules and the model without gold (e.g. by their agreement on corpus forms).

**Choosing rules or model per family without gold: referee agreement fails** (`route.py`). On pool forms (train) the
rules read, compare rules vs fallback (Gemma I5) agreement with a referee (Sarvam I5); route each (pair, family) to the
side that agrees more; score on validation. For the Gemma v3 loop it routes 4 of 4 to the model (one a tie), right on
Hindi money (model 91.9 vs rules-first 88.7) but wrong on Tamil money (53.6 vs 69.0) and Hindi time (75.4 vs 78.5).
The two seeded models agree with each other where both are wrong and the rules (a consensus of many answers) are right;
where the referee also built the rules the test is circular. A gold-free selector needs a referee independent of both
(a native spot-check of a few disagreements per family is the cheap candidate).

Qwen3.8-27B v3 (native seeds) is worse than its v1: Hindi time pack 56.9% (v1 73.1%), Tamil time corpus commit 3.4%;
native seeds help the loop for Gemma, not uniformly (Sarvam and Qwen3.8-27B lose on Tamil time).

**Against the strongest seeded model.** Seeded Sarvam-M alone (I5) on validation: 77.7 / 88.7 / 63.9 / 80.4 (hi time /
hi money / ta time / ta money); seeded Gemma-4-E4B alone 75.4 / 91.9 / 54.1 / 53.6; Qwen3.8-27B I0 alone 78.5 / 58.4 /
39.3 / 38.1. Best compiled rules with seeded Sarvam as the fallback: hi time 80.0 (Qwen3.8-27B v1 loop) / 79.2 (Gemma
v3), hi money 89.6 (Gemma v3 core; 86.0 after its rounds), ta time 63.9 (Gemma v3 core), ta money 83.3 (Gemma v3).
So against a strong seeded model the rules add 0–3 points and can cost 3; their value there is speed, determinism and
the trace from a reading to the answers behind it, not accuracy. The hand regex stays ahead in every group (94.6 /
92.8 / 90.2 / 89.3).

### What the study answers (28 Nov)

1. **What should questions be like?** Concrete written forms, not rules: template questions give 0–62% precise rules,
   instance answers 80–97%. Wording matters by up to 25 points and is model-dependent; the robust recipe is
   written-only wording plus a few approved same-family answers shown in the question (I5: +22 / +25 points over bare
   questions for Sarvam / Gemma). Ask about the meaning the written form carries, separately from what the context adds.
2. **Which new questions?** Generate them from the compiled rules' own failures: forms no rule matches (residual),
   forms matched but unreadable (gap), thin rules' neighbour values (exception), and forms the rules already read
   (audit: 85–90% approved, and the only check on over-generalisation); record shapes a stable answer declines; let the
   model propose forms too (it found Tamil endings after times, `/-`, `₹79L`, `66cr`). Coverage-driven follow-ups are
   about twice as efficient as frequency order early on. A self-approved loop cannot correct the answering model's
   conventions; a native is needed in the loop (simulated seeds already fix much of it).
3. **Checking answers from the corpus.** Self-consistency over samples (AUC 0.77), cross-model agreement (0.69),
   corpus bigram attestation (0.63) and alignment cost (0.71) each separate good answers from bad; combined 0.90 (auto-
   approve 11% of answers at 92% precision). Digits-agree-with-meaning is necessary but carries no phrasing signal.
   A referee model is not an independent judge when it shares seeds with the answerer.
4. **From pairs to rules.** Number runs map to typed slots by value; words become value-carrying tables (≥ 3 answers,
   P ≥ 0.75, lift ≥ 1.25) with learned defaults; readings align to number atoms / copied words / literals; cases are a
   decision list learned by majority (≥ 2 answers, ≥ 70%) over value and written-word conditions, applied only inside
   the categories their answers covered; answers whose meaning the written form does not carry teach nothing; one pack
   per language pair. Spec for rule builders: `answer_spec.json`.

### False matches fixed; packs exported as JSON (28 Nov, afternoon)

Reading the generated regexes showed two ways a form could be **misread** (worse than a miss, which goes to the
fallback): `$` sat in a table without a value, so the INR default made `$120` "रुपये"; `million` sat beside the rupee
words without its scale. Fixes in `written.py`: (1) currency symbols are declared like digits (`$` USD, `₹` INR, `£`
GBP, `€` EUR, `¥` JPY) and an answer whose currency contradicts a written symbol is rejected (Gemma had answered
`$120` → "एक सौ बीस रुपये" with currency INR, passing every other check); (2) a consistency pass re-reads every answer
with the generated regexes and drops a word whose answers mostly disagree with what the regexes extract (removed in
the Gemma v3 Hindi pack: `करोड़`, `lac`, `crores`, one answer each); (3) a word may carry a value from a unanimous pair
of answers (recovers `lakhs`). Separators `: . , / -` are never dropped; a recogniser whose table empties is removed.
Validation, final loop packs, pack / pack → Sarvam I5, before → after: Gemma v3 hi money 72.4 / 86.0 → 72.4 / 88.2, ta
money 54.2 / 83.3 → 54.2 / 85.1; Sarvam v2 hi money 72.4 / 86.4 → 70.6 / 87.8, ta money 56.0 / 78.6 → 57.1 / 85.1;
Qwen3.8-27B v1 hi money 72.9 / 86.9 → 67.0 / 86.4, ta money 57.1 / 80.4 → 52.4 / 83.9 (time unchanged). Commits fall
and precision rises (Sarvam ta money 81.8 → 91.4% of committed spans); 5 of 6 combined cells improve. Tamil money with
the seeded Sarvam fallback is now 85.1% (Sarvam alone 80.4%, hand regex 89.3%).
