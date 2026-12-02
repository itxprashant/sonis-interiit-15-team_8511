# Goal run plan: naturalness and pauses of the spoken reply

Written 24 Nov 2026 (planning session, Fable); decisions D1-D8 answered 27 Nov (section 10). Executor: an Opus goal
session, 24 h box. Nothing in this file has been run.
Read with: `docs/research/prosody_handoff.md` and `eval/experiments/prosody_research/README.md` on
`origin/research/part3-audio-prosody` (tip `e9fcc7b`, 23 Nov). This plan starts where that study stops.

## 1. Why this matters for the score

- Part 3, mixed-language reading (2 pts): a reply passes only if a native listener answers yes to all of Right language,
  Same person, **Natural**. The PS defines the no: "unnatural pauses at changes of language, stress in the wrong place, or a
  flat, robotic reading". It is an absolute yes/no per reply, 25 replies per pair, in the voice of one pooled Part 2 speaker
  we do not know in advance.
- Part 3, facts and names (3 pts): the listener writes what they heard. A word the voice drops is a lost fact, so pace is
  worth points twice.
- "Your contribution must be learned", and time to first audio counts under novelty. The PS allows fine-tuning the speech
  model; the baseline is then the voice checkpoint from before Part 3 training.

## 2. What already exists (do not redo)

### 2.1 Member C's study (`eval/experiments/prosody_research/`, `frontend/handoff/`; 151 runs, 57,262 clips, 26.7 GPU-h)

Cause, shown: OmniVoice fixes the reply's length before it generates, from character weights times the prompt's seconds per
unit (`omnivoice/utils/duration.py`: Latin 1.0, Indic 1.8, punctuation 0.5, space 0.2). A fast prompt (the Part 2 speaker's)
gets too few frames: commas get no pause and words inside long numbers are dropped. A slow prompt gets up to twice the
frames and the model fills them with the prompt's own pauses (up to 6 unmarked pauses in a short reply, pauses inside numbers).

| Line | Status by its own written rules |
|---|---|
| Phrase plan (one call per phrase, cut at source marks only, fixed silences 0.30 / 0.50 s) | **Confirmed twice, Part 2 speaker.** Facts heard at 15-25 s: Tamil 37 of 39 against 26, then 39 of 39 against 30 on the second fresh set; Hindi 114 of 114 on the longer messages against 101, then 50 of 51 against 37. Marks with a pause 0.93 against 0.48 (Tamil). Costs 2-4x generation time and a pitch restart at each join (+1.0 to 1.4 st). Not a remedy for slow voices |
| Sentence architecture `S4X42p` (one call per sentence, text push 4 / prompt push 2) | Confirmed for Hindi (first audio about 1 s). Tamil held on 1 of 5 unread sets |
| Slow prompts: `HtW331` (prompt's pauses cut to 0.1 s + held silences + pushes 3/3/1) | Confirmed twice (Tamil 3/3 voices, Hindi 3/3 then 2/3). On the two newest sets it loses spelled codes (13-16 of 18 against 16-18); the twelfth line (`served_*_v1`, declared 23 Nov) is open |
| Ceilings, softer prompt cut, keep-codes rule, in-place repair, left context, first call capped, sampler steps / schedule / order, layer-split guidance, anchored guidance, carried phrase, middle room | Tried; not carried or not replicated. Do not repeat |
| Learned pause predictor (logistic, hand features, IndicTTS read speech, 4 speakers) | Dropped: "pause at the comma" already 0.95 in Hindi; the data has no code-switching. That result covers marked Hindi boundaries only: Tamil, unmarked boundaries, language switches and pause length were never tested. Reopened as Track P (section 6) |
| Tools | silence detector, admitted MMS forced alignment, facts-heard judge (two recognisers), ECAPA to enrollment, pitch at joins, paired bootstrap, blinded A/B pack builder, streaming check, fresh reply sets `cases_*_v1..v15` |

Left open by the study: **zero listener ratings** (42 blinded packs and 2 code sheets sit unrated); **no model weight
changed and no learned component**; nothing is a default or wired into Part 2 serving; no automatic choice of arrangement
for an unknown voice; no native reference for pauses at a language switch; no measure of flatness or stress; no editing of
the finished waveform; text marks, the `language=` argument and `speed=` never varied.

### 2.2 Other team assets (all on the cluster under `workdir/`, read-only except `member_a/`)

| Asset | Where | State |
|---|---|---|
| Naturalness score pilot (ridge head on frozen MMS features, SpeechArenaBench labels) | `naturalness_judge/` | Within-system Spearman about 0.2; pooled bar not met. Absolute ratings by an audio LLM (Gemma-4-e4b, and one closed model for comparison) agreed with humans at 0.1-0.2, worse than the head |
| Part 4 evaluator | `member_d/judge/`, `member_d/morph/`, `member_d/pairs/` | Naturalness Spearman hi +0.29, ta +0.46; pairwise no better than system identity. IndicMOS and Audiobox showed no relation to arena labels. `morph/` injects skip / insert / repeat / stall defects: reuse it |
| OmniVoice LoRA pipeline (upstream data layout, Higgs v2 token extraction, eval with UTMOSv2) | `t1_omnivoice_lora/` | Works end to end. Its cross-lingual pilot replaced the voice (ECAPA 0.39); the scaffold is reusable |
| Models | `models/` | utmosv2, audiobox-aesthetics, indicmos, wavlm-large, mms-1b-all, qwen2.5-omni-7b, qwen3-omni-30b-a3b-captioner, gemma-4-e4b-it, whisper-large-v3, indic-conformer, higgs-audio-v2-tokenizer, omnivoice, seed-vc |
| Native speech | `data/` | indictts hi/ta/en, indicvoices (99.6 GB), indicvoices_r hi/ta, rasa hi/ta, mucs2021 (Hindi-English code-switched), libritts_r |
| Vaani (the Part 2 speaker pool) | `R/data/vaani` (`docs/cluster/cluster_reference.md`), CC-BY-4.0 | Spontaneous image descriptions, noisy. Its transcripts carry annotator `<pause>` tags, filler and noise tags, and `{English spelling}` after English words: natively labelled code-switch boundaries, which no read corpus has |
| Human-rated TTS | `data/speecharenabench` hi/ta (pairwise + 6 axes, includes code-mixing), `data/mango` (MUSHRA hi/ta/en) | One rater per clip in the arena set |

### 2.3 Outside work that changes the plan (read 24 Nov 2026)

- **Pause and duration tokens have been fine-tuned into OmniVoice already.** A community checkpoint
  (`multimodalart/omnivoice-word-control`, CC-BY-NC like the base) adds 116 control tokens, among them `<|bnd_0|>` to
  `<|bnd_4|>` (pause after a word: none, <=0.05 s, <=0.18 s, <=0.4 s, >0.4 s) and `<|dur_0..63|>` (word length in 40 ms
  steps). All weights trained, 40k steps, 2,138 h of English, about 6 h on one A100-40GB, loss on audio only. Its card warns
  that the length is still fixed before generation, so the tokens move time around inside it. English only; Indic untested.
  Labels follow WordVoice (arXiv 2607.06461): two forced aligners must agree, only the best-agreeing 8% of utterances kept.
- MAGIC-TTS (arXiv 2604.21164) does the same for a flow-matching model with numeric per-token duration and pause.
- Upstream OmniVoice ships `examples/run_finetune.sh` and `run_finetune_lora.sh` (5,000 steps, lr 5e-5 from the released
  checkpoint). The maintainers say fine-tuning can cost base abilities; their advice is a smaller rate or fewer steps.
- EmergentTTS-Eval (NeurIPS 2025) scores pausing and stress with an audio LLM as a **pairwise** judge against a reference
  system. TTSDS2 scores prosody as a distance between distributions (pitch, speaking rate) and holds Spearman > 0.5 across
  14 languages. One public Hinglish project reports that UTMOS-type predictors rank Hindi systems in the wrong order.
- Reward tuning with a recogniser or MOS predictor (DiffRO) exists for autoregressive codec models only.

## 3. The four questions the goal run answers

1. **Score:** which automatic measures can be trusted to say "this reply has an unnatural pause / is flat / is rushed", and
   how is that shown without native listeners?
2. **Audio layer, no training:** does editing the finished waveform, or choosing the arrangement automatically, fix what
   the study could only fix with 2-4x generation time or per-voice tuning?
3. **Pause predictor:** can a learned, language-aware model of where and how long native speakers pause replace "pause iff
   mark" and the fixed 0.30 / 0.50 s silences, at least without loss, and decide the boundaries the rule cannot?
4. **Learned, weights untouched:** does a trained length model beat the character rule and the study's fixed floors?
5. **Special tokens:** do pause tokens transfer to Hindi, Tamil and mixed text, and does a fine-tune with them keep the voice?

Definition of done: an answer to each by a rule written before its audio, one recommended delivery path behind a flag that
picks itself from the prompt, a listening pack in the PS's own yes/no form ready for native listeners, and a report.

## 4. Track E: scoring naturalness and pauses

**E1. Defect bench (do first; every other metric is admitted on it).** We have no listeners, so the ground truth is built:
take clean clips (native reads from IndicVoices-R / Rasa / IndicTTS and the study's best-arm clips) and inject one defect at
a known place and size. A metric is trusted for a defect only if it ranks the clean clip above its damaged twin.
- Defects, three doses each: a pause inserted at an unmarked language switch (150 / 300 / 600 ms, filled with the clip's
  own room tone, never digital zeros); a pause inside a number or code; the pause at a comma removed; the first third of the
  words time-compressed by 10 / 20 / 30% (the "rushed start" the study measured); pitch range flattened to 60 / 40 / 20%
  (WORLD resynthesis); a pitch and level step at a join (+1 / 2 / 3 st, 1 / 2 / 3 dB). Member D's `morph/` ops stay as they are.
- Null edits (must not move a metric): codec round trip, +-1 dB, 3% uniform stretch, WORLD resynthesis with nothing changed.
- Admission, per metric and defect family, on speakers not used for any fitting: paired AUC >= 0.75 at the middle dose,
  score drop monotone in dose, null-edit AUC inside 0.5 +- 0.1. Written into the README before any metric is run.

**E2. Rubric card (measured, not learned).** One row per reply, three columns that match the PS wording, each a z-score
against native speech:
- *Pause at a change of language:* rate of pauses >= 150 ms at unmarked switch boundaries minus the rate at unmarked
  same-language boundaries. `measure.py` already classes boundaries (`switch`, `plain`, `inside_group`); what is missing is
  the native value. Get it from code-mixed natural speech: `mucs2021` (Hindi-English) and the code-mixed utterances of
  `indicvoices` (Tamil, Hindi), aligned with the admitted aligner through `natural.py extract`.
- *Flat, robotic:* pitch span (p95 - p5, semitones) and energy span per phrase; rhythm variability of syllable lengths
  (nPVI, the standard phonetics index: machine-even syllables score low).
- *Pace:* syllables per second without pauses, per third of the reply (the rushed-start index), against native 5.3 syll/s.
- Stress (stretch, exploratory only): for English words with dictionary stress, is the stressed syllable the longest /
  loudest? Needs character-level alignment; report coverage before trusting it.
Each column goes through E1 like any other metric.

**E3. Pause surprisal (uses Track P's model).** Score of a clip = mean log-probability, under the P model, of the pauses it
actually has (pauses read with the admitted aligner). High surprisal at a switch is the rubric's "unnatural pause" as a
number. Admit on E1 like any metric, on speakers the P model never saw. The bench's clean clips must not come from P's
fine-tuning set, or the metric scores its own training data.

**E4. Learned judges through E1** (cheap, existing weights; prior is low, cap at 3 GPU-h): UTMOSv2, Audiobox-Aesthetics,
IndicMOS, the ridge head, the Part 4 judge, TTSDS2's prosody factor (set-level), and an audio LLM as a **pairwise** judge
(`qwen2.5-omni-7b`, `gemma-4-e4b-it`: same text, two clips, "which has an unnatural pause", both orders). Absolute ratings by
Gemma already failed for the team; pairwise on same-text twins is a different and untested question. Optional: a linear
defect head on frozen WavLM features trained on bench-train, tested on unseen speakers and unseen doses.

**E5. Listening pack in the PS's form.** Every pack this run builds is **one self-contained HTML file per language**
(audio embedded as base64, no server, no folder; answers kept in the page and exported as a JSON download; text hidden
until the heard fact is typed, as in `pack.py`). The key stays in a separate private JSON. Member A scores on request
(D4), so packs are built as soon as their clips exist, not batched to the end. The existing packs are blinded A/B. The score is absolute, so build one pack per
language of single clips with the PS's three yes/no questions plus a reason tick (pause at language change / wrong stress /
flat / too fast / word missing). 40 clips, under 20 minutes: current handoff, the study's best confirmed arrangement and
this run's best, on the same unread replies, fast and slow voice. `pack.py` is the base. After ratings arrive, check every
admitted metric against them (this is the only human validation; say so in the report).

## 5. Track A: audio layer and delivery, no training

**A1. One debug-queue probe of things never varied** (60 replies per language, Part 2 speaker and one slow voice, the study's
measures): the mark itself (`,` against `;`, `...`, ` - `, a doubled comma, danda in Hindi; the listener never sees the
text); `language=` None / hi / ta / en on mixed text; `speed=`; and, at the switches where Tamil adds a pause, the English
word in Tamil letters (report pronunciation of the English word beside it: "Right language" is the other half of the mark).

**Under D3 (safer assumption), A2 and A3 are research-only:** a waveform edit after generation and a
check-then-regenerate chain both count as forbidden, so neither goes into the recommended path. Run them only as
measurements, after everything that can ship, and say in the report that the rule bars them. The phrase plan (one call
per phrase, fixed silences, no choice between generations) is not covered by that reading and stays shippable; the report
states this reading in one line so the team can overrule it.

**A2. Retimer: edit the pauses of the finished waveform.** Never tried in the study. Inside a phrase of the plan every
silence over 150 ms is unmarked by construction (spelled codes excepted: keep group pauses up to the native p95), so no
aligner is needed at run time: cut each such silence to 60-80 ms with a crossfade, stretch or insert room tone at marks to
the plan's 0.30 / 0.50 s, and optionally slow a fast voice by a uniform 8-12% (WSOLA). Note the package already does a crude
version (`postprocess_output`: `remove_silence(mid_sil=500)`), so check what Part 2 serving passes. First test costs no GPU:
apply it to the stored slow-voice clips of the current handoff (`raw/` waveforms, sets v10-v14) and compare with `HtW331` on
the same replies. Rule: unmarked pauses per reply no higher than `HtW331`; facts heard not lower than the untouched clip
(paired lower bound >= -1 of 50); no click at an edit (spectral flux at edits under the clip's own 99th percentile); no
admitted E-metric worse. A token-grid variant (drop silent frames read from codebook layer 0 before decoding) is a stretch.

**A3. Escalation ladder instead of reseeding.** Part 2 already runs an automatic check-and-reseed chain; the study showed
reseeding does not bring dropped words back but a different arrangement does. Ladder: one call -> check facts with the
recogniser -> on a miss, the phrase plan for that reply only. Simulate it first from stored runs (same replies, arms A and
Pj exist): share of replies escalated, facts, mean generation time and first audio against "always plan".

**A4. Router.** The pooled speaker is unknown at freeze, so the system must choose by itself: measure the prompt (seconds
per unit weight, own pause share, articulation rate) and pick fast path or slow path. Fit the threshold on the study's
development voices, test on its held-out voices and on new ones (Rasa and IndicVoices-R speakers as prompts, at least 6 per
language, since four prompts are too few to trust a threshold). Wire it into `frontend/handoff/delivery.py` behind a flag.

## 6. Track P: learned pause predictor

One small model predicts, for every word boundary of a reply, whether a native speaker pauses there and for how long. It is
the run's main learned component in the text-to-speech path: the PS asks for a learned contribution, and a model that is
only as good as the rule but learned from native speech, conditioned on language, and able to decide where the text has no
mark is still that contribution. "As good" is shown, not assumed (P5, P6).

**P1. Model.** Input per boundary: frozen MuRIL states of the tagger for the words on both sides, the mark (none, comma,
full stop, other), switch flag, language of each side, a language embedding for the reply's pair (hi-en, ta-en), words and
syllables since the last mark, protected-group flag (number, code, name). Output: a pause bin (the five `bnd` levels:
none, <=0.05, <=0.18, <=0.4, >0.4 s) and a pause length in seconds for the non-zero bins. A small MLP or 1-2 layer
transformer over the boundary sequence; trains on CPU or minutes of GPU. Seed 4 through `shared.rng.rng_for`.

**P2. Labels.** Word boundaries and silences from forced alignment of native speech with the admitted MMS aligner plus a
second aligner; a label is kept only where both agree on the pause bin (the WordVoice rule). Vaani's `<pause>` tags are a
second source: report how often they agree with the aligners before using them. Switch boundaries in Vaani come from its
`{English spelling}` marks; in MUCS from script change.

**P3. Data in two stages.**
- *Pretraining (broad):* Vaani hi/ta after the filter below, IndicVoices hi/ta, MUCS (Hindi-English), Rasa, IndicTTS,
  IndicVoices-R; hundreds of speakers. Where a pause falls survives imperfect audio once two aligners agree.
- *Fine-tuning ("good" speech):* Rasa (expressive read), IndicTTS, and the Vaani clips that pass the filter best. Target
  size and the cut are set in the README before any label is read.
- *Quality filter, written before use:* SNR or DNSMOS above a floor; no filler, repetition, false start or noise tag inside
  the utterance (Vaani's own tags); articulation rate inside the native band; pitch span above a floor (no flat reads);
  transcript matches a recogniser (CER cap). Hesitation pauses are what spontaneous speech adds and read text never wants,
  so an utterance with a filler-adjacent pause is dropped, not relabelled.
- *Filter check:* on SpeechArenaBench and MANGO native or TTS clips with ratings, clips with high naturalness ratings must
  pass the filter more often than low-rated ones; if not, the filter measures taste and is rewritten before fine-tuning.
  A listener spot-check of 50 filter-passed Vaani clips per language is D8.
- *Circularity guard:* the filter uses signal and disfluency features only, never E2's card columns, since the card later
  scores P's output.
- Splits by speaker: train / dev / test speakers disjoint; E1's bench and E5's pack use none of P's speakers.

**P4. Uses (one model, four consumers).**
1. Phrase plan: cut points and silence lengths from P in place of "cut at source marks only" and the fixed 0.30 / 0.50 s.
   Protected groups are never cut whatever P says.
2. L2: the break inside a long unmarked run.
3. L3: the `bnd` tags the fine-tuned voice model reads at inference (training tags come from alignment; same five bins).
4. E3: the surprisal metric.

**P5. Intrinsic gate (held-out speakers, per language).** Baselines: "pause iff mark" with the fixed lengths, and the
study's dropped logistic model retrained on the same data. Report bin macro-F1, log-likelihood and pause-length error,
split by boundary type: marked, unmarked, switch, inside protected group. Gate: P not worse than "pause iff mark" on marked
boundaries (paired bootstrap lower bound >= -0.02 F1) and better on at least one of unmarked or switch boundaries. Also
report fine-tuned against pretrained-only, so the "good speech" stage is shown to matter or reported as a tie.

**P6. Extrinsic gate (non-inferiority, margins declared first).** Same arrangement and voices, only the pause source
changed (rule against P), on unread replies, Part 2 speaker and held-out slow voices: facts heard paired lower bound
>= -1 of 50; unmarked pauses per reply not up; marks with a pause not down; generation time and first audio reported.
Before the audio, compute from the study's stored variance how many replies this margin needs, and use that many.
A pass means P replaces the rule in the recommended path; a tie with the gate met still counts as non-inferior.

**P7. Disagreement pack.** The replies where P and the rule place pauses differently, both versions, added to E5 as a
blinded A/B slice ("which has the more natural pauses"). This is where the claim lives; listeners hear only that slice,
so it is cheap. The share of boundaries where they disagree is reported per language and boundary type.

## 7. Track L: learned components

**L1. Length model in place of the character rule (weights untouched; `generate(duration=...)` takes the answer).**
The study's floors are fixed rates; its own next-actions list asks for a per-phrase model. Two targets, both from data that
already exists:
- *Sufficient frames:* the 57k stored clips record, per phrase, the frames given and whether each fact was heard. Fit
  P(all facts heard | frames per unit, content class from the tagger, prompt rate, language). The length is the smallest
  one with P >= 0.95. This is where spelled codes and long numbers get their time, which no native corpus contains.
- *Natural frames:* seconds per phrase in native speech (E2's aligned corpora) as a function of syllables, script mix,
  marks, normalised by the speaker's own articulation rate.
Use max(sufficient, natural at the prompt's articulation rate with pauses excluded). Rule on unread replies, Part 2 speaker
and held-out slow voices, same arrangement with only the length source changed: facts heard not lower than the fixed-floor
arm (paired lower bound >= 0) and a gain in at least one of codes exact, unmarked pauses, total frames. A tie is reported as
a tie and not promoted. Expectation: helps fast voices and codes; does not cure slow voices alone (the study's ceilings show
the model copies the prompt's pauses whatever length it is given).

**L2. Breaks where the text has no mark.** 28-30% of dev-R and validation replies have a run of 12 or more words with no
mark, 10-12% a run of 16 or more (counted 24 Nov on raw text; spoken forms are longer). The plan cannot cut there. Use Track P's
model to place one minor break in such runs, never inside a protected group, and feed it to the sidecar as a `minor`
boundary. Rule: on unread replies with a long run, facts heard up (paired) with unmarked-pause count not up; else drop.

**L3. Pause tokens (the special-token question).** Yes, it can be trained; the open points are Indic transfer and the voice.
- *No third-party checkpoint (D2).* The community `omnivoice-word-control` model is not downloaded or run; it is cited
  only as evidence that pause tokens can be trained into OmniVoice. Every voice-side experiment uses the exact OmniVoice
  checkpoint Part 2 serves (same file, hash recorded in the README at S0).
- *Additive only (D1).* The fine-tune is a **separate LoRA adapter plus new token embeddings**, loaded on top of Part 2's
  base. Never merged into the base weights, never written over or retrained on top of any adapter Part 2 already has; if
  Part 2 serves with an adapter, ours stacks beside it (or the run reports that stacking is not supported and stops L3).
  Removal test before any evaluation: with our adapter unloaded (flag off), output is bit-identical to Part 2's served
  output for the same seed on 20 replies; with it loaded and no tags in the text, parity as in the rule below. Adapter and
  embeddings live in `workdir/member_a/prosody_goal/`, nowhere in Part 2's folders.
- *Pilot first, 1 GPU-h:* 500 steps on a 5 h slice, then the token-effect check (pause rate at `bnd_3/4` minus at `bnd_0`
  >= 0.5 per language on 30 replies each) before the full run. No effect at 500 steps: report and stop L3.
- *Our fine-tune (D1: LoRA adapter only):* five tokens only (`bnd_0..4`, the same bins as Track P); every word boundary tagged, `bnd_0` included, so
  that "no pause here" is written down (the hypothesis for slow voices: the prompt's transcript is tagged too, its pauses
  are then explained by text, and an untagged boundary stops inheriting them). Data: 60 h to start (Hindi and Tamil from
  IndicVoices-R and Rasa, English from LibriTTS-R, code-mixed from MUCS and IndicVoices), hundreds of speakers, labels kept
  only where two aligners agree. Upstream layout unchanged (prompt = start of the same utterance), LoRA r16-64 plus the new
  embeddings, 5k steps at 5e-5, 15% of utterances untagged, on the `t1_omnivoice_lora` scaffold. At inference Track P writes the tags; tokens place the pause;
  L1 sizes the canvas with the pause budget added. Rule: untagged parity (facts heard and ECAPA to enrollment inside the paired interval against Part 2's base; ECAPA paired lower bound
  >= -0.03, no clip under 0.5: the study's F3); marks with a pause >= 0.90 in one call; slow voices: unmarked pauses per
  reply at least halved against the current handoff with facts not lower; first audio = one call.
- *Stretch:* add `dur` tokens for spelled codes only, trained on plan-generated, recogniser-checked clips of code-heavy
  text (open-model data: OmniVoice audio, Gemma text), since native corpora have no codes.

**R1. Reading choice by speakability (renderer owner's call, D6).** Among readings Appendix B accepts ("double two" against
"two two", digit grouping of long IDs), pick by fact survival across voices. The study found only doubled pairs fragile.

## 8. Order, gates, budget

| Stage | Work | GPU-h (cap) | Gate to continue |
|---|---|---|---|
| S0 | Branch `research/prosody-goal` from the study's tip (D7); README with every rule above; fresh unread reply sets of its own (never `cases_*_v15`, reserved); confirm Part 2 serving settings, checkpoint hash and any adapters it loads; STATE.md; convert existing unrated packs (below) to self-contained HTML; submit P's alignment jobs | 0 | README committed before any audio |
| S1 | E1 bench, E2 card, native switch-pause reference, E4 judges | 5 | At least the pause columns admitted; else later stages use the study's measures only |
| S2 | A1 probe, A2 retimer on stored clips, A3 simulation, A4 threshold | 3 | none (independent) |
| S3 | Track P: alignment of the corpora, quality filter and its check, pretrain, fine-tune, P5 intrinsic gate (submit alignment jobs at S0) | 5 | P5 passed, else P stays a metric (E3) only |
| S3b | P6 extrinsic audio, L2, L1 length model, their validation audio | 5 | P6, L1 or L2 passes its rule |
| S4 | L3: removal test, 500-step pilot, then the LoRA token fine-tune and its evaluation | 10 | removal test bit-identical; pilot token effect |
| S5 | One confirmation on unread replies and held-out voices of the two best full paths against the current handoff and the study's best; E5 pack built; report, LOGBOOK, `wrong_cases.md` | 6 | n/a |

**Time box (D5): 24 hours of wall clock from the start of S0**, GPU cap 34 GPU-h inside it (the study used 26.7). S1 and
S2 run in parallel; S3's alignment jobs are queued at S0 because they only wait. E3 needs P's model, so it is admitted at
the end of S3, not in S1. 24 hours will not fit every stage, so work is taken in this order and the tail is cut first:
1. S0, then Track P to its P5 gate, with E1 / E2 in parallel (the bench is P's admission test).
2. P6 extrinsic gate, the P7 disagreement pack and the E5 pack (both HTML).
3. L3 removal test, pilot, fine-tune.
4. A1 probe, A4 router.
5. L1, L2.
6. A2, A3 (research-only under D3), R1.
**Report at the end, whatever is finished:** at hour 22 at the latest, stop starting new work, let running jobs finish or
mark them unfinished, and write `docs/reports/prosody_goal.md`: what passed, failed, was tied or never ran, GPU-hours
including failures, and the exact next command for each unfinished stage. **Resumable:** every stage writes its outputs
and a done-marker before STATE.md moves on; a new session resumes from STATE.md (the SessionStart hook prints it) and
skips stages already marked done; pulled results are never recomputed. A second 24 h block needs Member A's go-ahead.
Every arm reports generation time and time to first audio (PS efficiency). All GPU-hours go in the report, failed runs too.

## 9. Rules for the executor

- Code and README in `eval/experiments/prosody_goal/`; anything promoted goes to `frontend/handoff/`. The cluster folder
  `workdir/member_a/prosody_goal/`, runs `pgoal_*`. Read the study's 108 GB folder, never write to it or touch its jobs.
- Every comparison is declared before its audio, judged on replies no rule was tuned on, with the study's paired bootstrap.
  Reuse its criteria files (`confirm.py`, `grid_confirm.py`, `grid_slow.py`) so numbers stay comparable.
- No reply from `eval/data/clean` test is read. Replies come from dev-R tune, the study's sets, or fresh Gemma-written ones.
- No naturalness claim from any automatic number. Admitted metrics are "measured effects"; the claim waits for listeners.
- Fine-tuning data: public corpora whose licence permits research, each in the data manifest (check `data/INVENTORY.md`);
  synthetic audio only from open models. Nothing is uploaded anywhere; checkpoints are downloaded, never pushed.
- Roles. **Opus is the orchestrator**: it holds the plan, writes the README rules, decides gates, launches and reads every
  job, and owns every claim in the report. It delegates:
  - **Fable subagent** for deep thinking, called when the work needs it, not on a schedule: designing a pipeline before it
    is written (Track P's data and filter, the E1 bench, the L3 fine-tune recipe), working through a result that does not
    fit, and as a **critic** that reviews code or rules without seeing Opus's conclusion (give it the code and the rule,
    not the expected answer). Required at least: attack the README's rules before S1, review P's filter and splits before
    fine-tuning, review the training and evaluation code of P and L3 before their GPU jobs, read the S5 failures.
  - **Sonnet subagents** for straightforward work with a clear spec: bench defect operators, measures, job scripts, data
    manifests, plots, file moves. Opus reviews their diffs before anything runs on the GPU.
  - Neither re-delegates. Fan-out of more than about 5 agents at once: ask first.
- **State file (survives context compaction).** `eval/experiments/prosody_goal/STATE.md`, created at S0 and rewritten
  (not appended) after every gate, job submission, job result and decision. At most about 150 lines: current stage and
  next action; every cluster job (id, run name, what it tests, submitted / running / done / failed); results so far, one
  line each with the path to the numbers; rules already declared in the README (by name, not copied); decisions taken and
  their reason; subagents running and what they were asked; GPU-hours used against the cap. Detail goes in the README,
  LOGBOOK and results files; STATE.md points to them. After a compaction or resume a local SessionStart hook prints
  STATE.md and tells the session to re-read this plan and the README first. STATE.md wins over the compaction summary,
  and every job it lists as running is checked with `jobstatus` before anything new is submitted.
- The cluster login for this run: `ssh user@login.example.org`. That switch is a **local, uncommitted** edit in
  `docs/cluster/cluster.md`, `docs/cluster/cluster_reference.md`, `shared/jobs/sync.sh`, `eval/jobs/run.sh` and
  `frontend/experiments/frontend_train_e2e/cluster_sync.sh`. Never stage those changes: add files by name, never
  `git add -A` or `git commit -a`. The sandbox paths under `/path/to/workdir/member_a/` do not change.

## 10. Decisions (answered by Member A, 27 Nov 2026)

| # | Decision | Answer and what it changes |
|---|---|---|
| D1 | Voice weights | **LoRA adapter only**, on Part 2's unchanged base; existing adapters untouched; additive and removable at any time. L3 has a removal test (flag off = bit-identical output) |
| D2 | Third-party checkpoint | **No.** Use the model Part 2 serves. The L3 smoke on `omnivoice-word-control` is dropped; a 500-step pilot of our own adapter replaces it |
| D3 | Waveform edit / regenerate chain | **Take the safer assumption:** both count as forbidden. A2 and A3 are research-only measurements, never in the recommended path. The phrase plan stays shippable (one line in the report says so). Part 2's reseed chain has the same exposure: tell Part 2's owner, do not change it from here |
| D4 | Listeners | **Member A scores, whenever asked.** Every pack is a self-contained HTML file; build each as soon as its clips exist and list it in STATE.md under "waiting for scores" |
| D5 | Time and cap | **24 h wall clock**, 34 GPU-h cap, report at the end, resumable (section 8) |
| D6 | Reading policy | Not answered: measure in R1 if time allows (last in the order), decide after |
| D7 | Member C's branches | He has finished: `research/part3-audio-prosody` (this study, tip `e9fcc7b`) and `research/part3-voice-written-form` (tip `e884002`, written form learned from the voice; neither is merged into `main`). Nobody continues his lines, so this run owns everything in sections 4-7 **and** the study's open twelfth line (slow-voice codes, `served_*_v1`). Branch from the audio-prosody tip; read the written-form branch's LOGBOOK and its packs, do not merge it |
| D8 | "Good speech" filter check | **Language-specific self-contained HTML** packs (50 filter-passed Vaani clips per language, keep / drop per clip with a reason tick), scored by Member A on request. If not scored by the time P fine-tunes, fine-tune on Rasa + IndicTTS only and report Vaani-in-fine-tune as untested |

**Unrated packs that exist now** (convert to self-contained HTML at S0, one file per pack, and list them in STATE.md):
the study's 42 blinded A/B packs and 2 code sheets (`pack.py` output: `index.html` plus an `audio/` folder, private keys
apart), and the written-form branch's 4 packs `outputs/written_form/packs/{e1,c1}_{hi-en,ta-en}` (25 replies each).
Their exact cluster paths are in each branch's README / LOGBOOK; they were not listed from this planning session.

The table below is the original question list, kept for the record.

| # | Decision | Recommendation (24 Nov) |
|---|---|---|
| D1 | May Part 3 change the voice model's weights (pause-token adapter)? Part 2's frozen checkpoint stays the baseline, but Part 2's owner must agree | Yes for a research arm; ship only if untagged parity holds |
| D2 | May we download and test a third-party OmniVoice fine-tune (CC-BY-NC, English)? | Yes for the 1 GPU-h smoke; using it in the system is a second decision |
| D3 | Ask the organisers (their Discord only): is a frozen automatic waveform edit, or an automatic check-then-regenerate chain, inside "do not edit outputs, do not choose between several generations"? Part 2's reseed chain raises the same question | Ask before S5; A2 and A3 depend on it |
| D4 | Who listens (3 or more native listeners per language) and when | The single highest-value step; 20 minutes each on the E5 pack |
| D5 | Freeze date, GPU cap, how long the goal session may run | 34 GPU-h, two and a half working days |
| D6 | Reading-policy changes ("double two", grouping) | Measure in R1, decide after |
| D7 | Is Member C continuing lines 12+? Merge his branch first or branch from its tip? | Branch from his tip; he keeps the slow-voice code line, this run takes everything in sections 4-7 |
| D8 | Who checks the "good speech" filter by ear (50 filter-passed Vaani clips per language, about 10 minutes each) before P's fine-tune | One native listener per language; if none by S3, fine-tune on Rasa + IndicTTS only and report Vaani-in-fine-tune as untested |

## 11. Open problems carried from the tagger v5 sprint

Source: `origin/tagger-v5-sprint:docs/reports/tagger_v5_sprint.md` section 8 (18-19 Nov 2026). That branch is not merged:
its wrong cases WC-S6, S8, S11, S12 and the `eval/jobs/run.sh judge` job are not on `main` yet. These are text-side
problems, outside Tracks E, A, P and L; they are listed here because they cost the same Part 3 facts points (3 pts) as a
dropped word, and the speech never recovers a fact the text read wrongly. Not in this run's GPU cap; owner to be named.

What did not pay off there (do not repeat): a two-level (family + leaf) tag head and range-as-composition (ends + JOIN)
scored like a flat 16-tag CRF (3 seeds each); more than about 10k aligned rows, 30k steps, and down-weighting tokens Gemma
was unsure of did not help. The tagger causes 7 of 103 end-to-end fact misses on validation; it is no longer the bottleneck.

| # | Open problem | Evidence (validation) | Next step |
|---|---|---|---|
| T1 | Renderer misses on gold tags, then gaps in the accepted-readings lists | 83 of 103 end-to-end fact misses and 155 of 209 "others" misses happen on gold tags. Open cases WC-S6 (Roman numerals in hyphen / "No." forms), WC-S8 (verse ranges, `x` inside MONEY), WC-S11 (trailing star, leading-zero clock, glued unit, apostrophe year, Romanised `do`), WC-S12 (head word + number, dot-grouped amounts, range before a closing quote) | Fix in the renderer with a golden test per fix. Where the reading is right but not listed (e.g. a Tamil date before தேதியில read year-first so தேதி is said once), add the form to `patches.jsonl` with a reviewer, or score with judge v2 |
| T2 | Names inside email / UPI handles | Caps names at 90.6 for every tagger (46 of 56 name misses): the gold tags the whole handle EMAIL and the renderer spells it | Renderer change inside the EMAIL reader: read the name part of a handle as a name. Not a tagger change. Pairs with R1: a spelled handle is also the slowest thing the voice has to say |
| T3 | Judge v2 as the second metric in every run | Agrees with a hand reading 94.9% of the time, against 87.9% for strict match (v1: 85.5%) | Merge `eval/jobs/run.sh judge`; run PHONE and PLAIN prompts first |
| T4 | Tagger | Only if a new language or domain needs it | Fixed recipe: a few thousand rows labelled with the prompt matching the eval definitions (v5a), plus Gemma synthetic rows with confusers for rare classes. Do not tune the scheme further |

## 12. Sources

OmniVoice paper arXiv 2604.00688 and repo `k2-fsa/OmniVoice` (README, `examples/`, issue 251); model card
`multimodalart/omnivoice-word-control`; WordVoice arXiv 2607.06461; MAGIC-TTS arXiv 2604.21164; EmergentTTS-Eval arXiv
2505.23009; TTSDS2 arXiv 2506.19441; DiffRO arXiv 2507.05911; Rethinking MUSHRA / MANGO arXiv 2411.12719; BERT phrase-break
prediction trained on forced-alignment pause labels (Vadapalli, English); ProsodyFM (AAAI 2025).
