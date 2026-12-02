# prosody_goal

Goal run on the naturalness and pauses of the spoken reply. Plan: `docs/plans/prosody_goal_run.md` (decisions D1-D8 in
its section 10). Branch `research/prosody-goal`, from `e9fcc7b` (tip of `research/part3-audio-prosody`). Live state:
`STATE.md`. Runs: `docs/LOGBOOK.md`. The cluster folder `workdir/member_a/prosody_goal/`, run names `pgoal_*`.

**Every rule in this file was written before any audio of this run existed** (commit of this file = the declaration).
A rule added later carries its own "declared" line with the date and what had and had not been read at that time.
Nothing here estimates an official score. No naturalness claim is made from an automatic number: an admitted metric is
a *measured effect*; the claim waits for listeners (D4: Member A scores the packs).

## Questions

1. **Score (Track E):** which automatic measures say "unnatural pause / flat / rushed", shown on a defect bench.
2. **Audio layer, no training (Track A):** the never-varied text controls, an automatic router; A2/A3 research-only (D3).
3. **Pause predictor (Track P):** a learned, language-aware model of where and how long native speakers pause.
4. **Length model (L1/L2):** a learned length in place of the character rule and the fixed floors.
5. **Pause tokens (L3):** a removable LoRA adapter + five new tokens on Part 2's unchanged base (D1, D2).

## Common protocol (applies to every comparison below)

- **Measures** are the study's, unchanged: silence detector, gap (all silent time between aligned words, Amendment 1),
  pause >= 150 ms, long pause >= 400 ms, boundary classes, admitted MMS aligner (admitted per run as in Amendment 1),
  facts heard by the benchmark judge on Indic-Transcribe-core, codes exact (`code_time.py` reading, corrected letter
  names), speaker similarity = Part 2's ECAPA cosine to the enrollment (`speaker_check.py`, Part 2's environment).
- **Statistics**: unit the reply; paired differences within (reply, voice); repeats averaged within a reply; 95%
  bootstrap over replies, 10,000 resamples, seed 4 (`confirm.py`'s implementation). Three seeds per (reply, voice, arm)
  from the study's seed rule. Transcript counts are over all repeats.
- **F3 (voice kept)**: ECAPA to the enrollment, arm - reference arm, paired lower bound >= -0.03 and no clip under 0.5.
- **Replies.** Tuning and development only on the study's sets `cases_*_v1..v14` (already read). This run's own sets,
  written before any of their audio (`cases_goal.py`):
  `cases_*_v21` + `cases_*_v22` P6 only; `cases_*_v18` (an unmarked run of >= 12 words) L2 only; `cases_*_v19` L1 only;
  `cases_*_v20` L3 only; `cases_*_v17` **sealed**, S5 only (E5's pack is built from S5's clips, not a second use).
  A1, A2, A3, A4 and the twelfth line use the study's sets (v1-v14), never this run's.
  The study's `cases_*_v15` and `cases_*_v16` belong to its twelfth line and are used only by it. No `eval/data/clean`
  test reply is read. (Amended 27 Nov 2026, 16:10, before any audio of this run: our P6 set renamed v16 -> v21 after
  the study's unpushed v16 was recovered from its cluster snapshot.)
- **Voices.** Fast: the Part 2 speaker (`member_k_pvcmix_ta`, `member_k_pvcmix_hi`). Slow, development: the study's
  development `v3_*` prompt. Slow, held-out: the study's three held-out `v3_*` voices. For the router (A4) and any
  rule that needs more voices: native speakers from Rasa / IndicTTS as prompts, >= 6 per language.
- **Reserved speakers**, three disjoint named pools committed (`reserved_speakers.json`) before any alignment job:
  `bench` (E1 native clips, incl. its MUCS speakers), `router` (A4 prompts), `pack` (any native clip in a pack).
  (Amended 27 Nov, before any audio: Rasa and IndicTTS hold only two studio speakers per language and are P's only
  punctuated speech, so the pools are drawn from IndicVoices-R read speakers (router 6, bench 6, pack 4 per language,
  rule in `P_DESIGN.md`) plus all 30 MUCS test-archive speakers in `bench`; the four studio speakers stay in P.)
  None of them is in Track P's train/dev/test, L1's natural-frames fit or L3's fine-tune data.
- **Model**: the exact OmniVoice checkpoint Part 2 serves, hash and adapters recorded in `audit_cluster.md` and in every
  job's `bind.json`. No third-party checkpoint (D2).
- **Cost** reported for every arm: generation time per reply and time to first audio (one A100, one request).
- **Criteria files** are reused so numbers stay comparable: `confirm.py`, `grid_confirm.py`, `grid_slow.py`,
  `layer_pilot.py` (S1-S6, P1-P4, F3, M1, L as defined there).
- A comparison that is not run or not finished is reported as such, never as a pass or a fail.
- **Unplanned pause** (replaces "unmarked pause" in every rule of this run): a pause >= 150 ms at a boundary where the
  text has no mark **and the arm's own plan placed no cut**. Planned cuts are reported apart and judged only by
  listeners (P7 / E5). For two arms with the same plan it equals the study's unmarked pause.
- **Facts heard** is always the share of facts heard (benchmark judge). Non-inferiority = paired lower bound >= -0.02
  (one fact in fifty); superiority = paired lower bound > 0; "not lower" means non-inferiority.
- **Gating is per voice and per language**; a component is used in a language only where it passes there; pooled
  numbers are reported, never gated. Across held-out slow voices "passes" means passes in at least two of three.
- **One use per reply set** (below). No multiplicity correction is applied; every gate is a declared single test and
  the report lists how many gates were run.
- **Underpowered**: before a job is submitted, the replies needed (P6 formula) are computed; if more are needed than
  the set holds, the comparison is labelled "underpowered: reported, not gated" in STATE.md and the LOGBOOK first.

## Track E: scoring

### E1. Defect bench (every metric is admitted here)

Clean clips: native speech of the `bench` pool (Rasa / IndicTTS read, MUCS for D1) and, as a **separate stratum
reported apart** (it holds the very defects under study), the study's best-arm clips (Part 2 speaker and slow voices,
sets v10-v14). At least 100 twins per (family, language) in bench-test. Every metric's "better" direction is declared
in `bench_metrics.json` before the bench is scored.
Split by speaker into bench-fit (any metric that fits anything: thresholds, the optional WavLM head) and bench-test
(every admission number). Each damaged clip has exactly one defect at a known place.

| Family | Edit | Doses (low / mid / high) |
|---|---|---|
| D1 switch pause | silence filled with the clip's own room tone (never digital zeros) inserted at an unmarked language-switch boundary (study clips, MUCS clips) | 150 / 300 / 600 ms |
| D2 pause in a group | the same, inside a number or a spelled code | 150 / 300 / 600 ms |
| D3 comma pause removed | eligible: a comma in the transcript with a measured pause >= 250 ms; the pause cut (10 ms crossfades) | residual 100 / 50 / 30 ms |
| D4 rushed start | the first third of the words time-compressed (WSOLA), rest untouched | 10 / 20 / 30 % |
| D5 flat | pitch range around the clip median scaled (WORLD resynthesis) | to 60 / 40 / 20 % |
| D6 join step | from one mid-clip phrase boundary on: pitch shift and level step | +1 st +1 dB / +2 st +2 dB / +3 st +3 dB |
| D7 morph | Member D's `morph/` skip / insert / repeat / stall, as they are | mapped to three ordinal levels by size; if it has no size, exempt from rule 2 |

Matched processing: the clean twin of every damaged clip goes through the same operator at dose 0 (WORLD analysis and
resynthesis unchanged for D5, WSOLA at 0% for D4, a 0 ms room-tone splice at the same place for D1/D2/D3, the D6 split
with 0 st 0 dB). Null edits (must not move a metric): Opus round trip at 32 kbps; +1 dB and -1 dB; uniform 3% stretch
(WSOLA); WORLD resynthesis with nothing changed. If pyworld is not available offline on the cluster, D5 and the WORLD null
use the same pitch-scaling operator (PSOLA via the tool used, named in the bench README) for both twins.

**Admission rule** per (metric, family), on bench-test speakers only:
1. paired AUC = P(score(clean) better than score(damaged twin)), ties 0.5, at the middle dose >= 0.75;
2. dose: mean paired drop non-decreasing low <= mid <= high and high - low paired lower bound > 0 (continuous
   metrics); for count or thresholded metrics instead AUC >= 0.75 at every dose;
3. every null edit: paired AUC inside [0.40, 0.60];
4. D1 / D2 specificity: the same silence inserted at a comma (not a switch, not a group) gives AUC inside [0.40, 0.60];
   a metric that fails only this is admitted as "pause amount", not as "pause at a switch / in a group".
A metric is admitted for the families where all hold. Reported with bootstrap intervals over clips.
**S1 gate:** if no pause column of E2 (or E3/E4 pause metric) is admitted, later stages use the study's measures only.

### E2. Rubric card (measured, not learned)

Three columns, each a z-score against native speech of the same language (mean and SD over native utterances):
- **Switch pause excess**: share of unmarked switch boundaries with a pause >= 150 ms minus the share at unmarked
  same-language (`plain`) boundaries. Computed **per set** (bootstrap over replies), over replies with >= 2 unmarked
  switches (their count reported). Native value from code-mixed speech: `mucs2021` (hi-en) and the code-mixed
  utterances of `indicvoices`, switches found the same way for both (the tagger's `lang` per word, so Devanagari-written
  English counts), aligned with the admitted aligner. Spontaneous native speech is a reference for the switch column
  only.
- **Flat**: pitch span p95 - p5 in semitones and energy span (dB, p95 - p5 of voiced frames) per phrase, averaged per
  reply. Reference: native read speech (Rasa, IndicTTS). nPVI of per-word syllable-normalised durations: exploratory.
- **Pace**: articulation rate (syllables per second, pauses and edges removed) per third of the reply; the rushed-start
  index = rate(first third) / rate(last two thirds). Reference: native read speech; median 5.3 syll/s beside it.
- **Stress** (exploratory, not admitted): for English words with dictionary stress, is the stressed syllable the longest
  or loudest; coverage reported first.
Each column goes through E1. A column not admitted is reported but never used for a decision.

### E3. Pause surprisal

Score of a clip = mean -log P(observed bin) under Track P's model over its boundaries (bins from the admitted
aligner), with a switch-only variant. Admitted on E1 like any metric, on speakers P never saw, at the end of S3.

### E4. Learned judges (cap 3 GPU-h)

UTMOSv2, Audiobox-Aesthetics, IndicMOS, the team's ridge head, the Part 4 judge, TTSDS2's prosody factor (set-level,
reported only), and pairwise audio LLMs (`qwen2.5-omni-7b`, `gemma-4-e4b-it`; same text, two clips, "which has an
unnatural pause", both orders; a preference counts only when the two orders agree, else a tie). Optional: a linear
defect head on frozen WavLM-large features fit on bench-fit, tested on bench-test speakers and on the dose it never saw
(fit on low + high, test on mid). Same admission rule.

**Amendment E4-1 (27 Nov ~19:30, before any judge has scored a bench wav).** To fit the 3 GPU-h cap: 110 bench clips
per (family, language, stratum) by one seeded hash ranking; Part 4 judge and both pairwise LLMs score only D1, D2 and
the comma control (their nulls on 40 clips); the other judges score every family. Pairwise value: twin 0.5, damaged
1 - twin_pref (twin_pref 1 / 0 / 0.5 when both orders agree / disagree), so the paired AUC is the share of pairs where
the twin is preferred, ties 0.5. The ridge head (trained on Hindi) scores Hindi only. D7 (Member D's morph ops) is not
in the bench this run: wrapper `morph_ops.py` exists, dose levels and scoring are not wired; reported as not run.

**Amendment E4-2 (27 Nov ~21:05, after the E4 smokes, before any full scoring).** In the smokes both pairwise LLMs
answered "B" in both orders (Qwen 9/9 and 9/9; Gemma 8/9 and 8/9), so nearly every pair is a tie under the agreement
rule. To stay inside the 3 GPU-h cap Gemma is dropped from the full run and reported from its smoke only; Qwen runs on
D1, D2 and the comma control. A position-bias-free margin, -(m_ab + m_ba)/2 of the two orders' logit margins, is
written as a report-only extra and never gated.

### E5. Listening packs (D4)

One self-contained HTML file per language (`selfcontained.py`: audio as base64, answers in the page and exported as
JSON, text hidden until the heard fact is typed). The PS's absolute form: single clips, "Right language? / Same
person? / Natural?" yes/no plus reason ticks (pause at a change of language / wrong stress / flat / too fast / word
missing). 40 clips per language, under 20 minutes: current handoff, the study's best confirmed arrangement and this
run's best, on the same unread replies (v17), fast and slow voice. Key in a separate private JSON. After ratings
arrive, every admitted metric is checked against them (the only human validation; the report says so).

## Track A: audio layer and delivery, no training

**A1. Probe of never-varied controls** (exploratory; no gate). 60 replies per language from the study's development
and earlier held-out sets, Part 2 speaker and the slow development voice, one seed: the mark (`,` against `;`, `...`,
` - `, `,,`, `।` in Hindi), `language=` None / hi / ta / en on mixed text, `speed=` 0.9 / 1.0 / 1.1, and at Tamil
switches the English word in Tamil letters (recogniser reading of the English word reported beside it). Reported:
marks with a pause, unmarked pauses, facts heard, articulation rate, F3.

**D3 reading.** A waveform edit after generation (A2) and a check-then-regenerate chain (A3) count as forbidden by
"do not edit outputs / do not choose between several generations". Both run only as measurements, after everything
shippable, and never enter the recommended path. The phrase plan (one call per phrase, fixed silences, no choice
between generations) is not covered by that reading and stays shippable. Part 2's own reseed chain has the same
exposure: reported to Part 2's owner, not changed from here.

**A2. Retimer (research-only).** Inside a phrase, every silence > 150 ms not inside a spelled-code group is cut to
70 ms with a 10 ms crossfade; silence at marks set to the plan's 0.30 / 0.50 s with room tone. First on stored
slow-voice clips (study `raw/`, sets v10-v14) against `HtW331` on the same replies. Rule: unmarked pauses per reply not
above `HtW331` (paired upper bound <= 0); facts heard paired lower bound >= -1 of 50 against the untouched clip;
spectral flux at every edit under the clip's own 99th percentile; no admitted E metric worse (paired). ("Unmarked"
here is the study's measure, since both arms share the plan.)

**A3. Escalation ladder (research-only), simulated from stored runs.** One call -> recogniser fact check -> phrase plan
for that reply only on a miss. Reported: share escalated, facts heard, mean generation time, first audio, against
"always plan". No gate.

**A4. Router.** Features of the prompt: seconds per unit of weight, own pause share, articulation rate. One threshold
on one feature (chosen on development voices: Part 2 speaker, the slow development voice, FLEURS controls) picks
the fast path (the plan, current handoff text) or the slow path (HtW331). Label of a voice = the path with the higher
(facts-heard share - unplanned pauses per reply / 10), slow - fast paired over replies; a label only if the lower bound
> 0 or the upper bound < 0, else "either" (not scored). Rule, on held-out voices (the study's three held-out slow
voices + the `router` pool, >= 6 per language, none used for the threshold): the router is right on all but at most
one labelled voice per language **and** on more voices than the better constant router (always fast / always slow).
Fewer than 3 slow-labelled held-out voices in a language: "not testable" there. Pass = wired into
`frontend/handoff/delivery.py` behind a flag (off by default).
**Amendment A4-1 (27 Nov 2026, before any audio of A4; no router-pool prompt had been built, no A4 label read).** (a) Router prompts: the builder's
"consecutive utterances in one row group" gave 3 of 6 speakers a 15-25 s run per language; it now takes a speaker's clean read utterances from any row group
or file in the hash order, joined with 0.3 s of silence (the study's prompts: enrollment + 0.3 s + clips), stopping at 20 s and never above 25 s; a speaker
whose usable speech is under 15 s keeps what exists when it is >= 10 s (flagged `short`), else has no voice (`a4_voices.py`, `p_manifest.router_prompt`).
(b) Replies: the first 30 fact + control replies of `cases_<lang>_a1.jsonl`, one seed. Voices per language: development 3 (Part 2 speaker, `v3_gu_female_gu_*`,
`fleurs_*`), held out 3 + the registered router voices. Arms: F = the study's carried plan (Hindi Fj, Tamil Pj; text policy `joined`, as P6's R), S =
HtW331 unchanged (`design.slowfix_arms`), with the calibration clips S needs (plain and tightened prompt, per voice). (c) Score of a reply = facts-heard
share - unplanned pauses / 10 (unplanned as in P6: the arm's own planned cuts excluded); a reply with no fact has its facts term 0 in both arms. (d) One
feature per rule, its slow side fixed in advance: seconds per unit of weight and pause share high, articulation rate low. Thresholds are midpoints of
development values (or a constant router); ties: simpler feature (order above), then the widest gap, then the lower threshold. Prompt features are computed
from the wav (duration for the prompt's frames); a run's `bind.json` may replace seconds per weight by the job's own value. (e) A language passes on its
own; the router is wired only in passing languages (`delivery.ROUTER_RULE`, per language, `delivery.select_path`).

## Track P: learned pause predictor

Design, corpora, aligners, filter and splits: `P_DESIGN.md` (reviewed by a critic before fine-tuning).

**P1 model.** Per word boundary: frozen MuRIL states of the tagger (both sides), mark class, switch flag, language of
each side, pair embedding (hi-en, ta-en), words and syllables since the last mark, protected-group flag. Output: bin in
{none, <=0.05, <=0.18, <=0.4, >0.4 s} and seconds for non-zero bins. The model: a 2-layer transformer (d=256) over the
boundary sequence; a per-boundary MLP is trained beside it as an ablation and reported only. Checkpoint chosen by dev
log-loss. Seed 4 via `shared.rng.rng_for`.

**P2 labels.** Two aligners must agree on the bin (WordVoice rule). Vaani `<pause>` tags: agreement with the aligners
reported before any use. Switches: Vaani `{English}` marks, MUCS script change.

**P3 data.** Pretrain broad (Vaani after the filter, IndicVoices, MUCS, Rasa, IndicTTS, IndicVoices-R); fine-tune on
"good" speech (Rasa, IndicTTS, best-passing Vaani). Quality filter (signal and disfluency features only, never E2's
columns): SNR / DNSMOS floor, no filler / repetition / false-start / noise tag in the utterance, articulation rate in
the native band, pitch span above a floor, recogniser CER cap; thresholds written into `P_DESIGN.md` before any label
is read. Fine-tune set: up to 20 h per language of the highest filter score among passing utterances (Rasa +
IndicTTS, plus Vaani only if D8 is scored). **Filter check**: on SpeechArenaBench and MANGO clips with ratings, the pass rate of the top-rated third must
exceed that of the bottom-rated third (bootstrap lower bound > 0); else the filter is rewritten before fine-tuning.
D8: if Member A has not scored the Vaani filter packs by the time P fine-tunes, fine-tune on Rasa + IndicTTS only and
report Vaani-in-fine-tune as untested. Splits by speaker; bench and pack speakers excluded.

**Amendment P3-1 (27 Nov 2026 ~19:00, before any label exists).** Quality filter thresholds, per utterance (features
from `p_align.py`, `P_DESIGN.md`): pass iff `detector_ok`; `snr_db` >= 25 (None fails); no flag of noise, filler,
repetition, false start, unintelligible or event; articulation rate in [3.5, 6.8] syll/s; pitch span p95-p5 >= 4 st;
`mms_cer` <= 0.30. Filter score (ranks passing utterances for the fine-tune cut) = z(snr_db) + z(pitch_span_st)
- z(mms_cer), z within language over passing utterances. Filter check: these features are computed on the rated
SpeechArenaBench / MANGO clips by the same code before fine-tuning.
**Amendment P5-1 (same time, before any label).** The fine-tune corpora hold one studio test speaker per language, so
a speaker bootstrap is impossible there. P5 is gated on **the test split of all corpora** (hashed speakers, bootstrap
over speakers); the studio test speaker (Rasa M) is reported apart with an utterance bootstrap, not gated. The encoder
is the promoted tagger `workdir/member_a/tagger_v5/runs/e2_v5_plus_v1` (frozen).

**Amendment P2-1 (27 Nov ~19:30, after the alignment smoke 204745's pipeline counts, before any model fit).** Whisper's
cross-attention edges run 0.1-0.3 s early, so the edge-based gap of aligner B found 9 pauses where A found 229 (Rasa
Hindi, 96 utterances). B now says *at which boundary* each detected silence falls (`p_align.attributed_gaps`: nearest
boundary point within 0.30 s; lead and tail silence excluded); A keeps the study's edge gap. A label needs the same
bin from both. On the smoke this keeps 1,124 of 1,534 Rasa and 517 of 766 MUCS boundaries, every bin populated.
The binary target (pause >= 150 ms) is used only where both aligners agree on it as well (`pause_a == pause_b`).
**Amendment P5-2 (same time; supersedes P5-1's gating; no model fitted, no label read beyond pipeline counts).**
(a) Marked boundaries exist only in the studio corpora, whose one test speaker is Rasa M: (a) is computed there with an
utterance bootstrap and **is gated**: binary decision accuracy at marked boundaries (P at threshold 0.5; the rule says
"pause" at every mark), P - rule, paired lower bound >= -0.02. Fewer than 200 marked test boundaries: "not measurable",
which is not a pass. (b) Unmarked / switch: test split of all corpora **minus the studio speakers**, bootstrap over
speakers, gated only where the subset holds >= 300 labelled boundaries from >= 8 speakers, else "not measurable" (not a
pass). Splits: Vaani by district (a speaker id is not reliable there); MUCS speaker keys are tutorials, reported as
"speaker disjointness unverifiable" beside every MUCS number.

**P5 intrinsic gate** (test speakers, per language). Baselines: "pause iff mark" with fixed
lengths 0.30 / 0.50 s; the class prior per (language, boundary type); the study's logistic model retrained on the same
data. Primary metrics on the binary target pause >= 150 ms: log-loss and AUPRC; reported: 5-bin macro-F1 (bins with
< 50 test cases merged), pause-length MAE; all split by boundary type (marked, unmarked, switch, inside a protected
group); bootstrap over speakers. The marked-boundary count per corpus is reported first. **Pass** in a language:
(a) marked: P's AUPRC - rule's paired lower bound >= -0.02 (if < 200 marked test boundaries: "not measurable", and
(a) is skipped); and (b) on unmarked or on switch boundaries, P's log-loss lower than **both** the class prior and
the logistic, paired lower bound of the gain > 0. Fine-tuned against pretrained-only reported (a tie is a tie). Fail:
P is a metric (E3) only.

**P6 extrinsic gate** (non-inferiority). Same arrangement (the phrase plan) and voices, only the pause source changed
(rule against P: P's cut points at boundaries it gives bin >= `<=0.18`, P's seconds as the silence; protected groups
never cut), replies v21, Part 2 speaker and held-out slow voices. **Pass** per voice: facts heard non-inferior;
unplanned pauses per reply paired upper bound <= +0.15; marks with a pause paired lower bound >= -0.02. Generation time
and first audio reported. **Sample size** before the audio: sd = SD of reply-level paired differences of facts-heard
share (seeds averaged), per voice, from the study's stored runs for the closest contrast (two phrase-plan arms that
differ only in where they cut); n = ((1.96 + 1.28) * sd / 0.02)^2 (power 0.9). If n > replies in v21: "underpowered"
(Common protocol). A tie with the gate met counts as non-inferior.
**Amendment P6-1 (27 Nov 2026, before any audio of this run; decided by Member A).** The sample-size step, run on the
study's stored slow-voice runs (`prosody_*_served_replicate_01`; SD of reply-level paired facts-share differences
0.07-0.20 per voice for structural contrasts), gave n = 150-900 replies per voice at the -0.02 margin. P6's facts
criterion is therefore declared at **paired lower bound >= -0.05** (one fact in twenty), which needs about 40-170
replies. P6 runs on `cases_*_v21` + `cases_*_v22` (v22: 90 more replies per language, written for P6 only, before
any audio), 120 per language. Voices whose own SD needs more than 120 are labelled underpowered for that criterion.

**Amendment P6-2 (27 Nov ~22:05, after P5, before any P6/L2 audio).** P6 and L2 run in Hindi only (P5 failed in Tamil;
Tamil reported "P not admitted"). The gated P is the fine-tuned transformer `ft_p` (the checkpoint P5 judged). A P cut =
argmax bin >= 2 at a boundary outside protected groups and glued endings, kept only where the study's plan guard holds
(>= 2 words beside a sentence cut), so that only the pause source differs from the rule arm R (the study's Hindi carried
plan). Silence after a P cut = P's predicted seconds clipped to [0.05, 0.90]. Unplanned pauses count only at confidently
aligned unmarked boundaries not in the request's own planned cuts. L2: one extra cut (0.30 s) per run of >= 12 unmarked
words at P's highest-probability boundary with >= 2 words on each side. A voice whose criterion needs more than 120
replies (its own SD) is "not gated" for that criterion and does not count as a pass. Inference maps the handoff to P's
training features by script per word (not the tagger's lang) and source marks; mismatches are logged.

**P7 disagreement pack.** Replies where P and the rule place pauses differently, both versions, blinded A/B "which has
the more natural pauses", added to E5. Share of disagreeing boundaries reported per language and boundary type.

## Track L: learned components

**L1 length model** (`generate(duration=...)`; weights untouched). Sufficient frames: logistic P(all facts heard | frames
per unit of weight, content class from the tagger, prompt rate, language) fit on the study's stored clips **of
development voices only** (no held-out slow voice); length =
smallest with P >= 0.95. Natural frames: native seconds per phrase from syllables, script mix, marks, normalised by the
speaker's articulation rate. Length = max(sufficient, natural at the prompt's rate, pauses excluded). **Pass** (v19,
Part 2 speaker and held-out slow voices, only the length source changed against the study's fixed floors): facts heard
paired lower bound >= 0 under the benchmark judge **and** non-inferior under the second recogniser
(`second_asr.py`), and a gain (interval excluding 0 in the good direction) in codes exact or in unplanned pauses per
reply. Total frames reported only. A tie is a tie and not promoted.

**Amendment L1-1 (27 Nov ~22:45, before any L1 fit or audio).** Sufficient frames: ridge logistic on log(seconds per
unit weight given), log(prompt seconds per weight), fact-class multi-hot (MONEY, DATETIME, ID; PHONE -> ID, RANGE ->
MONEY) and language, fit on the study's plan-arm phrases (one call = one phrase) of development voices, sets v1-v14, a
clip once by hash; outcome = all the phrase's facts heard (no word dropped for a fact-less phrase). If the fit has < 200
phrases, < 30 misses or a non-positive frames coefficient it is **unusable** and L falls back to the natural part alone
(reported as such). Natural frames: OLS of speech seconds x articulation rate on native / Latin syllables, words, end
marks, from Track P's clean native utterances (reserved speakers excluded); at inference / the prompt's own rate
(8 calibration clips) + 0.2 s edges. Comparison arm F: Hindi the study's Fj (fixed floor), Tamil its Pj (no floor);
Tamil also generates Fj (p75 floor) as a reference, not gated. Second recogniser: Whisper-large-v3 on every reply
(`second_asr --all`); if it does not run, that criterion is "not run", never a pass.

**L2 breaks in long unmarked runs.** In a run of >= 12 unmarked words, P's highest-probability boundary outside any
protected group becomes a `minor` cut for the plan. **Pass** (v18, same voices, against the plan without the break):
facts heard paired lower bound > 0, and unplanned pauses per reply paired upper bound <= +0.15. Else dropped.

**L3 pause tokens (D1, D2).** A separate LoRA adapter + 5 new token embeddings (`bnd_0..4`) on Part 2's exact base,
never merged, stored in `workdir/member_a/prosody_goal/`. If Part 2 serves an adapter, ours stacks beside it or L3
stops and says so.
1. **Removal test** before any evaluation, 20 replies, same seeds: first the base against itself twice. If that is
   bit-identical, the adapter-unloaded path must be bit-identical to the base and the embedding table's hash must
   equal the base's. If base-against-base is not bit-identical, the state-dict hash must equal the base's and the
   waveform difference must lie within the base-against-base range. Fail: L3 stops.
2. **Pilot** (<= 1 GPU-h): 500 steps on a 5 h slice; token effect: on 30 replies per language, tags placed at random
   on unmarked `plain` boundaries (never at marks); pause rate (>= 150 ms) at `bnd_3`/`bnd_4` minus at `bnd_0`, paired
   lower bound >= 0.3 per language, else report and stop L3.
3. **Full run**: every boundary tagged (bnd_0 included), the prompt's transcript tagged too, 15% of utterances
   untagged; ~60 h (hi/ta from IndicVoices-R and Rasa, en from LibriTTS-R, code-mixed from MUCS and IndicVoices),
   labels only where two aligners agree; LoRA r=32 (alpha 32) + new embeddings, 5k steps at 5e-5, upstream layout
   (prompt = start of the same utterance), `t1_omnivoice_lora` scaffold.
4. **Rule** (v20): untagged parity against Part 2's base (facts heard non-inferior; F3); tagged: marks with a pause
   >= 0.90 in one call; slow voices: unplanned pauses per reply at most half of the current handoff's (ratio of means,
   bootstrap upper bound <= 0.5) with facts heard non-inferior; first audio = one call.

**Amendment L3-1 (27 Nov ~19:10, before any L3 audio or training; `L3_DESIGN.md`).** (i) Tags: an agreed label
gives its tag; a boundary without one takes aligner A's bin when A is sure of both words and both aligners agree on
pause >= 150 ms; otherwise the utterance is dropped (labels stay two-aligner-checked on the pause decision). (ii) The
pilot is gated on arm `S` (tags only at random unmarked `plain` boundaries, the rule's literal wording); arm `F` (every
boundary tagged, as trained) is reported. Pilot voice: the Part 2 speaker only (1 GPU-h cap). (iii) The five new rows
train at 10x the LoRA rate, `bnd_3`/`bnd_4` initialised from the `,` and `.` rows. (iv) Data: no English set exists in
the alignment pipeline, so English is absent; hours per set are reported as they come (no top-up), expected ~40 h, not
60. (v) The full evaluation uses one seed per (reply, voice, arm) (`REPS=1`) to fit the S4 cap; the rule's paired
intervals are over replies. (vi) The base is wrapped, never resized or merged; removal = the same table object back +
peft `unload()`.

**Amendment L3-2 (27 Nov ~19:30, after the L3 critic, before any L3 audio or training).** (a) In the tagged arm a
boundary tagged `bnd_3` or `bnd_4` is a **planned cut** (its pause is intended); every other pause >= 150 ms at an
unmarked boundary is unplanned. (b) Slow-voice rule: ratio of mean unplanned pauses per reply (tagged / current
handoff), bootstrap over replies, upper bound <= 0.5. (c) Pilot gate (arm S, Part 2 speaker only): point estimate of
the token effect >= 0.5 (the plan's figure) **and** paired lower bound >= 0.3, over >= 25 replies with a measurable
probed boundary per language, else "not measurable" (= stop L3, reported). (d) Training layout: half the samples in
upstream's explicit-prompt layout with `<|denoise|>` (what generation uses), half in the plain layout. (e) Replies
over 30 s are not chunked in any L3 arm (all three arms `NO_CHUNK`). (f) Order enforced: no pilot_eval / eval without
a passed removal test of that exact adapter.

**R1** (last, if time): readings Appendix B accepts ("double two" against "two two", digit grouping), by fact survival
across voices. Reported to the renderer's owner (D6); nothing changed here.

## The study's twelfth line (owned by this run, D7)

`served_*_v1` (HtW331c, StW331pkc): pilot and the round on `cases_*_v15` were read by the study (its README at
`33a6488`, recovered from the cluster snapshot: StW331pkc holds in 2 of 3 held-out slow voices in both languages; the
floor is not what holds). Its replication on `cases_*_v16` (`prosody_*_served_replicate_01`) was declared and run but
never read. This run reads it with the declared criteria (`layer_pilot.py --held-out`, StW331pkc, per voice, two of
three), unchanged, and reports the outcome; nothing is re-tuned.

## S5 confirmation

The two best full paths (by the gates above) against the current handoff and the study's best confirmed arrangement,
on `cases_*_v17` (sealed), Part 2 speaker and held-out slow voices, three seeds. Criteria: the study's `confirm.py`
1-3 and 5 (criterion 2 read as unplanned pauses), F3, and the gate of each component in the path. Confirmed only if
they hold for the Part 2 speaker and in at least two of three held-out slow voices per language. "Two best" = the two
full paths passing the most gates in that language, ties broken by lower generation time, fixed in STATE.md before
any v17 audio.

**Amendment S5-1 (28 Nov ~14:15, second block approved by Member A; before any audio of `cases_*_v17`).** No component passed
its gate (P6 not decided, L1/L2/L3 fail, A4 fail / not testable), so "the two best full paths by gates" is empty. S5 runs,
per language on `cases_<lang>_v17` (30 replies), Part 2 speaker + the 3 held-out slow voices, 3 seeds:
`A` current handoff; `B` the study's best (fast voice: Hindi S4X42p, Tamil Pj; slow voices: Hindi StW331pkc, Tamil
HtW331); `C1` one candidate per language: Hindi `PP` (the P plan, P6 had facts non-inferior everywhere), Tamil `SPEED`
(B with speed=1.1 for slow voices and 0.9 for the Part 2 speaker; A1's exploratory lever). Judged: each of B and C1
against A by `confirm.py` 1-3 and 5 (criterion 2 as unplanned pauses) and F3 when the speaker measure runs; C1 against B
reported. Confirmed for a language if the criteria hold for the Part 2 speaker and in >= 2 of 3 held-out slow voices.
The E5 pack is built from these clips (A, B, C1; Part 2 speaker and one slow voice; 40 clips per language). A path that
is confirmed and beats B on no criterion is not wired; a confirmed C1 is wired behind an off-by-default flag.
(Same day, before any v17 audio: the pack takes whole A/B/C1 triples, so 39 clips per language, and one page per voice,
because a page carries one reference voice for "Same person".)

## Next block (29 Nov 2026): probes from the listener findings and Member C's open list

**Amendment N-1 (29 Nov 2026 ~09:15, before any audio of this block).** Evidence so far: two raters, one per language,
scored the Part 2 speaker's E5 pages. B (the study's arrangement per voice type) was liked best and is the base. The
learned pause plan was rated unnatural on all 6 of its Hindi clips. Both raters heard questions read as statements.
Wrong stress was the most common Tamil reason. Four probes follow. Each is **exploratory**: it reports measured effects
and builds a 20-clip PS-form or A/B page, and nothing is adopted into B without a listener preferring it. They use the
study's earlier sets v1-v14, v5-refrozen as for A1 (`cases_*_a1` style), and never v17-v22. One seed per (reply, voice,
arm). Voices: the Part 2 speaker, plus the study's development slow voice where stated. GPU cap for the block: the
5.5 GPU-h left of the run's 34.

- **N1 questions.** Question replies and their statement twins (`final` field). Arms: A as-is; B; A with `?` doubled;
  A with the `?` removed (control: does the voice use the mark at all?). Measure: the study's question contour (F0 of the
  last voiced 500 ms against the clip median), question minus statement twin, paired per reply; facts heard.
- **N2 readings (R1).** Replies holding spelled codes with a doubled digit, and Tamil replies holding long compound number
  words. Arms on B: code read "two two" (as-is) against "double two"; Tamil number written as one compound word (as-is)
  against its parts as separate words. Same digits, same order, same value. Measure: codes exact, facts heard, pauses
  inside the group (study measure), unplanned pauses.
- **N3 Tamil plan shape (Member C's #7, #11).** Tamil replies, Part 2 speaker and the slow development voice. Arms: Pj
  (B, as-is); Pj with a minimum of 3 words per phrase (merge shorter phrases into the next); Pj cutting only at full
  stops. Measure: pauses right after a phrase's first word, pitch step at joins (`pitch.py`), facts heard, marks with a
  pause, generation time.
- **N4 prompt and flatness.** B with the Part 2 prompt as served (`member_k_pvcmix_*`) against B with the enrollment-only
  prompt (`member_k_zeroshot`, Part 2's fallback tier). Measure: pitch span and energy span per phrase (E2 card), facts
  heard, speaker similarity to the enrollment (ECAPA, F3 as guard).
- **B behind a flag.** `frontend/handoff/delivery.py` gets an off-by-default selector that maps a prompt's seconds per
  unit of weight to B's arrangement for that voice type. The threshold comes from the study's voice classes: the Part 2
  speaker is 0.060-0.063 and the slow voices are 0.081-0.120, so the cut is at 0.070. Under it, the fast arrangement (Hindi
  S4X42p, Tamil Pj); above it, the slow arrangement (Hindi StW331pkc, Tamil HtW331). This wires the current best as an
  option. It is not a confirmed rule (S5 confirmed nothing per language).
(N-1 implementation notes, same day, before any audio: the study marks no statement twin for a question, so each
twin is the question with its final `?` written as `.` (Hindi `।`), every word kept. Hindi N2 has 16 replies, every
doubled-digit code the study's sets hold. The Tamil split writes compound number words of 15 or more characters as their
parts, with the value checked by a reverse parser. Codes and facts on "double" arms are scored after rewriting
"double d" as "d d". N3's slow voice runs the plain phrase plan, so only the plan shape changes. N4 uses 36 replies on
the fast arrangement for both prompts. About 1.1 GPU-h in all.)
