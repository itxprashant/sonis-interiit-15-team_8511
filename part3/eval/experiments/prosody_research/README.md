# prosody_research

How a fixed, correct reading is spoken. Opt-in study, branch `research/part3-audio-prosody` (base `5ee1280`).
Findings: [docs/research/prosody_handoff.md](../../../docs/research/prosody_handoff.md). Runs: `docs/LOGBOOK.md`.

## Question

When the Part 2 voice system reads the Part 3 handoff, the pace and the gaps around numbers and facts are reported
as bad and punctuation as not respected. Which stage causes it: the text Part 3 hands over, or what the generator
does with that text? Does one targeted, opt-in change remove the largest reproducible failure **without changing a
spoken word**?

Out of scope: which reading a fact gets (the primary Part 3 study). Every arm here speaks the same letters in the
same order; the reading is the deterministic one frozen with each case.

## Inputs

| What | Where | Note |
|---|---|---|
| Development replies | `cases_ta_v1.jsonl`, `cases_hi_v1.jsonl` (`cases_author.py` writes them) | Per language 13 fact replies, 8 punctuation-matched replies with no fact, 3 messages of 15–25 s and 2 over-length messages. Written for this study by a model, not reviewed by a native speaker. No eval-set, test or natural-holdout text (`test_cases.py`). |
| Held-out replies | `cases_ta_v2.jsonl`, `cases_hi_v2.jsonl` | Per language 12 fact replies, 4 controls, 3 messages of 15–25 s, 2 over-length. Used only by the confirmation. |
| Sidecar and text policies | `frontend/handoff/sidecar.py` | `current` is exactly `detag(tagged)`. |
| Backend, restated | `frontend/handoff/backend.py` | OmniVoice 0.2.1's length rule and chunker; compared with the installed package inside every job. |
| Voices | `voices.json` | `member_k_pvcmix_*`: the Part 2 prompt mode for the team's development speaker (real enrollment + 0.3 s + converted native clips). `fleurs_*`: the Part 3 benchmark's reference clips, a separately labelled control. `v3_*`: four more Part 2 development prompts (IndicTTS studio artists through the same cascade); three are held out for the confirmation. Audio is never committed. |
| Request tables | `design.py` | One clip per request; seeds `sha1("4|prosody|case|voice|rN")`. |
| Job | `job.py` through `frontend.experiments.retrieval_research.campaign --state outputs/prosody_research/campaign.json` | Own ledger, own workspace `workdir/member_a/member_c_part3_prosody`, run ids `prosody_ta_*` / `prosody_hi_*`. |

## The same surface, stage by stage

`raw → tagged (render) → plain (detag) → generator text (prompt transcript + " " + reply; line breaks deleted) →
frames (character rule) → pieces (only past 30 s) → waveform → the generator's own silence trimming`.
`job.py` records every one of these for every clip (`tts.jsonl`: `model_text`, `frames`, `pieces`, raw and returned
duration) and `cases.json` holds the word boundaries with what the source had at each.

## Frozen comparison `diag_ta_v1` (declared before any of its audio existed)

Every reply × 2 voices × 3 seeds (repeat 0 is the primary comparison; repeats 1 and 2 are reported separately as
seed variation and pooled only where stated).

| Arm | One change against A | Tests |
|---|---|---|
| A | none: `Frontend.speak`, generator defaults | the actual current handoff |
| B | every boundary mark removed | negative control: does the generator use the marks at all? |
| C | glued endings, opening marks and line breaks as in the source | what the plain handoff lost |
| J | as C, endings written straight onto the stem | separator form of a glued ending |
| `*_nc` | the generator's own chunking switched off | only on the two over-length replies, where it starts |
| `A_d085`, `A_d115` | 0.85× / 1.15× of the frames the generator would choose | does the length rule make the gaps? |

An arm whose text equals arm A's for a reply is not generated again and is never counted as evidence
(`same_as` in the table).

## Measures

- **Silence**: frames (20 ms, every 5 ms) at least 35 dB below the clip's speech level (95th-percentile frame level)
  for 30 ms or more. Conclusions are re-checked at 30 and 40 dB.
- **Boundary gap**: the longest single silence between two aligned words (end of the word before to start of the word
  after, each widened by 40 ms). **Pause**: gap ≥ 150 ms. **Long pause**: ≥ 400 ms.
- **Boundary classes** (one per place between two spoken words, the same in every arm): inside a protected group
  (a fact reading, a name); edge of a group with / without a mark; glued ending; script switch with no mark; plain
  (no mark, same script); marked minor (`, ; : — ( )`) and major (`. ! ? ।`, line break); generator join.
  A comma the reader writes inside a spaced code is inside the group, not a clause mark.
- **Rate**: syllables per second with pauses and edges removed (articulation), and with them (total); the same inside
  protected groups against outside.
- **Length rule**: frames and seconds per syllable the generator allotted; silence it produced at the edges before its
  own trimming.
- **Question contour**: F0 of the last voiced 500 ms against the clip median, question against its statement twin.
- **ASR** (secondary): unmodified Indic-Transcribe-core transcript; fact heard by the benchmark's own judge; word
  count against the text for omissions and repetitions. Not a naturalness or factual-preservation proof.

Word boundaries come from a CTC forced alignment (MMS-1b-all; `single`: the Tamil/Hindi adapter alone, `dual`: Latin
letters scored by the English adapter). **The aligner is admitted before it is used**: on clips assembled from
separately generated pieces with a known cut and a known inserted silence (0 / 150 / 400 ms) at a script switch, a
group edge, inside a group and at a glued ending. Half the replies choose the variant (lower median edge error); the
other half must show: edge error median ≤ 60 ms and 90th percentile ≤ 150 ms; an inserted 150 or 400 ms silence
attributed to the true boundary in ≥ 90% of clips and measured within 50 ms in ≥ 90%; no pause reported at a 0 ms
cut in ≥ 90%. If it fails, boundary classes are not reported and only whole-clip silence counts are.

### Amendment 1 (19 Nov 2026, after the known-boundary clips of `prosody_ta_diag_01`, before any arm contrast of that run was computed)

The admission test above **failed as declared** (report half: edge error median 137–145 ms, p90 370–385 ms, zero-cut
false pauses in 18–21%). The clips show why, and it is a property of the generator, not of the aligner:

- Every separately generated piece opens with a faint non-speech sound (0.15–0.35 s, about 30 dB under the speech) and a
  short silence before its first word. A piece "cut to its speech" by energy therefore starts before its first word,
  so the declared edge truth was wrong on the right-hand side of every cut (aligned start minus energy truth: +55 ms
  median for the Part 2 voice, +345 ms for the FLEURS voice). Against the first and last loud frame, the Part 2 voice's
  aligned edges are within 35 ms median, 70–85 ms at the 90th percentile.
- A 0 ms join is not silent for the same reason (the two pieces' quiet edges meet there), so "no pause at a 0 ms cut"
  tested the pieces, not the method.
- "Longest single silence" loses an inserted silence when the piece's opening sound splits the gap in two.

What is kept, what changes:

1. The failed test stays in every report, unchanged (`validation.json`, first table of `tables.md`).
2. **Gap** is now all silent time between the end of the word before and the start of the word after (each widened by
   40 ms), not the longest single stretch. A breath inside a pause no longer splits it. On arm A of the same run the
   two definitions differ by more than 30 ms at 4% of boundaries.
3. **Admission** uses the inserted silence as a *difference*: each cut exists with 0, 150 and 400 ms inserted between
   the same two pieces; the 150 and 400 ms clips must show that much more silence than the 0 ms clip (within 50 ms),
   at the true boundary and with no neighbour moving by more than 50 ms, each in ≥ 90% of clips on the reporting half.
4. Boundaries next to a word whose alignment confidence is below 0.05 are left out of every boundary-class number
   (coverage reported): on the known-boundary clips those are placed right about four times in five, the rest always.
5. The edge criteria are not replaced by anything weaker on the same data; a second, independent aligner is the open
   check (see the findings note).
6. (Correction, same day, on first use for Hindi.) "No neighbour moving" counts the neighbours the analysis keeps
   (both words confidently aligned), like everything else. Counting every neighbour, Hindi's reporting half reads
   0.89 against the 0.90 bar: all four misses sit next to a word with confidence 0.00–0.11, a boundary no table uses.
   Both figures are printed side by side.

## Decision rules (fixed before the audio)

Unit: the reply. Paired differences within (reply, voice) at repeat 0; intervals are bootstrap over replies
(10,000 resamples, seed 4); repeats 1–2 pooled by averaging within a reply for the seed-variation table.

1. **The generator uses boundary marks** if, at boundaries that carry a mark in A, the share with a pause is higher in
   A than in B with an interval excluding 0, in both voices.
2. **The handoff text is a cause** for a boundary class if C (or J) changes that class's gap or pause share against A
   in the same direction in both voices, interval excluding 0 for the Part 2 voice.
3. **The length rule is a cause** if unmarked pauses per reply rise from `A_d085` to `A_d115` (interval excluding 0)
   in the Part 2 voice.
4. **Chunking is a cause** only if `A` against `A_nc` differs on the over-length replies; it cannot explain replies
   that are never chunked.
5. Anything else is recorded as a null. The remedy targets the established cause that accounts for the most pauses
   inside groups and at unmarked boundaries, and is compared with a fixed rule of the same strength.

## Remedy pilot `remedy_*_v1` (declared after the diagnosis, before any of its audio)

The diagnosis (findings note, "What the diagnosis showed") leaves one cause standing for single replies: the generator
gets one frame count from a character rule that gives a boundary mark half a letter of time, and it only turns a mark
into a pause when frames are spare. More frames for the whole reply do not help the Part 2 voice: the marks gain
nothing and pauses appear at the edges of facts. So the remedy gives the time **where the source put a mark** and
nowhere else:

| Arm | What |
|---|---|
| A | the current handoff, one call |
| C | source text policy, one call (text change alone) |
| Pc / Ps | phrase by phrase at every source mark outside protected groups and glued endings; current / source text. Each phrase gets the generator's own frames; the silence after it is fixed by the class of its closing mark: 0.30 s (minor: the median comma pause of native read speech, `natural.py`) or 0.50 s (major) |
| Qs | as Ps, cutting only at sentence marks |
| (joins) | A generated clip usually opens with a quiet non-speech sound before its first word (diagnosis pieces: 0.15–0.35 s). A reply keeps it once, at its start; every later phrase is cut 60 ms before its first frame within 10 dB of its own speech level, so a join holds the planned silence and not a breath plus more silence |
| Ms | **the fixed rule of the same strength**: source text in one call, given exactly the seconds Ps takes (same time, no structure) |
| Rs | exploratory: Ps with 1.15× the frames in every phrase |

Outcomes on single replies, Part 2 voice, repeats averaged within a reply, bootstrap over replies:

1. Marks with a pause, Ps against A and against Ms (reported; in Ps it holds by construction at every cut).
2. **Unmarked pauses per reply must not rise**: upper end of the interval of Ps − A at most +0.15.
3. **Pauses inside protected groups must not rise**: upper end of Ps − A at most +0.10.
4. Ps against Ms on unmarked pauses: does the same time without structure go to the wrong places?
5. ASR (secondary): over all single replies Ps hears no more than 2 facts fewer than A, no more spelled-code errors,
   no more dropped phrases.
6. Longer replies: dropped phrases, repeats and facts heard, Ps against A (the generator's chunker) — and no join
   inside a protected group (holds by construction; checked from the pieces actually generated).

Choice carried to the held-out replies and voices (see Confirmation): Ps if 2, 3 and 5 hold; else Qs if they hold for
it; else nothing is carried and the pilot is reported as negative. Text policy inside the phrases (Ps or Pc): the one
whose glued endings the ASR writes onto the stem at least as often. No arm is chosen by listening or by a single clip.

## Second pilot `remedy_*_v2` (declared after the transcripts of both diagnoses, before any remedy audio was measured)

The transcripts added two things the silences could not show (findings note, "What the transcripts add"):

- With the Part 2 voice the default frames are short enough to **lose words of a fact**: the ASR misses 6 of 63 Tamil
  and 3 of 63 Hindi facts at the generator's own frames, 11 and 14 with 15% fewer, 1 and 0 with 15% more.
- The **separator before a glued ending** decides how the ending comes out: written with a space (the current handoff)
  the ASR finds it on its stem in 35 of 63 cases, with the source hyphen in 48, written straight on in 59.

So the second pilot adds text, structure and time one at a time, each on top of the one before:

| Arm | Adds |
|---|---|
| A | the current handoff, one call |
| J | **text**: endings written onto their stems, opening marks and line breaks restored; one call |
| Pj | **structure**: J's text phrase by phrase at every source mark (as Ps), the generator's own frames |
| Fj | **time**: Pj, and no phrase gets fewer seconds than its syllables take at the rate three in four native read utterances stay under (Tamil 5.97, Hindi 5.93 syllables/s, IndicTTS, `prosody_nat_01`) plus 0.2 s for the phrase's own edges. The generator's estimate stands whenever it is longer, so a slow voice is left alone |
| Gj | as Fj with the median native rate (5.44 / 5.49) |
| Mj | **the fixed rule of the same strength**: J's text in one call with exactly the seconds Fj takes |

Outcomes on single replies, Part 2 voice, repeats averaged within a reply, bootstrap over replies; transcripts are
secondary and counted over all single replies:

1. J against A: glued endings on their stem (ASR) and facts heard (no more than 2 fewer).
2. Pj against J: marks with a pause; unmarked pauses per reply must not rise (upper end of the interval ≤ +0.15).
3. Fj against Pj: facts heard and spelled-code errors (ASR); articulation rate; unmarked pauses must not rise.
4. Fj against Mj: where does the same time go without structure (unmarked pauses, marks with a pause)?
5. Fj or Gj: Fj, unless Gj hears at least 2 more facts over all single replies with unmarked pauses not higher.
6. Longer replies: dropped phrases, repeats and facts heard against A.

Carried to the held-out replies and voices: the arm chosen by 5 against A and Mj, provided 2 and 3 hold; otherwise the
last arm for which they hold; otherwise nothing.

## What the pilots carry (19 Nov 2026, fixed before any confirmation audio existed)

Runs `prosody_ta_remedy_01` (first pilot, Tamil), `prosody_ta_remedy_02` and `prosody_hi_remedy_02` (second pilot).
The first pilot was run for Tamil only; for Hindi the second pilot's table was run directly. Part 2 voice, single
replies, repeats averaged within a reply, interval over replies; transcripts over all repeats.

**A correction to the spelled-code matcher, made after the first tables.** `TN 09 BX 4521-க்கு` is rightly read
"… two **one-க்கு**", and the recogniser writes that as `டூ ஒன்னுக்கு`. The matcher did not know `ஒன்னுக்கு` as the digit
*one* with its ending, so every arm that says the ending on the code lost that code, and the current handoff, which
says the ending apart, did not. As first computed the first pilot's criterion 5 failed by that one code (13 of 15
exact against 14 of 15) and nothing would have been carried. The matcher now accepts a code's symbol with an ending on
it when the text glues one onto the code (`transcript.code_heard(..., ending=True)`, tested), and two recogniser
spellings of digit names were added (`सेवेन`, `एइट`). All runs were measured again; the figures below are the
corrected ones (15 of 15 in both arms).

| Rule | Tamil | Hindi |
|---|---|---|
| First pilot 2: unmarked pauses, Ps − A, upper end ≤ +0.15 | −0.079 [−0.206, +0.032]: holds | not run |
| First pilot 3: pauses inside a fact, Ps − A, upper end ≤ +0.10 | 0.000 [0.000, 0.000]: holds | |
| First pilot 5: facts heard, spelled codes, dropped phrases, Ps against A | 60 against 57 of 63; 15 against 15 of 15; 0 against 1: holds | |
| First pilot: choice | **Ps**, with the source text inside the phrases (endings on the stem 53 against 40 for Pc) | |
| Second pilot 1: J against A, endings on the stem and facts heard | 59 against 35 of 63; 56 against 57: holds | no glued endings; 60 against 60: holds |
| Second pilot 2: unmarked pauses, Pj − J, upper end ≤ +0.15 | −0.157 [−0.333, 0.000]: holds | +0.022 [0.000, +0.067]: holds |
| Second pilot 3: Fj against Pj, unmarked pauses must not rise | +0.159 [+0.032, +0.302]: **fails** (facts heard 59 against 61) | +0.016 [0.000, +0.048]: holds (facts heard 62 against 60, spelled codes 15 against 12 of 15) |
| Second pilot 5: Fj unless Gj hears 2 more facts with no more unmarked pauses | Gj hears 2 more with more unmarked pauses: Fj | Gj hears 1 more: Fj |
| **Carried (X)** | **Pj**: the last arm for which 2 and 3 hold | **Fj** |

So the arm judged in the confirmation is **Pj for Tamil-English and Fj for Hindi-English**. Both are the same plan
(joined text, one call per phrase, fixed pauses); they differ in the time floor, which the Tamil pilot rejected for
the unmarked pauses it brought back.

**Added after the pilots, not part of any rule above** (`pitch.py`): pitch in the last voiced 250 ms before a
comma-class mark the phrase plan cuts at, against the clip median, arm against arm at the same marks; and the rise
after the mark. A phrase generated on its own may end like a sentence. Tracker: numpy autocorrelation, checked against
the job's pyin tracks (0.92 of commonly voiced frames within one semitone). Reported for the pilots and the
confirmation as a cost, with no bar attached.

## Confirmation `confirm_*_v2` (declared 19 Nov 2026 while both pilots were still generating)

Written after the 22-clip smoke run of the time-floor path had been read (`prosody_smoke_04`) and before any output of
`prosody_ta_remedy_01`, `prosody_ta_remedy_02` or `prosody_hi_remedy_02` was looked at.

- **Replies**: the held-out sets `cases_ta_v2.jsonl` / `cases_hi_v2.jsonl`: 12 fact replies and 4 controls each, authored
  after the diagnosis tables were frozen and used for nothing so far, plus 3 messages of 15–25 s and 2 over-length
  messages put together from them (added the same day: the diagnosis found its largest losses at 15 s and more, and the
  held-out sets had only single replies).
- **Voices**: the Part 2 speaker's prompt and three Part 2 development speakers through the same prompt cascade
  (`v3_gu_female_en_*`, `v3_gu_male_en_*`, `v3_bn_male_bn_*`: studio artists of the IndicTTS corpus, two enrolled in
  English and one in Bengali). Known-boundary clips for the three new voices; the aligner is admitted per run as in
  Amendment 1.
- **Arms**: the whole table of the second pilot (A, J, Pj, Fj, Gj, Mj), three seeds. No arm is chosen inside the
  table; the arm judged is the one the pilots' rule carries (*X* below), fixed before this audio exists.

Every voice is reported on its own, the Part 2 speaker first. Repeats are averaged within a reply; intervals are
bootstrap over replies; transcripts are counted over all repeats.

1. Facts heard (ASR), single replies: X hears no more than 2 fewer than A in a voice.
2. Unmarked pauses per reply, X − A: upper end of the interval at most +0.15.
3. Pauses inside protected groups, X − A: upper end at most +0.10.
4. Marks with a pause: X against A, and X against Mj (the same seconds with no structure). Reported.
5. Longer messages (15 s and more): facts heard by X not below A in a voice; dropped phrases and repeats reported.
6. Glued endings found on their stem (Tamil): X against A. Reported.

**Confirmed** if 1–3 hold for the Part 2 speaker and for at least two of the three other voices, and 5 holds in every
voice. Anything else is reported as not confirmed, naming the criterion and the voice. If the pilots carry nothing,
the table is still run and reported arm by arm with no arm singled out.

### Addition to the confirmation: a ceiling for slow prompts (19 Nov 2026, before any pilot output was read)

The smoke run of the three new voices (`prosody_smoke_05`, one development reply each, arms A and Fj; its binding and
its 12 transcripts were read) showed that their prompts are slow: 0.081 to 0.120 seconds per unit of text weight,
against 0.060 for the Part 2 speaker. The length rule therefore gives them about half the speaking rate, the floor of
Fj never applies to them, and for these voices Fj, Gj and Pj are the same audio. The diagnosis already showed what
spare frames do (pauses beside facts: the FLEURS Hindi control, and 15% more frames for the Tamil Part 2 voice).

So two arms are added to the confirmation table. The six declared arms, their seeds and their criteria are unchanged.

| Arm | What |
|---|---|
| Bj | Fj **and a ceiling**: no phrase gets more seconds than its syllables take at the rate three in four native read utterances are faster than (Tamil 5.00, Hindi 5.09 syllables/s, same data and definition as the floor) plus the same 0.2 s for its edges. Between floor and ceiling the generator's own estimate stands |
| Nj | the fixed rule of the same strength: J's text in one call with exactly the seconds Bj takes |

Bj has not been piloted, so this is a **first test on the held-out table, not a confirmation**. For each of the three
slow voices, single replies, repeats averaged within a reply, bootstrap over replies; transcripts over all repeats:

1. Unmarked pauses per reply, Bj − A: the upper end of the interval at most +0.15 (expected to fall).
2. Pauses at the edge of a fact, Bj − A. Reported (expected to fall).
3. Facts heard (ASR): Bj no more than 2 fewer than A on single replies, and not below A on the longer messages.
4. Articulation rate of Bj: inside the range nine in ten native read utterances lie in (Tamil 4.5–6.3, Hindi 4.6–6.2
   syllables/s, measured as for generated clips).
5. Bj against Nj: unmarked pauses and marks with a pause (the same seconds with and without structure). Reported.

"Supported on first test" if 1 and 3 hold in at least two of the three slow voices; otherwise reported as not
supported, naming the criterion and the voice. For the Part 2 speaker Bj is reported beside Fj with no verdict.

To keep the wall-clock time down each language runs as two jobs (the Part 2 speaker with `v3_gu_female_en`; then
`v3_gu_male_en` with `v3_bn_male_bn`), each with the known-boundary clips of its new voices.

## Third pilot `remedy_*_v3`: a ceiling a slow voice can keep up with (declared 19 Nov 2026, before any of its audio)

Written after the first two held-out jobs (191002, 191003: the Part 2 speaker and `v3_gu_female_en`) had been
measured and before the other two finished. What they showed for the slow voice, current handoff against the ceiling
arm Bj, single replies: unmarked pauses per reply 6.04 → 0.79 (Tamil) and 2.31 → 0.08 (Hindi), pauses inside a fact
68 of 163 → 7 of 131 (Tamil), but facts heard 58 → 47 of 60 (Tamil) and 60 → 56 of 60 (Hindi). The voice speaks at
4.3 syllables a second when the generator is free; a ceiling at 5.0 asks it for more than it does, and words go.

So the question is how tight a ceiling may be. Development replies of 5 to 25 s, three seeds, in slow prompts the
confirmation does not use: `v3_gu_female_gu_ta`; `v3_gu_female_gu_hi` and the FLEURS Hindi clip.

| Arm | What |
|---|---|
| A | the current handoff, one call |
| B40, B45, Bj | joined text, phrase by phrase, floor as Fj, and a ceiling at 4.0, 4.5 and 5.00 / 5.09 syllables a second |
| Vj | the same with the ceiling at **the voice's own rate**: the median articulation rate of eight calibration clips (the development replies with no fact, current handoff, generator's own length, own seeds), measured from silences alone. A voice already faster than the floor rate gets no ceiling |
| Wj | the fixed rule of the same strength: joined text in one call with exactly the seconds Vj takes |

Per voice, single replies, repeats averaged within a reply, bootstrap over replies; transcripts over all repeats:

1. **Facts**: the arm hears no more than 2 facts fewer than A on single replies and no more than 1 fewer on the
   15–25 s messages, and spells no more than 1 code fewer exactly than A.
2. **Unmarked pauses per reply**, arm − A: the upper end of the interval below 0.
3. **Pauses inside a fact per reply**, arm − A: the upper end at most 0.

Choice: among B40, B45, Bj and Vj, the arms for which 1–3 hold in all three voices; of those the one with the largest
mean fall in unmarked pauses, and Vj if it is within 0.25 pauses per reply of the best (it needs no constant). If
none qualifies the pilot is negative and the four arms are reported as a dose-response.

If an arm is chosen it goes to the held-out replies in the three held-out slow voices (A, the arm, its one-call
control), with the same three criteria: "holds for slow prompts" if they hold in at least two of the three voices in
each language.

### Outcomes of the held-out table and of the third pilot (19 Nov 2026)

Held-out table (`prosody_ta_confirm_02a`, `prosody_ta_confirm_02d`, `prosody_hi_confirm_02a`, `prosody_hi_confirm_02c`;
the last two of each pair resumed after a cluster outage), judged by `confirm.py`:

| | Tamil-English (X = Pj) | Hindi-English (X = Fj) |
|---|---|---|
| Part 2 speaker: criteria 1, 2, 3, 5 | all hold | all hold |
| Other voices where 1–3 hold (two of three needed) | 1 (`v3_gu_male_en`) | 1 (`v3_gu_male_en`) |
| Criterion 5 in every voice | fails in `v3_gu_female_en` (95 against 96 of 96) | fails in `v3_gu_female_en` (112 against 114 of 114) |
| Verdict by the rule | **not confirmed** as a remedy for every voice; holds for the Part 2 speaker | the same |
| Ceiling arm Bj, slow voices where its 1 and 3 hold | 1 of 3 (`v3_bn_male_bn`): **not supported** | 1 of 3 (`v3_bn_male_bn`): **not supported** |

Third pilot (`prosody_ta_remedy_03`, `prosody_hi_remedy_03`), judged by `slow_pilot.py`: criteria 1–3 hold for B40 in one
voice of three (the Tamil one), for B45 in none, for Bj in one (the FLEURS Hindi control), for Vj in one (the same
control). **No arm is chosen; nothing is carried to a held-out test.** The four arms are reported as a dose-response in
the findings note. Measured voice rates from the calibration clips: 3.82 (`v3_gu_female_gu_ta`), 4.53
(`v3_gu_female_gu_hi`), 5.00 (`fleurs_hi`).

## Fourth pilot `remedy_*_v4`: the prompt itself (declared 19 Nov 2026, before any of its audio)

The third pilot showed what a ceiling cannot do. Given 4.0 syllables a second, the slow Tamil voice still pauses 1.17
times a reply where nothing is written, and between its pauses it speaks faster than when it is left alone (4.52
against 4.08). It keeps the prompt's way of pausing and pays for the lost seconds in speed. So the fault may sit in the
prompt's own pauses, and not only in the seconds the length rule derives from them. For an effect that is in the prompt
the assignment asks for a matched prompt-only experiment; the earlier one (the speaker's enrollment alone against the
Part 2 prompt) compared two fast prompts.

**The one change.** The same prompt audio and the same transcript, with every silence inside the clip longer than
0.10 s cut to 0.10 s (`acoustics.tighten`: this study's silence detector, 35 dB under the clip's speech level; the
middle of each such silence is removed and the two sides faded over 5 ms). The generator's own prompt preprocessing
follows as always (it already shortens silences of 200 ms or more that fall under −50 dBFS). No speech sample is
changed or reordered. `bind.json` records what was cut from each prompt and the pauses left; the job first checks that
the unedited waveform gives exactly the prompt its file gives.

Development replies of 5 to 25 s, three seeds, every arm of a reply on the same seed. Slow prompts:
`v3_gu_female_gu_ta`, `v3_gu_female_gu_hi`. Controls, kept apart: the FLEURS clips `fleurs_ta` (not a slow prompt) and
`fleurs_hi`.

| Arm | Prompt | What |
|---|---|---|
| A | as served | the current handoff, one call |
| At | tightened | the same call: only the prompt differs |
| Am | as served | the same call, given exactly the seconds At gets: the same time without the prompt change |
| Pj (Tamil), Fj (Hindi) | as served | the plan each language carries |
| Pt (Tamil), Ft (Hindi) | tightened | the same plan: only the prompt differs |
| V9 | as served | joined text phrase by phrase, floor as Fj, and a ceiling at 0.9 of the voice's own rate. The rate is the mean over the voice's free replies of an earlier run, by alignment (`design.VOICE_RATE`: 4.08 and 4.47 for the slow prompts, 5.20 and 4.85 for the controls) |

Two candidates: the carried plan under the tightened prompt (`tight`: Pt / Ft) and V9. Per voice, each against A;
pauses on single replies with the repeats averaged within a reply and a bootstrap over replies, transcripts over all
repeats.

1. **Facts and codes**, as in the third pilot: no more than 2 facts fewer than A on single replies, no more than 1
   fewer on the 15–25 s messages, no more than 1 code fewer spelled exactly.
2. **Unmarked pauses per reply**, arm − A: the upper end of the interval below 0.
3. **Pauses inside a fact**: of the places inside a fact, no larger a share carries a pause than under A (confidently
   placed boundaries, all repeats). The third pilot asked for the paired interval's upper end to be at most 0; with 8
   such places in 80 that failed on width at −0.11 [−0.28, +0.03]. The interval is still printed.

A control voice has few pauses to lose, so it is asked only for no harm: criterion 1, and unmarked pauses per reply,
arm − A, with the upper end of the interval at most +0.10.

**Choice.** A candidate goes on when 1–3 hold in both slow voices and it does no harm in both controls. If both
candidates qualify, the one with the larger mean fall in unmarked pauses over the two slow voices; within 0.25 pauses
per reply of each other, the tightened prompt (it needs no measurement of the voice). If neither qualifies the pilot is
negative and nothing goes on.

**Amendment to the control check (19 Nov 2026, while both pilot jobs were still generating and before any of their
output was read).** The smoke run (191185) recorded what the edit takes out of each prompt: 10 to 17 pauses, 3.6 to
5.4 s, from the `v3_gu_female_*` and `v3_bn_male_*` prompts; 1.3 to 2.2 s from `v3_gu_male_en_*`; and nothing from
the two FLEURS clips, which have no silence over 0.10 s inside them. In a control the candidate `tight` is therefore
the carried plan itself, on the seeds of the second pilot, and that record is known: every fact on single replies,
but 19 against 24 of 27 codes on the longer Tamil messages (`prosody_ta_remedy_02`). Against A it would fail
criterion 1 for a reason that is the plan's and not the prompt's. The same holds for V9, which is that plan with
bounds: in the second pilot the plan with the floor had the same record in that control (43 against 45 of 45 facts on
the 15–25 s messages, 23 against 25 of 27 codes). So in a control both candidates are checked against the carried plan
under the served prompt (Pt − Pj, Ft − Fj; V9 − Pj, V9 − Fj): no harm beyond the plan's own record, which is printed
beside it and stays the plan's known weak spot. In the slow voices both candidates are judged against A, as written.

**What the other arms are for** (reported, not part of the choice). At − A is the prompt-only effect in a single call.
At − Am says whether that effect is the prompt's sound or only the seconds. Pt − Pj / Ft − Fj is the prompt-only
effect inside the plan. Marks with a pause are expected to fall in At, where the prompt no longer shows a pause at a
comma, and to stay in the plan arms, where the pause is the plan's own.

**Not measured here:** whether the voice stays the same speaker under the tightened prompt. Only stretches without
speech leave the prompt, but the prompt gets shorter. That is a question for Part 2's speaker-similarity check and for
listeners.

**Speaker similarity, a diagnostic** (added 19 Nov 2026 while the pilot's two jobs were generating; not a criterion
and not part of the choice). `speaker_check.py` runs Part 2's own measure in Part 2's environment over the finished
clips: ECAPA cosine between a clip and its voice's prompt audio as served, the model Part 2's verify step thresholds
at 0.5. Reported per voice and arm with the paired difference to A, and for each edited prompt against its served
audio. It cannot say that a listener hears the same person. The same measure is taken over the held-out runs
(`confirm_*_v2`, arms A, Pj, Fj, Bj), where the Part 2 speaker's clips are also compared with the enrollment alone,
the reference Part 2's verify step uses; written here before any of those similarities were computed.
After the first table (job 191237) a second reference was added for a voice whose prompt was edited: the edited
audio itself. The served prompt is full of pauses and an embedding is not blind to that, so a clip with fewer pauses
can score lower against it for that reason alone.

**Held-out test, if a candidate goes on.** Fresh replies, written before the pilot's measures are read
(`cases_*_v3`), in the three held-out slow voices: A, the candidate, and its matched control (the same plan under the
prompt as served for `tight`; one call with the same seconds for V9). The same three criteria; "holds for slow
prompts" if they hold in at least two of the three voices in each language.

### Outcome of the fourth pilot (19 Nov 2026)

`prosody_ta_remedy_04` (191195) and `prosody_hi_remedy_04` (191196), judged by `prompt_pilot.py`; the full output is
kept beside the run (`outputs/prosody_research/runs/prosody_ta_remedy_04/prompt_pilot.md`).

| Slow voice | Candidate | 1 facts: single, 15–25 s, codes (arm against A) | 2 unmarked pauses per reply, arm − A | 3 places inside a fact with a pause (arm against A) |
|---|---|---|---|---|
| `v3_gu_female_gu_ta` | tight (Pt) | 61 / 62 of 63; 44 / 40 of 45; 23 / 23 of 27: holds | −2.41 [−3.03, −1.81]: holds | 13/170 against 37/132: holds |
| `v3_gu_female_gu_ta` | V9 | 62 / 62; 45 / 40; 24 / 23: holds | −1.65 [−2.16, −1.14]: holds | 21/114 against 37/132: holds |
| `v3_gu_female_gu_hi` | tight (Ft) | 62 / 63; 43 / 42; 25 / 26: holds | −0.63 [−0.87, −0.38]: holds | 1/119 against 8/80: holds |
| `v3_gu_female_gu_hi` | V9 | 62 / 63; 43 / 42; 26 / 26: holds | −0.49 [−0.78, −0.21]: holds | 5/100 against 8/80: holds |

Both candidates do no harm in both controls (for `tight` the audio is the plan's own, as the amendment said; V9 against
the plan: the same facts and codes, unmarked pauses 0.00 [0.00, 0.00] and −0.03 [−0.16, +0.08]). Both qualify. The
mean fall in unmarked pauses over the two slow voices is 1.52 for `tight` and 1.07 for V9, more than 0.25 apart:
**`tight` goes on to the held-out test.**

What the other arms showed, outside the choice: in one call the tightened prompt halves the marks with a pause (0.50
against 0.96, 0.47 against 0.98) and in Tamil loses facts (56 of 63 against 62; codes 17 of 27 against 23); the served
prompt given the same seconds (Am) keeps its marks (0.95, 0.90) and its facts (61 of 63; 63 of 63) and already loses
most of the unmarked pauses (3.38 → 1.54; 1.14 → 0.63). Inside the plan the tightened prompt has fewer unmarked pauses
than the served one (−1.97 [−2.52, −1.46]; −0.40 [−0.65, −0.16]) and, in Tamil, four spelled codes fewer (23 against
27 of 27).

## Held-out test of the tightened prompt `confirm_*_v3` (declared 19 Nov 2026, after the fourth pilot's choice, before any of its audio)

The second held-out replies (`cases_*_v3`: 12 with facts, 4 without, 3 messages of 15–25 s; committed at `43c116d`,
before the pilot's jobs were submitted), three seeds, in the three held-out slow voices of each language
(`v3_gu_female_en_*`, `v3_gu_male_en_*`, `v3_bn_male_bn_*`).

| Arm | Prompt | What |
|---|---|---|
| A | as served | the current handoff, one call |
| Pt (Tamil), Ft (Hindi) | tightened | the candidate: the plan the language carries |
| Pj (Tamil), Fj (Hindi) | as served | its matched control: the same plan |
| V9 | as served | reported, not judged: the other candidate that qualified in the pilot, with each voice's rate frozen from the first held-out runs (`design.VOICE_RATE`) |

**Rule.** Criteria 1–3 of the fourth pilot, candidate against A, per voice. The tightened prompt **holds for slow
prompts** if they hold in at least two of the three voices in each language. Known before the audio (smoke run
191185): the `v3_gu_male_en_*` prompts are slow in their articulation and have little pause to cut (the edit leaves
their seconds per unit of weight at 0.96 and 0.98 of the served value), so the edit can do little for that voice.

**A fast prompt, reported apart.** The Part 2 speaker's prompt (`member_k_pvcmix_*`) with A, the plan under the
tightened prompt and the plan under the served prompt. No harm from the edit means, against the plan under the served
prompt: the facts and codes of criterion 1, and unmarked pauses per reply with the upper end of the interval at most
+0.10. What the edit takes out of that prompt is recorded in `bind.json`.

**Speaker similarity** (`speaker_check.py`) over the run, as declared for the pilot: a diagnostic, for every voice
against its served prompt and for the Part 2 speaker also against the enrollment alone.

Alignment variant as admitted for these voices (`dual/edges/sum`); no arm is added or dropped after the audio exists.

**Supplement `confirm_*_v3m`** (declared while the two held-out jobs, 191245 and 191252, were generating and before any
of their output was read; reported, not judged by a rule). In the pilot the same-seconds control, Am, was the simplest
arm that worked: one call under the prompt as served, given the seconds the tightened prompt would give it, kept its
comma pauses and its facts and lost more than half of the unmarked pauses. It was a control there, not a candidate, so
nothing written carries it. It is taken to the same held-out replies, voices and seeds in its own table (A again, and
Am), so that the held-out figures exist for it beside the candidate and V9. Arm A must repeat the held-out table's
audio sample for sample; the three criteria are printed for Am with no verdict attached.

### Outcome of the held-out test and of its supplement (19 Nov 2026)

`prosody_ta_confirm_03` (191245) and `prosody_hi_confirm_03` (191252), judged by `prompt_pilot.py --held-out tight`;
the supplement `prosody_ta_confirm_03m` (191256) and `prosody_hi_confirm_03m` (191257), printed by
`prompt_pilot.py --describe Am`. Outputs are kept beside the runs (`held_out_tight.md`, `describe_arms.md`,
`describe_Am.md`). Arm A of the supplement repeats arm A of the held-out table sample for sample (171 of 171 clips in
each language).

| Held-out slow voice | 1 facts: single of 63, 15–25 s, codes (candidate against A) | 2 unmarked pauses per reply, candidate − A | 3 places inside a fact with a pause | 1–3 |
|---|---|---|---|---|
| `v3_gu_female_en_ta` | 62 / 63; 39 / 39 of 39; 16 / 20 of 24: **fails** | −4.25 [−5.40, −3.19]: holds | 24/151 against 77/140: holds | no |
| `v3_bn_male_bn_ta` | 60 / 62; 39 / 36; 16 / 16: holds | −1.00 [−1.48, −0.54]: holds | 14/137 against 20/164: holds | yes |
| `v3_gu_male_en_ta` | 60 / 55; 37 / 38; 15 / 19: **fails** | −1.15 [−1.69, −0.60]: holds | 11/84 against 20/91: holds | no |
| `v3_gu_female_en_hi` | 63 / 63; 51 / 51 of 51; 30 / 30 of 30: holds | −1.88 [−2.44, −1.31]: holds | 7/97 against 22/119: holds | yes |
| `v3_bn_male_bn_hi` | 59 / 63; 46 / 50; 23 / 27: **fails** | −0.38 [−0.63, −0.15]: holds | 0/118 against 1/103: holds | no |
| `v3_gu_male_en_hi` | 63 / 63; 50 / 51; 28 / 30: **fails** | −0.29 [−0.63, +0.04]: **fails** | 3/73 against 5/66: holds | no |

Criteria 1–3 hold in one of three voices in each language where two were needed: **the tightened prompt does not hold
for slow prompts.** The pause criteria hold in five of six voices; it is criterion 1 that fails, on spelled codes in
three voices and on facts and codes in one.

Reported, no rule applied. V9: 1–3 hold in one voice of six (`v3_gu_female_en_hi`). In Tamil it loses more than the
candidate (codes 13, 11 and 15 of 24, where the candidate has 16, 16 and 15 and the current handoff 20, 16 and 19;
facts 283 against 297 of 306). In Hindi it keeps more (facts 337 against 332 of 342) and removes fewer pauses. The same-seconds call Am: criterion 1 fails in five of six
voices (facts on the 15–25 s messages 32 against 39 of 39 and 42 against 51 of 51 in the two `v3_gu_female_en`
voices). The fast prompt: the Part 2 speaker's prompt has 6 and 7 pauses to cut (1.8 and 2.2 s); the edit does no harm
in Hindi (62 / 62, 50 / 50, codes 28 / 26 against the plan under the served prompt; unmarked pauses 0.00 [−0.06,
+0.06]) and in Tamil it fails the check on codes (17 against 19 of 24; facts 60 / 58 and 38 / 39; unmarked pauses
−0.06 [−0.17, +0.04]).

## Fifth stage: time for spelled codes (opened 19 Nov 2026, on the user's go-ahead)

**Question.** Are the spelled codes that every remedy loses lost in the speech, and if so, is it for want of time?
Then: does a time floor for codes inside the phrase plan keep them, for a fast and for a slow prompt, on replies it
was not built on?

**Why.** Findings note, "The next direction". The generator's length rule gives a spelled letter (`T N`, `I D`) 1.2
units of weight with its space, against about 2.8 for a Tamil syllable.

**Inputs.** Every clip of the runs already made (13,804; their request tables, frames, alignments and transcripts),
the same voices, and fresh replies for the test.

**Order of work, and what is exploratory.**

1. *Mining* (`code_time.py`; no audio). For every code in every finished clip: the unit it was generated in (the
   whole reply, or its phrase), the seconds that unit got, the code's share of the unit's text weight, hence the
   seconds the rule implies per code symbol; and whether the recogniser wrote the code exactly. Exploratory: these
   are replies and voices everything else was built and tested on. It can motivate a rule and fix its one number; it
   cannot confirm anything.
2. *The recogniser on codes.* A second recogniser (Whisper large-v3, the one Part 2's verify step uses, in Part 2's
   environment) over the clips that hold a code; its verdicts against Indic-Transcribe's, code by code. And a sheet
   for a person (`code_sheet.py`): the clip, a box for the code heard, nothing else. Delivered with zero entries.
   Agreement between two recognisers is not truth; the sheet is the check that counts.
3. *The test.* Its arms, replies, voices, criteria and choice rule are written in this file before any of its audio
   exists, after steps 1 and 2 have been read.

### Steps 1 and 2: what the clips already made say (19 Nov 2026)

**A second correction to the spelled-code reading.** In Tamil the recogniser often writes letter names together
(`டிஎன்` for *T N*, `ஜிபி` for *G B*). The reading every rule was written with wanted each name as a word of its own
and counted those letters as missing: 295 of 3,737 Tamil codes over all runs (6 of 3,494 Hindi ones), more often in
arms that speak with fewer gaps. `transcript.code_heard(..., split=True)` reads a token that is nothing but names as
those names (tested). "Facts heard" never had the problem: the benchmark judge reads the digits, so every criterion
that used it stands. The declared columns of every transcript table are unchanged; two columns were added
(`codes_split`, `codes_judged`) and every run was measured again. Only `measures/asr.csv` changed, with two
exceptions: `pooled.json` of `prosody_hi_remedy_02` changed its hash with every quoted figure the same, and the
measures of `prosody_ta_smoke_02` (a smoke run from before Amendment 1, quoted nowhere) were regenerated.

Both readings, for every rule that counted codes (`--codes declared|split` on the judging tools):

| Rule | As declared | Names written together counted |
|---|---|---|
| Third pilot, ceilings: voices where 1–3 hold | B40 1, B45 0, Bj 1, Vj 1 of 3: none chosen | B40 1, B45 0, Bj 1, Vj 2 of 3: none chosen |
| Fourth pilot | both candidates qualify; the tightened prompt goes on | the same |
| Held-out test of the tightened prompt | Tamil 1 of 3, Hindi 1 of 3: does not hold | Tamil 2 of 3, Hindi 1 of 3: does not hold |
| The fast prompt, no harm from the edit | Hindi holds; Tamil fails on codes (17 against 19 of 24) | holds in both (Tamil 19 against 19) |

One letter the recogniser misnames in every arm: *H* is written `எய்ட்` ("eight") in 50 of 63 Tamil clips of one
code. The second recogniser hears that code in 40 of 45 clips.

**Mining** (`code_time.py`; output `outputs/prosody_research/code_time.md`, one row per clip and code in
`code_time.csv`): 7,231 (clip, code) pairs in 18 runs, all exploratory.

- Within one kind of voice, a code to which the length rule gives more seconds per symbol is exact more often
  (Hindi, slow prompts: 0.79 under 0.25 s, 0.86 at 0.25–0.30, 0.97 at 0.30–0.35, 0.99 from 0.50; Tamil, slow
  prompts: 0.80, 0.80, 0.83, then 0.89, 0.90 and 0.99).
- The largest single loss is not about time. A code that says a symbol twice in a row, in a plan phrase that is
  mostly that code, loses the repeat: in Tamil 8 of 33 exact where the code is at least 0.7 of its phrase, against
  0.84 to 0.86 in a longer phrase and 0.89 in one call; a code with nothing doubled is exact in 0.95 of such phrases.
  The vehicle number of the second held-out set (`T N, two two, C K, four zero seven one`) in the three slow Tamil
  voices: 23 of 27 in one call, 4 of 27 as a plan phrase, at the same implied seconds per symbol and under either
  prompt.
- For the Part 2 speaker the plan already spells codes better than one call (0.96 against 0.89 in Tamil, 0.97 against
  0.86 in Hindi, over all runs), and more time inside a plan phrase adds nothing that can be measured.

**Second recogniser** (Whisper large-v3 in Part 2's environment, `second_asr.py`). On the first run transcribed, the
Tamil held-out run (213 codes), the two recognisers agree on 0.80 of the codes. On the vehicle number in the slow
voices: 8 of 9 in one call by either; as a plan phrase 4 of 27 by Indic-Transcribe and 1 of 27 by Whisper. The doubled
digit is missing from the speech, not from one recogniser's transcript. The full table is added when the job ends.

*The full table* (`prosody_asr2_01`, 191434; added after the test was declared and submitted, before any of its
output was read; `outputs/prosody_research/runs/prosody_asr2_01/two_recognisers.md`): 1,290 codes in 1,152 single
replies of eight runs.

| | Both exact | Only Indic-Transcribe | Only Whisper | Neither | Agreement |
|---|---:|---:|---:|---:|---:|
| Hindi | 610 | 6 | 9 | 14 | 0.98 |
| Tamil | 505 | 24 | 57 | 65 | 0.88 |
| Tamil without the code with the letter H | 496 | 24 | 9 | 59 | 0.94 |

The vehicle number in the slow voices, exact by Indic-Transcribe / by Whisper: Tamil 23 / 21 of 27 in one call and
4 / 1 of 27 as a plan phrase; Hindi 25 / 26 and 24 / 24 of 27. (Reading Whisper's own output needed one correction
after the first table: it writes a Tamil ending straight onto a code, `4521க்கு`, and the last digit was lost with it.)

### Step 3: the code test `codes_*_v1` (declared 19 Nov 2026, before any of its audio)

What changed against the plan the stage opened with: the test is of a cut rule first and of time second. The mining
says a doubled code is lost when it stands in a phrase of its own, at the same time per symbol; time is tested
beside it.

**The rule under test** (`plan.cut_points(keep_codes=True)`, off by default). A cut is dropped when the phrase on
either side of it would be at least half spelled symbols (by syllables) and says one symbol twice in a row. That code
then stays in one generator call with the words next to it. The words, the marks and every other cut stay.

**Replies** (`cases_*_v4`, 19 per language, written after the mining and before the audio, built around the pattern
on purpose): eight where a doubled code would stand alone under the plan (four at the end of the reply, four at its
start); four twins of those with one digit changed so that nothing is doubled; four with a doubled code inside a long
phrase; three messages of 15–25 s made of them. Not a sample of what agents say.

**Voices and arms**, three seeds: the three slow voices of the held-out tests, the Part 2 speaker's, the FLEURS control.

| Arm | Prompt | What | Voices |
|---|---|---|---|
| A | as served | the current handoff, one call | all five |
| Pj (Tamil), Fj (Hindi) | as served | the plan the language carries | all five |
| Kj | as served | that plan with the keep rule | all five |
| Pt, Ft | tightened | the carried plan | the slow three |
| Kt | tightened | the carried plan with the keep rule | the slow three |
| St | tightened | the carried plan's phrases; a phrase that holds a spelled code gets no fewer seconds than the served prompt would give it | the slow three |

**Rule K (primary), per language.** Kj against the carried plan under the served prompt; codes read with names written
together counted.

- K1. On the replies whose plan the rule changes: the share of their codes spelled exactly, Kj − plan, per reply over
  all five voices and three seeds, bootstrap over replies: the lower end of the interval above 0.
- K2. In no voice does Kj hear more than 2 facts fewer than the plan on single replies, or more than 1 fewer on the
  15–25 s messages (benchmark judge).

The keep rule holds in a language when both do. Reported beside it: the twins and the codes inside a long phrase
(where the rule must change nothing), the marks with a pause (the dropped cut's pause is no longer the plan's), the
unmarked pauses.

**Slow prompts (secondary).** Kt and St, each against A in the three slow voices, by the fourth pilot's three criteria
with two changes written here: codes are read with names written together counted, and the code clause is in
proportion (the arm spells no more than 5 points of the codes fewer than A; every reply of this set holds a code, so
"one code fewer" would be one in sixty-six). An arm holds for slow prompts on these replies when the three criteria
hold in at least two of the three voices in each language. The voices are those of the held-out tests; the replies
are new.

**Smoke** (`smoke_v9`): the vehicle-number reply of the second held-out set, which is not a reply of this test.
Judged by `code_test.py`.

### Outcome of the code test (19 Nov 2026)

`prosody_ta_codes_01` (191463) and `prosody_hi_codes_01` (191465), judged by `code_test.py`; its output is kept beside
the Tamil run (`code_test.md`).

| | Tamil | Hindi |
|---|---|---|
| K1: share of the codes that would stand alone spelled exactly, Kj − plan, over replies | +0.10 [−0.03, +0.26]: **fails** | +0.03 [+0.01, +0.05]: holds |
| K2: facts heard, Kj against the plan, in every voice | **fails** in `v3_gu_male_en_ta` (15–25 s: 26 against 30 of 30) | holds |
| **Keep rule** | **does not hold** | **holds** |
| Those codes exact over the five voices: current handoff / plan / keep rule | 105 / 95 / 107 of 120 | 117 / 115 / 118 of 120 |
| Marks with a pause, plan → keep rule: Part 2 speaker; FLEURS | 1.00 → 0.62; 0.97 → 0.29 | 1.00 → 0.50; 1.00 → 0.94 |
| Slow voices where 1–3 hold: carried plan, keep rule, served seconds, all under the tightened prompt | 1, 1, 1 of 3 | 1, 2, 1 of 3 |

By the rules: the keep rule holds in Hindi (three codes in 120, for half of the Part 2 speaker's comma pauses) and not
in Tamil; neither arm under the tightened prompt holds for slow prompts in both languages. Nothing is carried.

Reported beside it. The plan's loss sits in two of the eight codes, the two with two doubled pairs (`KA 05 MM 2281`,
`ZX 1188 04`): in Tamil 10 of 30 exact under the plan against 21 under the current handoff and 23 with the keep rule;
the other six codes are exact in 85 of 90 under the plan. Under the tightened prompt in the three slow voices, share
of the stand-alone codes exact per reply: the carried plan −0.13 [−0.22, −0.04] against the current handoff in Tamil
and −0.08 [−0.14, −0.04] in Hindi; the keep rule +0.14 [+0.07, +0.22] and +0.07 [0.00, +0.13] against that plan
(level with the current handoff: +0.01 and −0.01); the served seconds +0.15 [+0.08, +0.22] in Tamil and +0.01
[−0.04, +0.07] in Hindi. The keep rule gives no unmarked pauses back (−0.46, 0.00, −0.13 a reply in Tamil; 0.00,
+0.17, 0.00 in Hindi) and loses the comma pause where it joins (marks with a pause −0.25 and −0.33 in the two Tamil
voices with pauses to cut, −0.69 and −0.53 in Hindi); the served seconds keep the comma pauses and give unmarked
pauses back in the voices that had them to lose (+0.46 and +0.65 in Tamil, +0.33 in Hindi).

## Sixth stage: timing written into the generator's grid (opened 19 Nov 2026, on the user's go-ahead)

**Question.** Can the generator be told where each phrase ends and how long the silence after it lasts *inside one
call*, by writing those silences into the grid of audio tokens it fills? If so: does that keep what the phrase plan
gains for the Part 2 speaker (facts heard, a pause at the marks) without what the plan costs (a restart in pitch and
level at every phrase, one call per phrase, a doubled code left alone in a short phrase)? And for a slow prompt, does
it take away the unwritten pauses without the spelled codes?

**Why.** Every arm so far steered the generator from outside: the text, one length for the call, the prompt audio.
The findings say the fault is in how one call divides its length (the same seconds in one call hear 30 of 39 facts on
the Tamil 15–25 s messages of the first held-out set, the plan's separate calls 37), and that the separate calls are
what cost: the next phrase starts 1.4 semitones higher and 1.1 dB louder, a 15–25 s message takes 5.4 s to generate
against 1.7 s, two doubled codes are exact in 10 of 30 clips when alone in a phrase against 21 in one call, and a
slow prompt keeps its gaps.

**What the generator allows** (OmniVoice 0.2.1, `models/omnivoice.py`, read in the reference copy the study keeps
under `outputs/prosody_research/reference/`). A call lays out one sequence: style and text tokens, the prompt's audio
tokens, then `T` frames of 8 audio tokens each, all of them a mask token at the start. `_generate_iterative` runs 32
steps. At each step it predicts every cell and writes the most confident cells among those still masked
(`scores.masked_fill_(sample_tokens != audio_mask_id, -inf)`). A cell that already holds a token is never written,
and the model reads it as context from the first step. The package never uses this: its grid always starts empty.
The study's own loop (`infill.fill`) is that function for one item with two changes: the grid may start partly
filled, and the number of cells written per step is counted over the cells that are empty.

**Three uses of the one loop.**

| Name | Calls | The grid at the start |
|---|---|---|
| held silences | one, with the whole reply's text | each phrase's frames in order, empty; between two phrases the frames of the planned silence, already filled with the codec's tokens for silence |
| left context | one per phrase, with the text up to and including that phrase | everything generated so far and the held silences, filled; the new phrase's frames, empty |
| repair | one | a finished grid with one phrase's frames emptied (and, if asked, more frames put there) |

The control is the same grid with nothing filled: the same text and the same number of frames in one call.

**What does not change.** The spoken words (the joined text of the plan), the phrases and their planned silences
(`delivery.plan`), the frames each phrase gets (what its own call would get), the model, its 32 steps and guidance,
the prompt, and the seed (one per reply, voice and repeat, shared by every arm).

**Inputs.** The development replies, voices, aligner, recogniser and measures of the earlier stages. A third set of
fresh replies (`cases_*_v5`) is written before the pilot's jobs are submitted and is used for nothing before its test.

**Order of work.**

1. *Mechanics* (`smoke_v10`, debug queue; declared below). Read for whether the path works. It chooses no arm for a
   claim.
2. *Pilot* on development replies. Its arms, grid layout, criteria and choice rule are written in this file after the
   smoke run has been read and before any pilot audio exists.
3. *Held-out test* of what the pilot carries, on `cases_*_v5`.
4. *Slow prompts and the code replies*, with the prompt's own pauses cut short.
5. *Repair*: one phrase generated again inside a finished reply, against a new seed for the whole reply.

Each later step is declared here before its audio. GPU: the study's own ceiling in its ledger goes from 24 to 34
hours on the user's go-ahead of 19 Nov 2026 (21.09 accounted before this stage).

### Step 1: mechanics, `smoke_v10` (declared 19 Nov 2026, before any of its audio)

**Replies and voices**, one seed: a development reply of several phrases (`ta05`, `hi05`) in the Part 2 speaker's
voice and in the slow development prompt (`v3_gu_female_gu_*`); a development message of 15–25 s (`ta_mid1`,
`hi_mid1`) and the vehicle-number reply of the second held-out set (`tc09`, `hc09`; already read in two tests) in the
Part 2 speaker's voice.

| Arm | Calls | What |
|---|---|---|
| A | one | the current handoff |
| Pj (Tamil), Fj (Hindi) | one per phrase | the plan the language carries |
| S1 | one | the joined text in a grid as long as H1's, nothing filled (the control) |
| H1 | one | held silences: each phrase's own frames; between two phrases the plan's silence, 0.30 s after a comma-class mark and 0.50 s after a sentence mark (8 and 13 frames of 40 ms) |
| H2 | one | as H1 with short holds, 0.2 s less each (3 and 8 frames): the two phrases' own quiet edges are left to make up the rest, as they do in a call of their own |
| L1 | one per phrase | left context, in H1's grid |

Silence tokens: what the codec writes for digital silence, the same silence the plan's joins are made of.

**What is checked.**

1. *The loop is the package's.* With nothing filled, `infill.fill` returns the tokens `_generate_iterative` returns
   for the same seed and length, and returns them again on a repeat. In `bind`; the job stops when it does not hold.
2. *Silence in tokens.* `bind` records the codec's frames for digital silence (how many different ones among 40, and
   the level they decode to). From the grids the job keeps: in the frames arm A itself leaves silent, how often the
   model wrote the codec's silence frame.
3. *A held silence stays where it was put.* (a) At the end the held cells are unchanged and no cell is left masked
   (in the job; it stops otherwise). (b) The held frames decode to silence: their level at least 35 dB under the
   clip's speech level, leaving out the first and the last held frame (the codec decodes a frame together with its
   neighbours). (c) By forced alignment the words stay on their own side: the measured silence at a held mark is at
   least 150 ms.
4. *Read, with no rule:* the silence at held marks under each layout, the speaking rate, the facts and codes the
   recogniser writes, pitch and level across the cuts, generation seconds.

**Stop rule.** If 1 fails the stage waits until the loop is right. If 3b or 3c fails at more than one held silence in
ten, the silence frames are taken from a pause the model itself wrote under the same prompt and the smoke is run once
more. If that fails too, held silences are dropped and only left context goes to the pilot. If left context does not
keep its held silences either, the stage ends there and is reported as negative.

### What the first smoke showed (`prosody_smoke_10`, 191791), and a second one, `smoke_v11` (declared 19 Nov 2026, before any of its audio)

The four checks, on 48 clips (`grid_check.py`; its output is beside the run, `measures/grid_check.md`):

1. *The loop is the package's:* holds. With nothing filled, 243 and 207 frames came out token for token as
   `_generate_iterative` writes them, and again on a repeat.
2. *Silence in tokens.* The codec writes digital silence as four frames that differ in three of the eight layers,
   and they decode to a peak of −84 dBFS. The model does not use them by itself: of the 238 frames arm A leaves
   silent in its eight clips, none is one of those frames and none has their first-layer code.
3. *A held silence stays where it was put:* holds as written. No clip stopped the job; all 60 held silences decode
   89 to 95 dB under the clip's speech level; of the 36 held marks aligned on both sides, 35 have a silence of 150 ms
   or more (the other is in `tc09`, H2, Part 2 speaker).
4. *Read.* Below.

**A failure the checks did not name: a hold of digital silence spreads.** Under the Part 2 speaker's prompt the model
goes on writing silence around a hold. In H1 it wrote 147 silent frames of its own per Tamil clip and 60 per Hindi
clip (arm A: 22 and 12; the control S1: 34 and 16), 82 and 86 in 100 of them with the codec's first-layer silence
code that it never writes in arm A. Whole phrases are not spoken: 4 of 10 phrases in Tamil and 2 of 10 in Hindi have
four fifths of their frames silent, the recogniser hears 1 of 5 and 2 of 5 facts (the plan: 4 and 5), and what
speech there is runs at 16.6 and 9.2 syllables a second. Not one held mark of the Tamil H1 clips could be aligned.
Short holds (H2) do it less: 1 of 10 and 0 of 10 phrases silent, 2 of 5 and 5 of 5 facts. In the slow prompt no grid
arm loses a fact (3 of 3 each in the one reply; the plan hears 2 of 3 in Tamil).

**Left context works as a mechanism.** L1 speaks every phrase (0 of 10 silent in both languages), hears what the plan
hears (4 of 5 and 5 of 5 facts) at the plan's rate (6.7 and 6.1 syllables a second against 6.6 and 6.3), and its
first audio is ready as fast (0.98 and 0.92 s). Its pauses are long: a median of 0.82 s (Tamil) and 0.70 s (Hindi)
at marks where 0.32 s was held, because the hold is followed by 0.1 to 0.4 s more of the same silence and then by
the phrase's own quiet opening. On the vehicle-number reply it gets the code wrong, as the plan does in that seed
(it drops `T N two two` in Tamil and `C K` in Hindi; the plan says a wrong digit and an extra letter); every one-call
arm spells it.

By the letter of the stop rule nothing failed (one held mark in 36). But H1 as declared cannot be used for the Part 2
speaker, for a reason the rule did not foresee, so its first branch is taken: holds made of a pause the model itself
wrote. Two other things the token picture suggests are tried beside it.

**Second smoke, `smoke_v11`.** The same replies, voices and seed. A, the carried plan and S1 are asked for again (the
same clips), and:

| Arm | Calls | What |
|---|---|---|
| H3 | one | as H1, each hold made of a pause the model itself wrote under the same prompt |
| H4 | one | as H3 with short holds (3 and 8 frames) |
| H5 | one | as H1 (digital silence), and the codec's first-layer code for digital silence may be written nowhere outside the holds (a third change to the loop, off in every other arm) |
| L0 | one per phrase | left context with no hold: a phrase's frames follow the last phrase's directly, and whatever silence stands between them is the model's own |
| L3 | one per phrase | left context with short holds made of the model's own pause |

*The model's own pause.* For each voice eight calibration clips are generated first (the development replies with no
fact, current handoff, generator defaults, a seed of their own, as in the third pilot). Its pause is the longest run
of frames at least 35 dB under the clip's speech level that touches neither end of its clip, less its first and its
last frame; when no clip has such a run of three frames beyond those two, the longest run at a clip's end. A hold
repeats those frames in order. What was taken is kept in `own_pause.json`.

**Checks.** 1 to 3 as before, and the failure now has a number:

4. *Every phrase is spoken.* No phrase has four fifths of its frames silent.

**What goes to the pilot**, judged on the Part 2 speaker's clips of both languages (three replies each):

- A one-call arm (H3, H4, H5) goes on when 3b and 4 hold in every clip and 3c at nine held marks in ten of those
  aligned. If more than one does: the one whose median silence at the held marks is nearest the plan's (0.30 s after
  a comma-class mark). If none does, held silences in one call are dropped.
- A left-context arm (L0, L3) goes on when 4 holds in every clip (and 3b, 3c for L3). If both do: the one with more of
  the plan's marks followed by a silence of 150 ms or more; if level, L0, which holds nothing.
- If no arm goes on, the stage ends there and is reported as negative.

The pilot's own arms, criteria and choice rule are then written here before any of its audio.

### What the second smoke showed (`prosody_smoke_11`, 191821)

96 clips (64 replies, 32 calibration clips), read with `grid_check.py`; Part 2 speaker, three replies per language,
one seed. Nothing here is a comparison of remedies.

| Arm | Phrases left silent, Tamil / Hindi | Silent frames the model wrote per clip (A: 22 / 12) | Held marks with 150 ms or more, of those aligned | Median silence at the held marks | Facts heard, of 5 / 5 (A 4 / 4, plan 4 / 5) | Generation of a clip (s) |
|---|---|---|---|---|---|---|
| H3, own pause, full holds | 0 of 10 / 0 of 10 | 12 / 20 | 12 of 13 | 0.47 s | 5 / 5 | 1.3 / 1.2 |
| H4, own pause, short holds | 0 of 10 / 0 of 10 | 21 / 17 | 13 of 13 | 0.42 s | 3 / 5 | 1.3 / 1.2 |
| H5, digital silence, its code barred elsewhere | 1 of 10 / 1 of 10 | 71 / 40 | 6 of 6 | 0.80 s | 2 / 2 | 1.3 / 1.2 |
| L0, left context, no hold | 0 of 10 / 0 of 10 | 23 / 23 | (no holds; 13 of 13 plan marks have a pause) | 0.59 / 0.45 s at the marks | 3 / 4 | 3.8 / 3.4 |
| L3, left context, short own-pause holds | 0 of 10 / 0 of 10 | 27 / 14 | 12 of 12 | 0.50 s | 4 / 5 | 3.9 / 3.4 |

- **A hold made of the model's own pause does not spread.** The pauses taken are six and seven frames from inside a
  calibration clip of each Part 2 prompt (15 and 18 for the slow prompts), every frame different; the holds decode
  41 to 53 dB under the speech level (medians per voice and arm). Under them the model writes about as much silence
  of its own as in the same grid with nothing filled (S1: 34 and 16 frames a clip) and speaks every phrase.
- **Barring the code does not end it.** With the codec's first-layer silence code barred outside the holds the model
  writes the silence with other codes: fewer silent frames than H1 in the first smoke (71 and 40 a clip against 147
  and 60), and still a phrase unspoken in each language (H1: 4 and 2 of 10). What it reacts to is digital silence
  in the grid, not one token. (As first written this read "does nothing"; corrected 20 Nov 2026.)
- **The grid does not decide where the words go.** In `tc09` the first phrase is finished 1.1 s before its frames run
  out, the model goes straight on, and the hold falls inside the vehicle number: after `வண்டி எண் T N` in H3 (the one
  held mark in 13 without its silence) and after `T N two two` in H4, where the comma got a pause of the model's own.
  The frames come from the length rule, which gives Tamil number words more time than the model takes and a spelled
  code less; in one call the model moves that time itself (the code is exact in both arms, and wrong in the plan and
  in both left-context arms), and the hold stays where the rule put it. K3 below counts this.
- All checks 1 to 4 hold for H3, H4, L0 and L3; H5 fails 4.

By the tie-breaks written with that smoke, H4 (0.42 s against 0.47 s) and L0 (level on marks) would go on alone.
**Those two tie-breaks are set aside here, before any pilot audio.** They looked only at the silence, on 13 marks,
while the same clips heard 3 of 5 Tamil facts under H4 against 5 of 5 under H3. Choosing between arms that pass is
what a pilot with three seeds is for, so all four arms that passed the mechanics go to it and its own rule chooses.

### Step 2: the pilot, `grid_ta_v1` and `grid_hi_v1` (declared 19 Nov 2026 after both smokes were read, before any of its audio)

**Replies, voices, seeds.** The development replies of 5 to 25 s (13 with facts, 8 without, 3 messages of 15–25 s per
language; 20 of the Tamil and 18 of the Hindi ones have more than one phrase, the rest are one call in every arm),
three seeds, in the Part 2 speaker's voice and in the FLEURS control. Eight calibration clips per voice first.

| Arm | Calls | What |
|---|---|---|
| A | one | the current handoff |
| Pj (Tamil), Fj (Hindi) | one per phrase | the plan the language carries (*P* below) |
| S1 | one | the joined text in H3's grid with nothing filled |
| H3 | one | the plan's silences held, made of the voice's own pause: 8 frames after a comma-class mark, 13 after a sentence mark |
| H4 | one | the same with 3 and 8 frames |
| L0 | one per phrase | left context, no hold |
| L3 | one per phrase | left context, holds of 3 and 8 frames of the voice's own pause |

*The voice's own pause*, as in the second smoke, with one more fallback written before this audio (the FLEURS Tamil
clips of the diagnosis have no silence longer than six frames): when a voice has no silence of five frames anywhere
in its calibration clips, its longest silent run is taken whole, edges and all, and the record says so.

**Criteria** for a candidate *X* in the Part 2 speaker's voice, per language. Single replies: repeats averaged
within a reply, intervals by bootstrap over replies. Transcripts over all repeats; codes read with names written
together counted.

- K1. *What the plan gains is kept.* Facts heard: on single replies *X* no more than 2 fewer than *P*; on the
  15–25 s messages no more than 1 fewer than *P* and not fewer than A. Spelled codes exact, all lengths: no more than
  1 fewer than *P*.
- K2. *The marks.* Share of written marks followed by a pause, *X* − A: the lower end of the interval above 0.
- K3. *No new pauses.* Unmarked pauses per reply, *X* − A: upper end at most +0.15. Pauses inside a fact, *X* − A:
  upper end at most +0.10. (The bars the plan itself had to pass.)
- K4. *Every phrase is spoken.* A phrase with four fifths of its frames silent in no more than one clip in a hundred.
- K5, for a left-context arm only. *Continuity.* The rise in pitch after a comma-class cut of the plan (`pitch.py`,
  "reset", semitones), *X* − *P*: the upper end of the interval below 0. A left-context arm costs what the plan
  costs, so it is carried only for this.

In the FLEURS control, no harm against the plan: K1's fact and code clauses against *P*, and unmarked pauses per
reply, *X* − *P*, upper end at most +0.15.

**What is carried to the held-out test** (`cases_*_v5`), the same arm in both languages:

- *One call*: the arm among H3 and H4 for which K1 to K4 hold for the Part 2 speaker in both languages, with no harm
  in both controls. If both do: the one that hears more facts over all development replies of both languages in the
  Part 2 speaker's voice; if level, H4.
- *Left context*: the arm among L0 and L3 for which K1 to K5 hold likewise. If both do: more facts as above; if
  level, L0.
- If neither kind has such an arm, the pilot is reported as negative, and what is left of the stage (slow prompts,
  repair) is written again here before any further audio.

**Reported with no rule:** *X* − S1 (the same grid with and without its holds), seconds to generate a clip and to the
first audio, pitch and level across the plan's cuts for every arm, the silence at the marks, the speaking rate, and
Part 2's speaker-similarity measure over the pilot's clips.

### Mining while the pilot generated: where one call reaches each comma (`grid_shares.py`; no audio; before any pilot output was read)

The second smoke showed a hold falling inside a vehicle number because the phrase before it was finished early. How
often could that happen? From clips already made: 569 one-call clips of the Part 2 speaker (arms A and S1 of every
run up to `prosody_smoke_11`) and the 895 cuts of the carried plan in them whose two neighbouring words are
confidently aligned. For each cut: the time at which the model, left alone, passes it, against where a held silence
would stand if the clip's time were divided among the phrases in one of four ways. The fourth way gives each phrase
seconds by what its words are; those seconds were fitted on the three exposed held-out sets (135 Tamil and 148 Hindi
clips) and are tried on the development replies, which the fit never saw.

| Development replies: the clip's time divided by | Tamil, 293 cuts: a word on the wrong side / the cut inside a fact | Hindi, 190 cuts |
|---|---|---|
| the frames the length rule gives each phrase as a call of its own (what H3 and H4 do) | 0.58 / 0.140 | 0.36 / 0.111 |
| text weight under that rule | 0.36 / 0.092 | 0.27 / 0.021 |
| syllables | 0.40 / 0.078 | 0.36 / 0.021 |
| seconds per unit of four word classes | 0.32 / 0.041 | 0.34 / 0.021 |

Fitted seconds per unit, Tamil and Hindi: a native-script syllable 0.137 and 0.141; a syllable of an English word
0.209 and 0.152; a syllable of a number word inside a fact 0.133 and 0.144; a spelled symbol of a code 0.215 and
0.216. A spelled symbol takes about one and a half times a native syllable. The length rule gives it 1.2 units of
weight with its space against about 2.8 for a Tamil syllable: less than half, for something that takes half again
as long. Next to a spelled code the rule's division would put the cut inside a fact in 25 of 52 Tamil cuts.

Two limits. These clips had no hold in them; with a hold in the grid the model moves its phrase ends towards it (in
the second smoke 12 of 14 holds of H3 stood on their mark, where this table would say about half), so the rates
overstate what a hold does and only order the ways of dividing. And it is one speaker's two prompts.

What it is for: the frames of a grid can be divided by these class seconds with the total unchanged
(`design.class_shares`, `grid["shares"]`; `CLASS_SECONDS` is frozen in `design.py`). No table uses that yet. If the
pilot's one-call arms fail on pauses inside facts, that division is the next arm, declared before its audio.

### Outcome of the pilot (19 Nov 2026)

`prosody_ta_grid_01` (191822) and `prosody_hi_grid_01` (191823), judged by `grid_pilot.py`; its output is kept beside
the Tamil run (`grid_pilot.md`). Part 2 speaker, development replies, three seeds; *P* is Pj in Tamil and Fj in Hindi.

| | Tamil: H3 | H4 | L0 | L3 | Hindi: H3 | H4 | L0 | L3 |
|---|---|---|---|---|---|---|---|---|
| K1 facts on single replies, against *P* (61 and 62 of 63) | 57: **fails** | 57: **fails** | 60 | 61 | 63 | 63 | 63 | 63 |
| K1 facts on 15–25 s messages, against *P* (45 and 45 of 45; A 35 and 42) | 41: **fails** | 38: **fails** | 43: **fails** | 42: **fails** | 45 | 45 | 44 | 45 |
| K1 codes exact, against *P* (27 and 27 of 27) | 24: **fails** | 23: **fails** | 27 | 25: **fails** | 27 | 27 | 26 | 27 |
| K2 marks with a pause, arm − A | +0.42 [+0.23, +0.61] | +0.44 [+0.26, +0.64] | +0.37 [+0.20, +0.54] | +0.45 [+0.27, +0.64] | +0.47 [+0.30, +0.64] | +0.47 [+0.30, +0.64] | +0.40 [+0.24, +0.57] | +0.47 [+0.30, +0.64] |
| K3 unmarked pauses per reply, arm − A, upper end at most +0.15 | +0.21: **fails** | +0.19: **fails** | +0.16: **fails** | +0.13 | 0.00 | +0.05 | +0.05 | +0.14 |
| K3 pauses inside a fact, arm − A, upper end at most +0.10 | +0.08 | +0.08 | +0.13: **fails** | +0.22: **fails** | 0.00 | 0.00 | 0.00 | 0.00 |
| K4 clips with a phrase left silent | 0 of 60 | 0 of 60 | 0 of 60 | 0 of 60 | 0 of 54 | 0 of 54 | 1 of 54: **fails** | 0 of 54 |
| K5 rise in pitch after a comma, arm − *P* (st) | | | −0.57 [−1.09, −0.09] | −0.21 [−0.72, +0.29]: **fails** | | | +0.04 [−0.24, +0.33]: **fails** | −0.24 [−0.51, +0.02]: **fails** |
| FLEURS control: no harm against *P* | **fails** (unmarked +0.08 [+0.02, +0.16]) | **fails** (facts 60 against 63; unmarked) | holds | holds | **fails** (unmarked +0.16 [0.00, +0.33]) | **fails** (+0.13 [−0.02, +0.29]) | **fails** (+0.09 [−0.02, +0.20]) | **fails** (+0.11 [+0.04, +0.20]) |

**By the rule nothing is carried: the pilot is negative.** No arm passes in both languages and both controls. H3 and
H4 pass every criterion for the Part 2 speaker in Hindi and fail K1 and K3 in Tamil; every arm fails the no-harm
check in the Hindi control.

What the tables say beside the rule (reported; `grid_pilot.md`):

- **One call with held silences puts the pauses at the marks**, in both languages (H3: 0.98 and 1.00 of the marks
  against 0.49 and 0.53 for the current handoff; the same grid with nothing held, S1: 0.67 and 0.82), in one call's
  time (a 15–25 s message in 1.8 and 1.5 s; the plan 5.3 and 5.1 s).
- **In Hindi it hears what the plan hears** (63 of 63, 45 of 45, codes 27 of 27; the plan 62, 45, 27; the current
  handoff 60, 42, 24), and all 105 of its held silences stand on their mark.
- **In Tamil it does not.** Single replies: 57 of 63, what the current handoff hears (the plan 61). Longer messages:
  41 of 45, between the current handoff's 35 and the plan's 45. Codes 24 of 27 (25; 27). Of its 103 held silences 9
  have a word on the wrong side and 5 stand inside a fact. The same grid with nothing held hears exactly what the
  current handoff hears (57 and 35): the frames alone do nothing; the holds bring back six of the plan's ten facts on
  the longer messages and none on the single replies.
- **Left context hears nearly what the plan hears** in both languages (Tamil 60 and 61 of 63, 43 and 42 of 45; Hindi
  63 of 63, 44 and 45 of 45; the plan 61 and 45, 62 and 45), every hold on its mark. In Tamil L0's pitch rises 0.57 st less after a comma than under the
  plan and the level step is 0.8 dB smaller; in Hindi neither moves by more than its interval. It costs more than
  the plan (7.3 s against 5.3 s; 6.2 s against 5.1 s): each call carries everything said so far.
- **One call restarts less than the plan.** H3 − *P*, rise in pitch after a comma: −0.65 st [−1.12, −0.16] in Tamil
  (level step 1.0 dB smaller), −0.23 st [−0.45, −0.01] in Hindi.
- **In the control a hold does not take other pauses away.** The FLEURS prompts leave frames to spare; one call with
  holds pauses at the marks (0.98 of them) and keeps the pauses it makes elsewhere (0.30 a reply in Hindi against
  0.19 under the plan).

### Step 2b: the grid divided by what the words are, `grid_ta_v1b` and `grid_hi_v1b` (declared 19 Nov 2026 after the pilot was read, before any of its audio)

One refinement, one change. The mining named it for a failure on pauses inside facts; the pilot's Tamil failure was
on facts and on unmarked pauses, with 5 held silences of 103 inside a fact, so the condition written there is not met
as worded. It is tried anyway, because a hold with a word on its wrong side (9 of 103) *is* an unmarked pause and may
cost the fact it cuts (`ta07`, `ta_mid3`), and nothing else the pilot showed points to a single change.

| Arm | What |
|---|---|
| A, *P* | as in the pilot (asked for again: the same clips) |
| H3 | as in the pilot (the same clips) |
| H6 | H3, with the reply's frames divided among its phrases by `CLASS_SECONDS` and not by the length rule; the total, the holds, the prompt and the seed are H3's |

The same replies, voices, seeds and calibration clips. **Criteria:** K1 to K4 for H6 exactly as written for H3, and
no harm in the FLEURS control. **Carried to the held-out test:** H6, when K1 to K4 hold for the Part 2 speaker in
both languages and it does no harm in both controls. **Reported:** H6 − H3 on where the held silences fall, on facts
and on unmarked pauses.

If H6 is not carried, held silences in one call are not offered in place of the plan. What is then left of the
stage is written here before any further audio.

### Step 5: repair, `repair_v1` (declared 19 Nov 2026 while the supplement was generating, before any of its own audio)

It does not depend on the supplement and is declared now. **Question.** When a finished one-call reply has lost a
fact, does generating again only the phrase that held it, with every other frame of the reply held, bring the fact
back more often than a new seed for the whole reply? The diagnosis found that a new seed does not: it gets the same
frames.

**The clips mended** (`repair_plan.py`, frozen in `repairs_v1.json` before any repair audio): every clip of the
pilot in the Part 2 speaker's voice whose transcript misses a fact, from two arms. From the current handoff (A): 17
of the 18 such clips, 11 Tamil and 6 Hindi, of 9 replies (one could not be matched frame for frame to its returned
waveform). From H3: all 7, Tamil. **The trigger is an oracle**: the recogniser that judges the result also chose the
clips. A voice system's verify step would choose with its own recogniser; this asks what a repair can do when the
trigger is right.

**The frames emptied.** For each missed fact, the phrase of the carried plan that holds it; in the finished grid, the
frames between the nearest confidently aligned word before that phrase and the nearest one after it (where words were
dropped their neighbours are often not placed; in 9 of 24 clips the span takes in a few words of the next phrase or
the one before, and they are spoken again with it). In 4 current-handoff clips the reply is one phrase and the span
is the whole grid: a repair there is a new call, and they are reported apart.

| Try | What | Seeds |
|---|---|---|
| R1 | the span emptied and filled again, the same number of frames | two new ones |
| R2 | the same with room: as many frames as the words in the span would get as a call of their own, when that is more | the same two |
| N | the whole reply once more in one call with the same new seed (what a voice system can do today); for current-handoff clips | the same two |

The reply's text, the prompt and the settings are the mended clip's. Beside them, from the pilot: the plan's clip of
the same reply and seed.

**Rule.** On current-handoff clips whose span is part of the reply (13 clips of 6 replies), both languages together:
the share of tries in which every fact is heard, R2 − N, tries averaged within a clip and clips within a reply,
bootstrap over replies: the lower end of the interval above 0. Six replies make a wide interval; the counts are
given whatever it says. **Reported:** R1 − N and R2 − R1 (the frames against the room), the missed facts that came
back, facts that had been heard and are lost, seconds of the reply and seconds to generate, each language, the four
whole-reply clips, and the H3 clips mended (R1, R2).

Nothing here says the mended reply sounds like one utterance: the seam is in the audio and nobody has listened.

### Outcome of the supplement (19 Nov 2026)

`prosody_ta_grid_02` (191857) and `prosody_hi_grid_02` (191858), judged by `grid_pilot.py --candidates H3 H6` (output
beside the Tamil run). H3's figures are the pilot's to the last digit: the same clips came out again.

| Part 2 speaker | Tamil: H3 | H6 | plan | Hindi: H3 | H6 | plan |
|---|---:|---:|---:|---:|---:|---:|
| Facts heard, single replies (of 63) | 57 | 59 | 61 | 63 | 63 | 62 |
| Facts heard, 15–25 s messages (of 45) | 41 | 43 | 45 | 45 | 44 | 45 |
| Codes exact (of 27) | 24 | 25 | 27 | 27 | 26 | 27 |
| Marks with a pause | 0.98 | 0.95 | 0.95 | 1.00 | 0.90 | 0.95 |
| Unmarked pauses per reply | 0.19 | 0.24 | 0.05 | 0.00 | 0.02 | 0.03 |
| Held silences on their mark | 94 of 103 | 99 of 106 | | 105 of 105 | 101 of 104 | |
| Held silences inside a fact | 5 | 1 | | 0 | 0 | |
| Clips with a phrase left silent | 0 of 60 | 2 of 60 | | 0 of 54 | 2 of 54 | |

**H6 is not carried.** In Tamil K1 fails (43 against 45 on the longer messages, codes 25 against 27), K3 fails
(unmarked pauses against A, upper end +0.18; inside a fact, upper end +0.17) and K4 fails; in Hindi K4 fails; both
controls fail on unmarked pauses against the plan (+0.18 [+0.06, +0.33] and +0.22 [+0.04, +0.42]). By the rule
written with it, **held silences in one call are not offered in place of the plan.**

What it showed. The division does what the mining said for the codes: held silences inside a fact go from 5 to 1
for the Part 2 speaker in Tamil and from 4 to 0 in the FLEURS control, where all 108 stand on their mark. And it
starves what the fit never weighed: every one of the four clips with a phrase left silent is a one-word greeting
(`வணக்கம்!`, `नमस्ते!`) given 14 or 15 frames where the length rule gives 31 or 32. The rule's allowance for a short
text is doing real work, and a division by word class would need one of its own. That is one more thing fitted on
development replies; the line was drawn before this audio and it is not pursued.

**What is left of the stage, written before any further audio.**

- No held-out test of a one-call replacement for the plan: nothing was carried. `cases_*_v5` are not used for it.
- Step 5, repair, as declared above.
- Step 4, slow prompts, written again below: the pilot changed what is expected of it.

### Step 4, written again: a slow prompt with its pauses cut short and held silences, `gridslow_ta_v1` and `gridslow_hi_v1` (declared 19 Nov 2026, before any of its audio)

**Why it is still worth a pilot.** For slow prompts the best measured arm is the plan under the tightened prompt
(fourth pilot and its held-out test): three unmarked pauses in five go, and spelled codes go with them, because a
short phrase is generated on its own. The tightened prompt in one call keeps what a short phrase loses and loses the
comma pauses (0.50 and 0.47 of the marks on the development replies) and, in Tamil, facts (56 of 63 against 62).
Held silences give one call its comma pauses back. The grid pilot adds two things. A hold does not take other pauses
away (the FLEURS control), so here it is tried under the prompt that does. And one call under a fast prompt loses
Tamil facts that the plan keeps; a tightened prompt is a faster prompt, so the same may happen. The pilot says.

**Replies, voice, seeds.** The development single replies (13 with facts, 8 without), three seeds, the slow
development prompt of each language (`v3_gu_female_gu_*`, the voice of the fourth pilot). The messages of 15–25 s
are left out: under a slow prompt they run past 30 s, where the package generates in chunks and a grid arm would
not. Eight calibration clips under each prompt, served and tightened; a hold is made of a pause the model wrote
under the prompt it is used with.

| Arm | Prompt | Calls | What |
|---|---|---|---|
| A | as served | one | the current handoff |
| At | tightened | one | the current handoff (the fourth pilot's arm) |
| Pt (Tamil), Ft (Hindi) | tightened | one per phrase | the carried plan: the best measured so far |
| H3 | as served | one | held silences |
| Ht | tightened | one | held silences |

**Criteria** for Ht, per language; single replies, repeats averaged within a reply, bootstrap over replies, codes
read with names written together counted:

1. *Facts and codes*, against A: facts heard no more than 2 fewer; codes exact no more than 1 fewer.
2. *Unmarked pauses* per reply, Ht − A: the upper end of the interval below 0.
3. *Pauses inside a fact*: the share of places inside a fact with a pause no larger than A's.
4. *The marks*: share of written marks followed by a pause, Ht − At: the lower end of the interval above 0.
5. *Every phrase is spoken*: a phrase left silent in no more than one clip in a hundred.

1 to 3 are the fourth pilot's; 4 is what the holds are for; 5 is this stage's.

**Carried**, language by language (the plan itself is carried that way): Ht goes to a held-out test in the three
held-out slow voices of a language, on `cases_*_v5`, when 1 to 5 hold in that language. **Reported:** Ht against
Pt | Ft on codes, unmarked pauses and seconds to generate; H3 against A (what the holds do with the prompt as
served); where the held silences fall.

### Outcome of the repair step (19 Nov 2026)

`prosody_repair_01` (191895; moved from the debug queue to the standard one while it waited), 110 clips, judged by
`repair_report.py` (output beside the run). **The rule does not hold.**

| Current-handoff clips whose span is part of the reply: 13 clips of 6 replies, 16 facts missed, two tries each | Every fact heard | Missed facts back | Facts that had been heard and are lost |
|---|---:|---:|---:|
| R1, the span filled again in the same frames | 4 of 26 | 12 of 32 | 3 |
| R2, the same with room | 11 of 26 | 21 of 32 | 5 |
| N, a new seed for the whole reply | 8 of 26 | 20 of 32 | 19 |
| the plan's clip of the same reply and seed (from the pilot) | 13 of 13 | | |

R2 − N in the share of tries with every fact heard: +0.07 [−0.22, +0.36] over six replies. R2 − R1: +0.26 [+0.10,
+0.43]. The seven H3 clips mended: 9 of 14 tries with every fact heard under R1 and under R2 (the plan 7 of 7).

- **A new seed trades one loss for another.** The 16 missed facts have 32 chances to come back (two tries) and do in
  20, and 19 facts that had been heard are lost: every fact is there in 8 tries of 26. That is the diagnosis's
  point, now counted.
- **A repair in the same frames does not fit** what did not fit before (4 of 26). With room it brings back as many
  facts as a new seed and loses 5 where the seed loses 19, and it is still under half (11 of 26).
- **The plan hears every fact in all 13** of the same replies and seeds. When a reply has lost a fact, what is
  measured to bring it back is the reply phrase by phrase.

*A fault found in the report before these figures.* Its first version read each try's facts from the repair run's
own table, where a message of 15–25 s has no facts of its own: it takes them from the single replies it is made of,
and those were not among the repair run's replies. Every message then counted as heard in full (20, 21 and 20 of 26).
The report now judges a try against the pilot's table. The repair run's `measures/asr.csv` still has that
undercount for the messages and is not what the figures above come from.

### Outcome of the slow-prompt pilot (19 Nov 2026)

`prosody_ta_gridslow_01` (191907) and `prosody_hi_gridslow_01` (191908), judged by `grid_slow.py` (output beside the
Tamil run). Slow development prompt, 21 single replies, three seeds.

| | Tamil: A | At | Pt | H3 | Ht | Hindi: A | At | Ft | H3 | Ht |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Facts heard (of 63) | 62 | 56 | 61 | 62 | 63 | 63 | 61 | 62 | 63 | 63 |
| Codes exact (of 15) | 15 | 10 | 13 | 15 | 15 | 15 | 13 | 15 | 15 | 15 |
| Marks with a pause | 0.96 | 0.50 | 1.00 | 0.96 | 0.95 | 0.98 | 0.47 | 0.98 | 1.00 | 1.00 |
| Unmarked pauses per reply | 3.38 | 1.38 | 0.97 | 3.49 | 1.40 | 1.14 | 0.37 | 0.51 | 1.16 | 0.46 |
| Places inside a fact with a pause | 37/132 | 15/157 | 13/170 | 39/134 | 21/170 | 8/80 | 1/80 | 1/119 | 2/87 | 2/111 |
| Seconds to generate a reply | 1.22 | 1.08 | 2.04 | 1.24 | 1.10 | 1.16 | 1.06 | 1.95 | 1.18 | 1.08 |

**Ht: all five criteria hold in both languages; it is carried to the held-out test in both.** Unmarked pauses
against A: −1.98 [−2.52, −1.48] a reply in Tamil and −0.68 [−0.92, −0.46] in Hindi. Marks with a pause against At:
+0.36 [+0.10, +0.58] and +0.52 [+0.36, +0.67]. No phrase left silent in 51 and 45 clips.

- **The holds give the tightened prompt back what it loses in one call**: the comma pauses, and with them the facts
  and the codes (Tamil 63 facts and 15 codes against 56 and 10).
- **With the prompt as served the holds change neither the pauses nor the facts** (H3 against A: unmarked pauses
  +0.11 [−0.32, +0.54] and +0.02 [−0.18, +0.22]), as in the control of the grid pilot; a reply is 0.44 s [0.27,
  0.65] and 0.46 s [0.23, 0.72] longer. It is the prompt that takes the pauses away and the holds that keep the
  commas.
- **Against the plan under the same prompt** (the best measured before): Ht keeps the codes the plan loses in Tamil
  (15 against 13), takes one call (1.1 s against 2.0 s), and leaves more unmarked pauses in Tamil (+0.53 [+0.16,
  +0.92] a reply; Hindi −0.07 [−0.29, +0.16]).
- In Tamil 7 of 64 held silences are off their mark, 5 inside a fact (two code replies). The share of places inside
  a fact with a pause is still under A's.

### Held-out tests on `cases_*_v5` (declared 19 Nov 2026, before any audio of those replies)

Two tests on the fresh replies, in different voices and with different arms; neither is tuned on the other.

**Test A: Ht for slow prompts**, `gridslow_confirm_ta_v1` and `gridslow_confirm_hi_v1`. As written with the pilot:
the fresh single replies (12 with facts, 4 without), three seeds, the three held-out slow voices of each language
(`v3_gu_female_en_*`, `v3_gu_male_en_*`, `v3_bn_male_bn_*`); A and Ht, and beside them At and the carried plan under
the tightened prompt. Calibration clips are development replies, under each prompt of each voice. The five criteria
of the pilot, voice by voice. **Ht holds for slow prompts in a language when they hold in at least two of its three
voices** (the bar of the earlier held-out tests). One of the three (`v3_gu_male_en`) has no pauses to cut and no arm
has passed there; the bar leaves no room for another miss.

**Test B: held silences in one call against the current handoff, Part 2 speaker**, `grid_confirm_ta_v1` and
`grid_confirm_hi_v1`. *This is a question formed after the pilot, not something its rule carried*: H3 was not
carried in place of the plan and is not tested as that. What the pilot showed is that it costs what the current
handoff costs and puts the pauses at the marks. The fresh replies of all lengths, three seeds, the Part 2 speaker's
voice; A, the carried plan and H3. Criteria for H3 against A, per language; 1, 2, 3 and 5 are the ones the plan had
to pass against A in its own confirmation:

1. Facts heard on single replies: no more than 2 fewer than A.
2. Unmarked pauses per reply, H3 − A: upper end at most +0.15.
3. Pauses inside a fact per reply, H3 − A: upper end at most +0.10.
4. Marks with a pause, H3 − A: the lower end above 0.
5. Facts heard on the 15–25 s messages: not fewer than A.
6. A phrase left silent in no more than one clip in a hundred.

**H3 holds as a one-call handoff for the Part 2 speaker in a language when all six do.** On the development replies
they would have read: Hindi all six; Tamil five, with 2 failing (+0.05 [−0.10, +0.21]). The FLEURS control is run
and judged by the same six, reported. Reported with no rule: H3 against the plan (facts, codes, pauses, pitch and
level at the cuts, seconds to generate) and where the held silences fall.

### Outcome of test A: the slow-prompt remedy on fresh replies and held-out voices (20 Nov 2026)

`prosody_ta_gridslow_confirm_01` (191930) and `prosody_hi_gridslow_confirm_01` (191931), judged by
`grid_slow.py --held-out` (output beside the Tamil run, `grid_slow_held_out.md`). 16 fresh single replies, three
seeds, three held-out slow voices per language. **Ht holds for slow prompts in Hindi (two of three voices) and not in
Tamil (one of three).**

| Held-out voice | 1 facts and codes, Ht against A | 2 unmarked pauses per reply, Ht − A (A → Ht) | 3 places inside a fact with a pause, Ht against A | 4 marks with a pause, Ht − At | 5 a phrase left silent | 1 to 5 |
|---|---|---|---|---|---|---|
| Hindi `v3_gu_female_en` | 60 against 60 of 60; 6 against 6 of 6 | −1.88 [−2.40, −1.38] (2.46 → 0.58) | 1/61 against 12/72 | +0.41 [+0.31, +0.52] | 0 of 48 | hold |
| Hindi `v3_bn_male_bn` | 60 against 59; 6 against 6 | −0.31 [−0.50, −0.13] (0.42 → 0.10) | 0/103 against 0/61 | +0.66 [+0.58, +0.74] | 0 of 48 | hold |
| Hindi `v3_gu_male_en` | 60 against 60; 6 against 6 | −0.02 [−0.21, +0.13] (0.77 → 0.75): **fails** | 3/48 against 3/38 | +0.09 [+0.04, +0.16] | 0 of 48 | no |
| Tamil `v3_gu_female_en` | 60 against 59; 6 against 5 | −3.71 [−4.83, −2.56] (6.83 → 3.12) | 45/145 against 66/109 | +0.33 [+0.24, +0.42] | 0 of 48 | hold |
| Tamil `v3_bn_male_bn` | 57 against 58; 5 against 6 | −0.27 [−0.83, +0.27] (1.98 → 1.71): **fails** | 14/131 against 14/115 | +0.22 [+0.13, +0.29] | 0 of 48 | no |
| Tamil `v3_gu_male_en` | 56 against 59; 6 against 5: **fails** | −0.92 [−1.42, −0.40] (2.52 → 1.60) | 7/57 against 14/51 | +0.02 [0.00, +0.06]: **fails** | 0 of 48 | no |

- **Hindi.** In the two voices that pause, the unmarked pauses fall by about three quarters (2.46 to 0.58 and 0.42
  to 0.10 a reply) with every fact and every code heard and every mark followed by a pause, in one call (1.0 and
  1.2 s to generate a reply; the plan under the same prompt 2.8 s). The third voice is the slow-articulation one,
  with little pause in its prompt to cut: its unmarked pauses stay (0.77 to 0.75) and its replies get half a second
  longer (+0.54 s [+0.45, +0.64]).
- **Tamil.** It works in the voice that pauses most (6.83 to 3.12, every fact and code heard). In `v3_bn_male_bn`
  the fall is inside its interval. In the slow-articulation voice three facts are lost (56 against 59), and the
  tightened prompt had kept its comma pauses there anyway (0.96 of the marks), so the holds add nothing over it.
- **Beside the rule: the plan under the same prompt, on these replies.** By the first four criteria it would pass
  in the same voices (two in Hindi, one in Tamil). Against it, Ht
  - takes one call: 1.0 to 1.5 s to generate a reply against 2.7 to 3.2 s;
  - keeps a code the plan loses in all three seeds in the Tamil slow-articulation voice (`R F, six zero, two one
    four five`: 6 of 6 codes against 3 of 6) and hears fewer facts in Tamil `v3_bn_male_bn` (57 against 60 of 60);
  - leaves more unmarked pauses in the Tamil voice that pauses most (3.12 against 2.33 a reply, +0.79 [+0.38, +1.23])
    and in the Hindi slow-articulation voice (+0.23 [+0.02, +0.44]);
  - makes a reply 0.5 to 0.8 s longer in every voice. The silence at a mark is 0.21 to 0.29 s longer in the four
    voices that pause and no longer in the two `v3_gu_male_en` voices (−0.02 s [−0.17, +0.09] and −0.05 s [−0.11,
    0.00]).

### Outcome of test B: held silences in one call against the current handoff, Part 2 speaker, fresh replies (20 Nov 2026)

`prosody_ta_grid_confirm_01` (191932) and `prosody_hi_grid_confirm_01` (191933), judged by `grid_confirm.py` (output
beside the Tamil run). 19 fresh replies, three seeds. **H3 holds as a one-call handoff for the Part 2 speaker in
Hindi and not in Tamil**, as the development replies had read.

| Part 2 speaker, fresh replies | Tamil: A | H3 | plan | Hindi: A | H3 | plan |
|---|---:|---:|---:|---:|---:|---:|
| Facts heard, single replies (of 60) | 53 | 56 | 58 | 58 | 60 | 56 |
| Facts heard, 15–25 s messages (of 33 and 39) | 24 | 30 | 31 | 32 | 39 | 39 |
| Codes exact (of 9) | 7 | 8 | 6 | 8 | 9 | 9 |
| Marks with a pause | 0.49 | 0.99 | 1.00 | 0.45 | 1.00 | 1.00 |
| Unmarked pauses per reply, single replies | 0.21 | 0.56 | 0.21 | 0.00 | 0.00 | 0.04 |
| Places inside a fact with a pause, single replies | 0/61 | 3/75 | 1/86 | 0/85 | 0/69 | 0/75 |
| Unmarked pauses in the nine 15–25 s messages (inside a fact) | 7 (1/14) | 12 (1/17) | 3 (0/17) | 1 (0/8) | 3 (1/15) | 1 (0/19) |
| Seconds to generate: a single reply / a 15–25 s message | 1.15 / 1.70 | 1.18 / 1.81 | 2.67 / 6.00 | 1.01 / 1.48 | 1.06 / 1.66 | 2.72 / 6.93 |

The marks and the pauses of the first rows are those of the single replies, on which the criteria are written; the
row for the 15–25 s messages was added on 20 Nov 2026 after an independent reading of this section (`summary.arm_row`
on the same run).

- **Hindi: all six criteria hold.** Marks with a pause +0.56 [+0.43, +0.70] against the current handoff, no
  unmarked pause in either arm on the single replies, facts 60 and 39 against 58 and 32. On the nine 15–25 s
  messages H3 has three unmarked pauses, one inside a fact, where the current handoff and the plan have one each.
  All 147 held silences stand on their mark. Beside
  the rule, against the plan: it hears at least as much (60 and 39 against 56 and 39; codes 9 and 9), and a 15–25 s
  message is generated in 1.7 s against 6.9 s. The plan's first phrase is ready after 0.9 s whatever the length;
  one call is ready when all of it is (1.1 s for a single reply, 1.7 s for a 15–25 s message).
- **Tamil: two criteria fail.** Unmarked pauses +0.35 a reply [+0.15, +0.58] and pauses inside a fact +0.11
  [+0.04, +0.22]. The others hold: more facts than the current handoff (56 and 30 against 53 and 24; the plan 58 and
  31) and the marks (+0.49 [+0.37, +0.61]). 127 of 130 held silences stand on their mark, so the unmarked pauses
  are not holds in the wrong place. Where they are is looked at below.
- **What it costs in both languages: longer pauses and a longer reply.** The silence at a mark is longer than what
  was held (0.32 s after a comma-class mark) and than the plan's: a median of 0.40 s in Tamil and 0.62 s in Hindi
  against 0.31 and 0.34 s. A single reply is 1.0 s [0.7, 1.3] (Tamil) and 1.6 s [1.4, 1.9] (Hindi) longer than in
  the current handoff, and 1.1 s [0.9, 1.2] and 0.9 s [0.7, 1.0] longer than under the plan. In Hindi the speaking
  rate is the plan's (6.25 against 6.18 syllables a second; the current handoff 7.10): the grid has the plan's
  frames, its floor included.
- **FLEURS control (reported):** fails 2 in both languages (+0.19 [+0.04, +0.38] and +0.15 [0.00, +0.31]) and 3 in
  Hindi (+0.04 [0.00, +0.13]). Every fact is heard in the current handoff and under H3 (the plan: 58 of 60 on the
  Tamil single replies).
- **Rise in pitch after a comma**, H3 − plan: −0.82 st [−1.08, −0.59] in Tamil, −0.21 st [−0.44, +0.04] in Hindi.

### Where the extra Tamil pauses are (`grid_pauses.py`; no audio; after test B was read; exploratory)

Its output is beside both Tamil grid runs (`grid_pauses.md`). Single replies, pauses counted as the tables count them.

- **After the first word of a phrase that follows a held silence.** Of H3's 27 unmarked pauses in 48 clips (the
  current handoff 10, the plan 10), 15 are there (the current handoff 2, the plan 1): `seat | ஜன்னல்` five times,
  `validity | நீண்ட` three, `அதற்குள் | online`, `policy | ஜூன்` and `அதில் | tax` twice each, `புறப்படும் | நேரம்` once. In
  12 of the 15 the language changes after that word. 16 of the 27 are in a phrase of four words or fewer.
- **The control does the same.** 8 of the FLEURS Tamil voice's 9 (`seat | ஜன்னல்` five times, `reference | I`
  three); it has no unmarked pause in the current handoff or under the plan.
- **Not in Hindi.** The Part 2 speaker has no unmarked pause under H3, and none of the control's 15 is in that place.
- **Rare on the development replies** (2 of H3's 12 in Tamil, 1 of the 12 in a short phrase), which is why the pilot
  read +0.05 there and test B reads +0.35.
- **Room is at most part of it.** The Tamil grid gives its phrases 4.9% more frames than the one call takes, and
  the half of the Tamil replies given the most has 12 of the 17 extra pauses. But the Hindi grid gives 17.6% more
  (it has the plan's floor) and adds no pause.

A reading, not a finding: most of the pairs are a short label before its value (`seat`, `validity`, `reference`),
and these Tamil prompts set such a word off with a pause of its own once a silence stands in front of the phrase.
Whether the held silence or the grid's frames bring that out is not known from these runs: the same grid with
nothing held was not among their arms.

### Second look at the fresh replies: short holds, and the grid with nothing held, `grid_confirm_ta_v2` and `grid_confirm_hi_v2` (declared 20 Nov 2026, before any of its audio)

**This is not a held-out test.** `cases_*_v5` have been read once, in test B, and what was read there is why this
is run. Its two arms were fixed in the pilot, before those replies were written; only the decision to run them on
these replies came after.

1. *How long the pauses are.* H3's silence at a mark is nearly twice the plan's in Hindi and its replies are a second
   longer in both languages. H4 is the pilot's arm with the shortest holds the path allows (3 frames after a
   comma-class mark, 8 after a sentence mark). On the development replies it heard what H3 heard in Hindi (63, 45
   and 27) with a median silence at a mark of 0.44 s against 0.61 s; in Tamil it failed as H3 did.
2. *Whether the Tamil pauses after a first word come with the holds or with the frames.* S1 is H3's grid with
   nothing held.

**Replies, voices, seeds, calibration clips:** test B's. **Arms:** A, the carried plan, H3 (asked for again: the same
clips), S1, H4.

**Rule.** Test B's six criteria for H4 against A, per language, Part 2 speaker (`grid_confirm.py --arm H4`). H4
*holds on a second look* in a language when all six do. On the development replies they would have read: Hindi all
six; Tamil five (2 fails at +0.19). **Reported, no rule:** H4 − H3 on the silence at a mark, the seconds of a reply,
unmarked pauses, facts and codes; H4 against the plan; S1 and H4 in `grid_pauses.py`; the FLEURS control by the
same six.

**What it can change.** Nothing is promoted. If H4 holds in Hindi with shorter pauses, the Hindi listening pack
offers both hold lengths against the plan. If S1 has the Tamil pauses after a first word as often as H3, the frames
bring them out and not the holds; if it has them as rarely as the current handoff, the holds do.

### Outcome of the second look (20 Nov 2026)

`prosody_ta_grid_confirm_02` (192019) and `prosody_hi_grid_confirm_02` (192020), judged by `grid_confirm.py --arm H4`
(output beside the Tamil run, `grid_confirm_H4.md`; `grid_pauses_<arm>.md` and `grid_pauses_<arm>_control.md` for
each arm). In both languages the 358 clips of the first reading came out again with the same waveform hashes, so A,
the plan and H3 are the clips test B read. **H4 holds on a second look in Hindi and not in Tamil.**

| Part 2 speaker, fresh replies (second look) | Tamil: A | plan | S1 | H3 | H4 | Hindi: A | plan | S1 | H3 | H4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Facts heard, single replies (of 60) | 53 | 58 | 55 | 56 | 53 | 58 | 56 | 60 | 60 | 60 |
| Facts heard, 15–25 s messages (of 33 and 39) | 24 | 31 | 27 | 30 | 32 | 32 | 39 | 38 | 39 | 39 |
| Codes exact (of 9) | 7 | 6 | 9 | 8 | 7 | 8 | 9 | 9 | 9 | 9 |
| Marks with a pause, single replies | 0.49 | 1.00 | 0.62 | 0.99 | 1.00 | 0.45 | 1.00 | 0.83 | 1.00 | 1.00 |
| Unmarked pauses per reply, single replies | 0.21 | 0.21 | 0.54 | 0.56 | 0.29 | 0.00 | 0.04 | 0.12 | 0.00 | 0.00 |
| Of those pauses, after the first word of a phrase that follows a mark | 2 of 10 | 1 of 10 | 7 of 26 | 15 of 27 | 7 of 14 | – | 0 of 2 | 0 of 6 | – | – |
| Places inside a fact with a pause, single replies | 0/61 | 1/86 | 1/77 | 3/75 | 2/71 | 0/85 | 0/75 | 0/71 | 0/69 | 0/72 |
| Unmarked pauses in the nine 15–25 s messages | 7 | 3 | 6 | 12 | 6 | 1 | 1 | 11 | 3 | 0 |
| Silence at a mark, median, single replies / 15–25 s messages (s) | 0.14 / 0.27 | 0.31 / 0.33 | 0.19 / 0.32 | 0.40 / 0.45 | 0.38 / 0.42 | 0.12 / 0.27 | 0.34 / 0.36 | 0.35 / 0.40 | 0.62 / 0.76 | 0.47 / 0.56 |
| Seconds of a single reply | 7.0 | 7.0 | 7.9 | 8.0 | 7.6 | 6.2 | 7.0 | 7.7 | 7.9 | 7.5 |

- **Hindi: all six criteria hold for H4.** The facts, codes and marks are H3's. The silence at a mark is 0.16 s
  shorter than H3's [0.12, 0.20] and a reply 0.36 s shorter [0.30, 0.42]; on the nine 15–25 s messages it has no
  unmarked pause where H3 has three. All 139 held silences stand on their mark. Against the plan: the silence at a
  mark +0.13 s [+0.11, +0.15], a reply +0.50 s [+0.38, +0.61], and the rise in pitch after a comma 0.36 st smaller
  [0.01, 0.70] (H3 against the plan: 0.21 st [−0.04, 0.44]).
- **Tamil: criteria 2 and 3 fail for H4**, by their upper ends: unmarked pauses +0.08 a reply [−0.06, +0.25],
  pauses inside a fact +0.08 [0.00, +0.21]. Against H3 it has fewer unmarked pauses (−0.27 [−0.54, −0.04]). It hears
  the current handoff's 53 facts on single replies (H3 56, the plan 58) and 32 of 33 on the longer messages (the
  current handoff 24, H3 30, the plan 31).
- **The grid with nothing held, Tamil, Part 2 speaker: the number of unmarked pauses comes with the frames.** S1 has
  26 in 48 clips against H3's 27 and the current handoff's 10 (S1 − A +0.33 [+0.10, +0.56]; H3 − S1 +0.02 [−0.19,
  +0.25]). Their place does not: 7 of S1's are after the first word of a phrase that follows a mark, against 15 of
  H3's. So by the reading written beforehand neither answer is clean. The frames bring the pauses; a full hold
  draws them to the first word after it; with short holds both the number and that place fall (14, 7).
- **The other Tamil voice says otherwise.** In the FLEURS control the frames alone bring almost none (S1 1 in 48
  clips; the current handoff 0) and the holds bring them (H3 9, H4 4).
- **Hindi: the frames bring unmarked pauses and the holds take them away.** S1 has 0.12 a single reply and 11 on
  the nine messages; with holds 0.00, and 3 (H3) or 0 (H4) on the messages (H3 − S1 −0.13 [−0.23, −0.04]). The
  frames, which carry the plan's floor, also bring the facts (S1 60 and 38; the current handoff 58 and 32); the
  holds bring the marks (0.83 to 1.00).
- **FLEURS control by the six, H4 (reported):** Tamil fails 2 and 3 (+0.08 [0.00, +0.23]; +0.10 [0.00, +0.30]:
  three pauses inside a fact, all in `te08`, where the hold stands between `I` and `D` of the code). Hindi fails 3 alone
  (+0.04 [0.00, +0.13]); on its nine 15–25 s messages H4 has 9 unmarked pauses (the current handoff 2, the plan 3,
  H3 6).

Nothing is promoted. The Hindi listening packs now offer both hold lengths (`hi_08`: the plan against H4; `hi_09`:
H3 against H4), and `ta_08` has the two hold lengths in Tamil.

**Speaker similarity over these clips** (`prosody_spk_04`, 192069; Part 2's ECAPA measure, reported; single replies;
table beside the run). No clip of 2,292 is under Part 2's 0.5.

- *Part 2 speaker, against the enrollment alone:* held silences leave it where it is. H3 − A +0.000 [−0.009, +0.010]
  in Hindi and −0.000 [−0.013, +0.012] in Tamil; H4 − A −0.001 [−0.009, +0.007] and −0.002 [−0.014, +0.009].
- *Held-out slow voices, against the served prompt:* in the two Hindi voices in which Ht holds it is 0.03 lower than
  in the current handoff: `v3_bn_male_bn` 0.856 against 0.886 (−0.030 [−0.045, −0.015]) and `v3_gu_female_en` 0.812
  against 0.839 (−0.027 [−0.033, −0.021]). The plan under the same prompt does not move there (+0.002, 0.000). In
  Tamil `v3_gu_female_en` Ht is 0.013 lower [0.007, 0.018], as the tightened prompt alone is (0.015). The other
  three voices stay within 0.01.

## Seventh stage: the generator's own settings (opened 20 Nov 2026, on the user's "continue")

**Question.** Every clip of this study was generated with the generator's defaults: 32 steps, guidance 2.0, its own
step schedule and its own random order of writing. Does one call under other settings hear the facts that one call
loses under the Part 2 speaker's fast prompt? Does it pause less where nothing is written under a slow prompt? No
run has tested either. If a setting does, it is the cheapest remedy there is: one call, no plan, no grid. If none
does, the sampler is ruled out as the cause, which so far is only assumed.

**What the settings are** (`models/omnivoice.py` of the pinned package, read in the study's reference copy):

- *Steps and schedule.* `num_step` 32 and `t_shift` 0.1. After step *k* the share of the cells written is
  `s·t / (1 + (s − 1)·t)` at `t = k / num_step`, with `s` the shift. Under the defaults that is 9% after half the
  steps, 23% after three quarters and 49% after step 29: half of all audio tokens are written in the last three
  steps and a quarter in the last one, where no later step can look at them. With 64 steps the last step writes
  14%; with a shift of 0.3, 10%.
- *Guidance.* `guidance_scale` 2.0. A token's score is `c + g·(c − u)` in log-probabilities, where `c` is computed
  with the text and the prompt and `u` with neither. Guidance therefore pushes towards the text and towards the
  prompt at once; the package has no way of pushing towards one of them alone.
- *Order of writing.* `position_temperature` 5.0: which cells a step writes is decided by their confidence divided
  by 5, plus Gumbel noise. At 1.0 the confidence counts five times as much against the noise.
- *Tokens.* `class_temperature` 0: always the most likely token. Not varied here.

**What does not change.** The text (the current handoff), the prompt, the length the generator's own rule gives the
call, the seed (shared by every arm of a reply, voice and repeat), the model.

### Step 1: the pilot, `sampler_ta_v1` and `sampler_hi_v1` (declared 20 Nov 2026, before any of its audio)

**Replies, voices, seeds.** The development replies, three seeds. In the Part 2 speaker's voice: the single replies
and the three messages of 15–25 s (24 replies), every arm. In the slow development prompt (`v3_gu_female_gu_*`): the
21 single replies, A and three settings.

| Arm | What changes against the defaults | Voices |
|---|---|---|
| A | nothing (the current handoff; the clips of the grid pilot again) | both |
| Pj (Tamil), Fj (Hindi) | the plan the language carries, defaults (the reference: *P*) | Part 2 speaker |
| G10 | guidance 1.0 | both |
| G30 | guidance 3.0 | both |
| G40 | guidance 4.0 | Part 2 speaker |
| N16 | 16 steps | Part 2 speaker |
| N64 | 64 steps | both |
| O10 | position temperature 1.0 | Part 2 speaker |
| T03 | shift 0.3 | Part 2 speaker |
| G30N64 | guidance 3.0 and 64 steps | Part 2 speaker |

**Criteria** for a setting *X*, per language. Single replies: repeats averaged within a reply, intervals by bootstrap
over replies. Transcripts over all repeats; codes read with names written together counted.

*Part 2 speaker (a fast prompt): does one call hear what the plan hears?*

- F1. *Facts and codes* (the grid pilot's K1). Facts heard on single replies: no more than 2 fewer than *P*. On the
  15–25 s messages: no more than 1 fewer than *P* and not fewer than A. Spelled codes exact, all lengths: no more
  than 1 fewer than *P*.
- F2. *No new pauses* (K3). Unmarked pauses per reply, *X* − A: upper end at most +0.15. Pauses inside a fact,
  *X* − A: upper end at most +0.10.
- F3. *The speaker, by Part 2's own measure.* ECAPA similarity to the enrollment alone over all of the voice's
  pilot clips, *X* − A per reply: the lower end of the interval not under −0.03, and no clip under Part 2's 0.5.
  (The measure moves by up to 0.05 when nothing but the pauses of a reference clip are cut, so a bar tighter than
  that would be noise.)

*Slow development prompt: does one call pause less where nothing is written?*

- P1. *Facts and codes*, against A: facts heard no more than 2 fewer; codes exact no more than 1 fewer.
- P2. *Unmarked pauses* per reply, *X* − A: the upper end of the interval below 0.
- P3. *Pauses inside a fact*: the share of places inside a fact with a pause no larger than A's.
- P4. *The speaker*: similarity to the served prompt, *X* − A: lower end not under −0.03, no clip under 0.5.

**Carried**, voice kind by voice kind and language by language: a setting for which all its criteria hold goes to a
held-out test on replies not yet written. If several hold in one voice: the one that hears the most facts over all
its development replies; if level, the one with fewer steps; if still level, the guidance nearer 2.0. If none holds
anywhere, the pilot is reported as negative: the sampler's settings are not where the loss is.

**Reported, no rule:** for every arm the paired gain in the share of a reply's facts heard against A (replies with
facts, both lengths), dropped phrases, marks with a pause, the speaking rate, seconds of a reply and seconds to
generate it; guidance against the unmarked pauses of the slow prompt in both directions (G10 and G30), which says
whether pushing towards the prompt is what copies its pauses.

**What it can change.** Nothing is promoted. The settings are Part 2's to choose; a carried setting would be a
recommendation with a held-out test behind it. Judged by `sampler_pilot.py`, written before the audio; F3 and P4
need the speaker job over these runs.

**Fresh replies for the round after it** (`cases_ta_v6.jsonl`, `cases_hi_v6.jsonl`; frozen 20 Nov 2026 while the two
pilot jobs were queued or running, before any of their output was read). 26 replies per language: 16 with facts (28
facts: 14 amounts, 10 dates and times, 3 codes, 1 range), 6 without, and 4 messages of 15–25 s made of them (15.0 to
24.3 s under the Part 2 speaker's prompts by the generator's length rule, under 30 s under the FLEURS clips). Every
single reply has two to four phrases under the plan. They are used for nothing before the held-out round, whose
arms and rules are written here after the pilot has been read and before any audio of these replies.

### Outcome of the sampler pilot (20 Nov 2026)

`prosody_ta_sampler_01` (192154) and `prosody_hi_sampler_01` (192158), 972 clips each, and Part 2's speaker measure
over them (`prosody_spk_05`, 192216). Judged by `sampler_pilot.py` (output beside the Tamil run). A and the plan came
out as the grid pilot's clips (144 of 144 waveform hashes in each language). **Negative: no setting is carried, in
either language or kind of voice.** F1 fails for every setting in the Part 2 speaker's voice and P2 for every setting
in the slow prompt.

| Part 2 speaker, development replies | Tamil: facts single (of 63) | 15–25 s (of 45) | codes (of 27) | dropped phrases | marks with a pause | Hindi: facts single (of 63) | 15–25 s (of 45) | codes (of 27) | dropped phrases | marks with a pause |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A (32 steps, guidance 2.0, shift 0.1, position temperature 5.0) | 57 | 35 | 25 | 7 | 0.49 | 60 | 42 | 24 | 8 | 0.53 |
| the plan (*P*) | 61 | 45 | 27 | 0 | 0.95 | 62 | 45 | 27 | 0 | 0.95 |
| G10, guidance 1.0 | 55 | 35 | 25 | 9 | 0.50 | 59 | 40 | 22 | 9 | 0.42 |
| G30, guidance 3.0 | 60 | 35 | 24 | 9 | 0.46 | 63 | 41 | 24 | 7 | 0.46 |
| G40, guidance 4.0 | 58 | 35 | 25 | 12 | 0.48 | 62 | 42 | 23 | 9 | 0.50 |
| N16, 16 steps | 56 | 30 | 23 | 10 | 0.40 | 59 | 38 | 22 | 11 | 0.41 |
| N64, 64 steps | 59 | 32 | 21 | 11 | 0.43 | 63 | 41 | 23 | 7 | 0.43 |
| O10, position temperature 1.0 | 58 | 36 | 23 | 10 | 0.49 | 59 | 39 | 23 | 9 | 0.47 |
| T03, shift 0.3 | 55 | 32 | 22 | 15 | 0.51 | 56 | 36 | 19 | 10 | 0.36 |
| G30N64, guidance 3.0 and 64 steps | 57 | 36 | 23 | 8 | 0.55 | 62 | 42 | 25 | 6 | 0.42 |

- **Nothing moves the longer messages.** Tamil: 35 of 45 facts at every guidance from 1 to 4, and 30 to 36 under the
  other settings, where the plan hears 45. Hindi: 36 to 42, the plan 45.
- **Single replies go up a little with guidance, inside the noise.** 55, 57, 60, 58 in Tamil and 59, 60, 63, 62 in
  Hindi at guidance 1, 2, 3 and 4. The paired gain in the share of a reply's facts heard, G30 against A: +0.02
  [−0.02, +0.07] (Tamil) and +0.03 [−0.01, +0.09] (Hindi). For comparison the plan's own: +0.06 [−0.02, +0.14] and
  +0.04 [−0.01, +0.09] on these sixteen replies with facts.
- **Fewer steps and a less back-loaded schedule lose.** 16 steps: 30 and 38 on the longer messages. Shift 0.3: 15
  dropped phrases in Tamil; in Hindi 56 and 36 facts and 19 codes (paired −0.07 [−0.12, −0.02]). Writing half the
  cells in the last three steps is not what loses the facts; writing them earlier loses more.
- **More steps do not help.** 64 steps: 59 and 32 in Tamil with 21 codes of 27; 63 and 41 in Hindi.
- **The commas stay as they are**: marks with a pause 0.36 to 0.55 against A's 0.49 and 0.53; unmarked pauses
  within their intervals of A's (F2 holds for all but G10 in Tamil, +0.08 [−0.02, +0.18]).
- **The slow prompt's pauses do not answer to guidance.** Unmarked pauses a reply at guidance 1, 2 and 3: 3.37,
  3.38, 3.41 in Tamil and 1.27, 1.14, 1.14 in Hindi; with 64 steps 3.62 and 1.02. Every interval includes zero.
- **The speaker measure holds everywhere** (F3, P4; no clip of 1,944 under 0.5). Its largest move is 16 steps in
  Tamil, −0.019 [−0.028, −0.010].

So the generator's defaults are as good as any setting tried, and the two losses this study is about are not the
sampler's: not the number of steps, not the strength of the push towards text and prompt, not the schedule and not
the order of writing. That was assumed until now.

### Step 2: two things the pilot's reading leaves open, `sampler2_ta_v1` (declared 20 Nov 2026 after the pilot was read, before any of its audio)

Tamil only: that is where one call loses most, and Hindi's candidate for the held-out round already hears every
fact. Development replies, three seeds.

**(i) Do the two pushes cancel?** The package's guidance pushes towards the text and towards the prompt together,
and the pilot found the losses flat in it. Flat could hide two opposite effects. The study's loop can set them
apart (`infill.fill(split=(text, prompt))`, written while the pilot ran and before it was read): a third row sees
the reply's text and no prompt, which is the input the package itself builds for a call without a reference, and a
token's score is `c + p·(c − t) + x·(t − u)` in log-probabilities, with `t` that row, `x` the push towards the text
and `p` the push towards the prompt. With both at 2.0 that is the package's own score. At bind time the job
generates one reply both ways with both pushes at 2.0 and records the share of cells that agree (a sum written
another way, on a batch of three: rounding may differ).

| Arm | Push towards the text | Push towards the prompt | Voices |
|---|---:|---:|---|
| A | 2.0 | 2.0 | both (the package's own call) |
| X42 | 4.0 | 2.0 | Part 2 speaker |
| X24 | 2.0 | 4.0 | Part 2 speaker |
| X41 | 4.0 | 1.0 | both |
| X21 | 2.0 | 1.0 | slow development prompt |
| X20 | 2.0 | 0.0 | slow development prompt |

*Criteria and carrying:* the pilot's, unchanged: F1 to F3 in the Part 2 speaker's voice, P1 to P4 in the slow
prompt, the same choice rule. If none holds, the sampler is ruled out with its two pushes set apart as well, and
the split is not run in Hindi.

**(ii) Do held silences and a stronger push add up?** On the fresh replies H4 hears the Tamil messages of 15–25 s
(32 of 33) and no more facts on single replies than the current handoff (53); in the pilot guidance 3.0 moved
single replies up (60 against 57, inside the noise) and left the messages where they were. **H4G30** is H4 generated
under guidance 3.0. In the Part 2 speaker's voice: A, the plan and H4 (the grid pilot's clips again) and H4G30.

*Rule for the Tamil candidate of the held-out round:* H4G30 takes the place of H4 when, on these development
replies, it hears more facts than H4 over both lengths together, its unmarked pauses per reply are no more than
H4's (H4G30 − H4, upper end of the interval at most +0.15) and no clip has a phrase left silent. Otherwise H4 stays
the candidate. One candidate a language goes to the held-out round, so that round has nothing to choose between.

**A check of the three-row path that the bind check could not give, `smoke_v12`** (declared 20 Nov 2026, after the
bind stage of `prosody_ta_sampler_02` and before any of that run's clips were read). At bind time the path with both
pushes at 2.0 gave the same token as the package's own path in 0.23 of the cells of one reply. That number cannot
tell a fault from the sampler's own behaviour: one cell that differs changes what every later step sees, and the
finer codebooks are close to noise. So the two are compared where nothing has diverged yet, and against a control
(`infill.split_parity`):

- *At the first step*, on an empty grid: the conditional row's logits in a batch of three against a batch of two;
  the guided log-probabilities by the split formula with equal pushes against the package's; the share of cells
  whose most likely token is the same.
- *Finished grids*, share of cells equal by codebook: two rows against three rows scored by the package's own
  formula (what a batch of three alone changes), and three rows by the package's formula against three rows by the
  split formula with equal pushes (what the formula alone changes).

- *The third row itself* (added before the smoke ran: with equal pushes the third row cancels out of the score, so
  nothing above says whether it is right). At the first step its logits are set against the same sequence run alone
  and unpadded, which is the package's own input for a call without a reference.

**The path is taken as the package's generation with one more row when** the most likely token at the first step is
the same in at least 0.99 of the cells, for the guided score and for the third row against its unpadded run, and
the formula alone changes the finished grid no more than the batch of three alone does. If not, the split arms of
step 2 are not read as a result about the two pushes, and the fault is looked for first. (The run with the third
comparison is `prosody_smoke_12b`; `prosody_smoke_12`, queued before it was added, has the first two.) Eight clips (one reply and one message a language, A and both pushes at 2.0 through the loop) are
generated with it and read by ear by nobody; their transcripts are reported.

**What the two smokes showed** (`prosody_smoke_12`, 192235, and `prosody_smoke_12b`, 192236; read from `bind.json`
before any clip of the step-2 run was read).

| At the first step, on an empty grid | Tamil reply (`ta05`, 243 frames) | Hindi reply (`hi05`, 175 frames) |
|---|---:|---:|
| Conditional row's logits, batch of three against batch of two: largest difference | 0.0 | 0.125 |
| Guided log-probabilities, split formula against the package's, on the same batch of three: largest difference | 0.000008 | 0.000008 |
| Most likely token the same, split path against the package's path (bar 0.99) | 1.00 | 0.969 |
| Third row against its unpadded run: largest difference in logits; most likely token the same (bar 0.99) | 0.0; 1.00 | 0.125; 0.963 |
| **Finished grids, share of cells equal** | | |
| Two rows against three rows scored by the package's formula (the batch of three alone) | 1.00 | 0.177 |
| Three rows by the package's formula against three rows by the split formula (the formula alone) | 1.00 | 0.9993 |

- **Tamil: every comparison is exact.** The path with both pushes at 2.0 gives the package's tokens cell for cell,
  and the third row is the package's own unpadded input for a call without a reference, to the last bit.
- **Hindi: by the rule as written the path is not taken as the package's generation with one more row.** Both
  first-step bars are missed (0.969 and 0.963). The control says why, and it is not the split: scored by the
  package's own formula, a batch of three already changes the conditional row's logits by up to 0.125 and gives a
  finished grid that agrees with the batch of two in 0.18 of its cells, while the formula alone changes 0.0007 of
  them. The same 0.125 separates the third row from its unpadded run.
- **So a batch of three is not neutral.** For some shapes of batch the half-precision arithmetic rounds another way,
  and this sampler turns a rounding into another clip, much as a new seed does: the first codebook still agrees in
  0.55 of its cells, the last in 0.02. The bind check of the step-2 run saw the same thing on a Tamil reply (`ta01`,
  0.23 of cells equal), so Tamil is not free of it either.

**What follows for step 2, written before any of its clips were read.** A split arm differs from A by its pushes
and, for some replies, by that rounding. A new seed has no direction, so the comparison with A stands as declared,
with more noise in it. To see what the extra row alone does to the measures, a control is added on the same replies,
voices and seeds: **X22**, both pushes at 2.0 through the three-row path (`sampler2b_ta_v1`: A again and X22).
Reported: X22 − A on every measure the criteria use. No difference of a split arm against A is put down to its
pushes unless it is also larger than X22's.

### The held-out round on unread replies, `grid_confirm_hi_v3` and `grid_confirm_ta_v3` (declared 20 Nov 2026, before any audio of `cases_*_v6`)

**What it is for.** The short held silences passed test B's criteria in Hindi on replies that had been read once.
This is the same test on replies nobody has read, for one candidate a language: **H4 in Hindi; in Tamil H4, or
H4G30 if step 2's rule puts it in H4's place** (the Tamil table is frozen after step 2 is read and before any Tamil
audio of these replies).

**Replies, voices, seeds.** `cases_*_v6`, all 26 replies, three seeds; the Part 2 speaker's voice and the FLEURS
control; calibration clips from the development replies. Arms: A, the carried plan, the candidate; in Hindi also
H3 (reported: does test B repeat?), in Tamil also H4 when the candidate is H4G30 (reported).

**Rule.** Test B's six criteria for the candidate against A, per language, Part 2 speaker (`grid_confirm.py --arm`):

1. Facts heard on single replies: no more than 2 fewer than A.
2. Unmarked pauses per reply, candidate − A: upper end at most +0.15.
3. Pauses inside a fact per reply, candidate − A: upper end at most +0.10.
4. Marks with a pause, candidate − A: the lower end above 0.
5. Facts heard on the 15–25 s messages: not fewer than A.
6. A phrase left silent in no more than one clip in a hundred.

**The candidate holds as a one-call handoff for the Part 2 speaker on unread replies when all six do.**

**Second reading, also declared: against the plan.** For the same voice: facts on single replies no more than 2
fewer than the plan; on the 15–25 s messages no more than 1 fewer than the plan and not fewer than A; codes no more
than 1 fewer than the plan; unmarked pauses per reply, candidate − plan, upper end at most +0.15. When these hold
the candidate *hears what the plan hears* on these replies. It is a statement about facts and pauses in one voice,
not a replacement of the plan: the grid pilot's rule for that asked for both languages and both controls, and
failed.

**Reported, no rule:** the FLEURS control by the six; the silence at a mark and the seconds of a reply against the
plan; pitch and level at the cuts; seconds to generate and to the first audio; where the unmarked pauses sit
(`grid_pauses.py`); Part 2's speaker measure. Nothing is promoted.

### Outcome of the Hindi held-out round (20 Nov 2026)

`prosody_hi_grid_confirm_03` (192234), 640 clips, judged by `grid_confirm.py --arm H4` (output beside the run,
`grid_confirm_H4.md`). The fourth fresh replies, read here for the first time. **H4 holds as a one-call handoff for
the Part 2 speaker in Hindi on unread replies: all six criteria.**

| Part 2 speaker, `cases_hi_v6` | A | plan (Fj) | H3 | H4 |
|---|---:|---:|---:|---:|
| Facts heard, single replies (of 84) | 79 | 83 | 84 | 84 |
| Facts heard, 15–25 s messages (of 48) | 40 | 48 | 48 | 46 |
| Codes exact (of 12) | 11 | 12 | 12 | 12 |
| Marks with a pause | 0.39 | 1.00 | 0.99 | 1.00 |
| Unmarked pauses per reply | 0.00 | 0.02 | 0.03 | 0.03 |
| Places inside a fact with a pause | 0/89 | 0/71 | 0/76 | 0/67 |
| Silence at a mark, median (s) | 0.09 | 0.35 | 0.64 | 0.47 |
| Seconds to generate: a single reply / a 15–25 s message | 1.04 / 1.43 | 3.10 / 6.63 | 1.09 / 1.63 | 1.08 / 1.60 |

- The six against A: facts 84 against 79; unmarked pauses +0.03 [0.00, +0.08]; inside a fact 0.00; marks +0.58
  [+0.49, +0.67]; 15–25 s 46 against 40; no phrase left silent in 78 clips. All 222 held silences on their mark.
- **The second reading, against the plan: does not hold, by one fact.** Single replies 84 against 83, codes 12
  against 12, unmarked pauses +0.015 [0.00, +0.045]; on the 15–25 s messages 46 against 48, where 47 was asked. Both
  misses are the same fact, the first amount of `hf_mid4` (`Exam fee ₹1,850`, the message's opening words), in two
  seeds. H3 heard it (48 of 48).
- Against the plan, beside the rule: the silence at a mark is 0.12 s longer [0.10, 0.14], a single reply 0.59 s
  longer [0.51, 0.67], the rise in pitch after a comma 0.35 st smaller [0.13, 0.56]; a 15–25 s message is generated
  in 1.6 s against 6.6 s.
- **H3 repeats test B** on these replies: every fact (84 and 48) and code, unmarked pauses +0.03, its pauses 0.17 s
  longer than H4's.
- FLEURS control by the six (reported): fails 2 (+0.045 [−0.076, +0.167]); every fact heard in every arm.

### Outcome of step 2 (20 Nov 2026; the speaker criteria F3 and P4 still to be read)

`prosody_ta_sampler_02` (192233, 752 clips) and its control `prosody_ta_sampler_02b` (192237, 270 clips), judged
by `sampler_pilot.py`. A and the plan are the earlier pilots' clips (207 and 135 of the same waveform hashes).

**(i) Set apart, the two pushes do not act alike.**

| Tamil, Part 2 speaker, development replies | Facts, single (of 63) | 15–25 s (of 45) | Codes (of 27) | Dropped phrases | Share of a reply's facts heard, arm − A | Marks with a pause | Unmarked pauses per reply |
|---|---:|---:|---:|---:|---|---:|---:|
| A (both pushes 2.0, two rows) | 57 | 35 | 25 | 7 | | 0.49 | 0.14 |
| X22 (both 2.0, three rows: the control) | 57 | 33 | 25 | 8 | −0.009 [−0.024, 0.000] | 0.50 | 0.16 |
| X42 (text 4.0, prompt 2.0) | 61 | 44 | 26 | 0 | +0.063 [+0.010, +0.134] | 0.41 | 0.06 |
| X41 (text 4.0, prompt 1.0) | 62 | 44 | 27 | 0 | +0.077 [+0.021, +0.145] | 0.63 | 0.10 |
| X24 (text 2.0, prompt 4.0) | 50 | 27 | 18 | 15 | −0.123 [−0.187, −0.060] | 0.56 | 0.29 |
| the plan | 61 | 45 | 27 | 0 | +0.057 [−0.024, +0.139] | 0.95 | 0.05 |

- **A stronger push towards the text gives one call the plan's facts.** X42 and X41 pass F1 and F2: 61 and 62 of
  63 on single replies, 44 of 45 on the 15–25 s messages (A 35, the plan 45), codes 26 and 27 of 27, no phrase
  dropped (A 7). Their gain over A is larger than the control's (X22 − A −0.009).
- **A stronger push towards the prompt takes them away**: X24 hears 50 and 27, drops 15 phrases.
- So under the package's single guidance the two pushes pull against each other, and raising it (the pilot's G30,
  G40) raises both. That is why guidance looked flat.
- **The commas are not what this fixes**: one call under X41 pauses after 0.63 of the marks, X42 after 0.41; the
  plan and held silences after 0.95 to 1.00.
- Generation of a single reply 1.50 s against 1.09 s: the third row is a third pass through the model at every step.

| Tamil, slow development prompt, single replies | Facts (of 63) | Codes (of 15) | Unmarked pauses per reply | Arm − A | Places inside a fact with a pause |
|---|---:|---:|---:|---|---:|
| A | 62 | 15 | 3.38 | | 37/132 |
| X22 (control) | 61 | 15 | 3.37 | −0.02 [−0.14, +0.10] | 43/135 |
| X41 (text 4.0, prompt 1.0) | 63 | 15 | 2.98 | −0.40 [−0.83, +0.03] | 28/140 |
| X21 (text 2.0, prompt 1.0) | 62 | 15 | 3.25 | −0.13 [−0.52, +0.27] | 45/154 |
| X20 (text 2.0, no push towards the prompt) | 63 | 15 | 2.46 | −0.92 [−1.32, −0.52] | 34/154 |

- **Without the push towards the prompt the slow prompt's pauses are copied less.** X20 passes P1 to P3: every fact
  and code, 0.92 fewer unmarked pauses a reply, a smaller share of places inside a fact with a pause (0.22 against
  0.28). The marks keep their pauses (0.98). A reply is 0.86 s shorter [0.72, 1.00].
- This answers the question the pilot left in its reported line: it is the push towards the prompt that copies the
  prompt's pauses, though less than cutting them out of the prompt does (the fourth pilot's tightened prompt: 3.38
  to 0.97 under the plan).

**(ii) Held silences under guidance 3.0: H4 stays the Tamil candidate** (`H4G30` hears 99 against 95 of 108 facts
over both lengths, and has more unmarked pauses: +0.08 a reply [0.00, +0.18], over the +0.15 bar).

**Carried, if F3 and P4 hold:** X41 for the Part 2 speaker in Tamil (it hears one fact more than X42 over all the
development replies), and X20 for slow prompts in Tamil. *(Read on 20 Nov: F3 fails for X41 and P4 for X20; X42 is carried. See "Step 2's speaker criteria".)*

### Step 3 and the Tamil held-out round (declared 20 Nov 2026, before any audio of their tables and before F3 and P4 of step 2 were read)

**The Tamil held-out round, `grid_confirm_ta_v3`** (`cases_ta_v6`, unread; the Part 2 speaker's voice and the FLEURS
control, three seeds): A, the plan, H4 (the candidate step 2 kept) and X41.

- *H4*: test B's six criteria and the second reading against the plan, as declared above.
- *X41*: the pilot's F1 to F3 on these replies (facts and codes against the plan, no new pauses against A, Part 2's
  speaker measure against the enrollment). **X41 holds on unread replies when all three do.** It is judged only if
  F3 held for it in step 2; otherwise its clips are reported.

**The slow-prompt held-out test, `splitslow_confirm_ta_v1`** (`cases_ta_v6` single replies, the three held-out slow
Tamil voices, three seeds): A and X20, with P1 to P4 voice by voice. **X20 holds for slow prompts in Tamil when they
hold in at least two of the three voices** (the bar of the earlier held-out tests). Judged only if P4 held in step 2.

**Step 3, `sampler3_v1`, development replies, three seeds.**

- *Hindi, the two pushes set apart*: the Part 2 speaker (A, the plan, X42, X41, X24, the control X22) and the slow
  development prompt (A, X21, X20, X41, X22). The pilot's criteria and choice rule, and step 2's rule for the
  control: no difference against A is put down to the pushes unless it is larger than X22's. There are no unread
  Hindi replies left: a Hindi setting it carries is tested on `cases_hi_v6`, which have been read once in other arms,
  and that test is reported as a second look.
- *Tamil, held silences with X41's pushes* (`H4X41`), beside A, the plan and H4 (the grid pilot's clips), Part 2
  speaker: the grid pilot's K1 to K4 are printed, with no rule. The question is whether the holds' commas and the
  push's facts add up; no unread Tamil replies are left for a test of it after this round.

### Step 2's speaker criteria, read from `prosody_spk_06` (192478; 20 Nov 2026, before any audio of the eighth stage was read)

Part 2's ECAPA measure over the step-2 clips and its control. **F3 fails for X41 and P4 for X20: a weaker push
towards the prompt loses the speaker.**

| Tamil, development replies | Similarity to the enrollment (Part 2 speaker) or the served prompt (slow) | Arm − A | Clips under Part 2's 0.5 |
|---|---:|---|---:|
| Part 2 speaker: A | 0.795 | | 0 of 72 |
| X22 (the control) | 0.797 | +0.003 [−0.002, +0.007] | 0 |
| X42 (text 4.0, prompt 2.0) | 0.786 | −0.009 [−0.022, +0.004] | 0 |
| X41 (text 4.0, prompt 1.0) | **0.533** | **−0.262 [−0.307, −0.214]** | **41** |
| X24 (text 2.0, prompt 4.0) | 0.774 | −0.021 [−0.032, −0.011] | 0 |
| Slow prompt: A | 0.813 | | 0 of 63 |
| X22 (the control) | 0.814 | +0.001 [−0.003, +0.005] | 0 |
| X21 (text 2.0, prompt 1.0) | 0.775 | −0.038 [−0.044, −0.031] | 0 |
| X20 (no push towards the prompt) | **0.638** | **−0.174 [−0.197, −0.152]** | **7** |
| X41 | 0.686 | −0.126 [−0.146, −0.108] | 2 |

- **Carried by the rule: X42 for the Part 2 speaker in Tamil** (the only arm for which F1 to F3 all hold: 61 and 44
  facts, no phrase dropped, the voice within 0.01 of A). **Nothing for the slow prompt.**
- The facts and pauses the ASR and the aligner measured did not show this. Below a push of about 2.0 towards the
  prompt the clip stops sounding like the prompt's speaker by Part 2's own measure; more than half of X41's clips
  would be refused by Part 2's verify step.
- It is the trade the eighth stage's layered arms are built to test: Lc41 keeps the push of 2.0 towards the prompt
  on layers 2 to 7.

**Consequences, written before any audio of the eighth stage or of `cases_*_v7` was read:**

- In the Tamil held-out round on `cases_ta_v6` (`prosody_ta_grid_confirm_03`, running), X41 is reported and not
  judged, as declared.
- The slow-prompt held-out test of X20 (`prosody_ta_splitslow_confirm_01`, 192483) is cancelled while queued: X20
  is not carried, so its clips could only be reported, and the queue has six places.
- **X42 joins the eighth stage's held-out round on `cases_ta_v7`** (Part 2 speaker and the FLEURS control), judged
  by F1 to F3 as declared for a one-call arm: it holds on unread replies when all three do.
- Hindi has no step 2: X42 there has not been run.
- **Added to the eighth stage, `layer_extra_v1`** (declared here, before any of its audio): **H4X42**, the plan's short
  holds with X42's pushes (text 4.0, prompt 2.0 on every layer), in both languages in the Part 2 speaker's voice,
  with A, the plan and H4 beside it; and **X42 in Hindi**. H4X42 is judged as an architecture arm (K1 to K4 and F3)
  and takes part in the architecture's choice; X42 is judged as a one-call arm (F1 to F3) and takes part in the
  one-call choice. A language's runs are read together.

### Outcome of the Tamil held-out round on `cases_ta_v6` (20 Nov 2026)

`prosody_ta_grid_confirm_03` (192482), 640 clips, judged by `grid_confirm.py --arm H4` (output beside the run). The
fourth fresh replies, read here for the first time. **H4 does not hold in Tamil**: criteria 2 and 3 fail, both by
the upper end of their intervals.

| Part 2 speaker, `cases_ta_v6` | A | plan (Pj) | H4 | X41 (reported) |
|---|---:|---:|---:|---:|
| Facts heard, single replies (of 84) | 76 | 81 | 83 | 83 |
| Facts heard, 15–25 s messages (of 54) | 41 | 53 | 51 | 53 |
| Codes exact (of 12) | 8 | 11 | 12 | 11 |
| Dropped phrases | 13 | 1 | 3 | 0 |
| Marks with a pause | 0.62 | 1.00 | 0.97 | 0.77 |
| Unmarked pauses per reply | 0.15 | 0.12 | 0.20 | 0.11 |
| Places inside a fact with a pause | 1/100 | 0/92 | 2/125 | 2/125 |
| Seconds to generate a single reply | 1.24 | 3.11 | 1.27 | 1.71 |

- H4 against A: facts 83 against 76 (1 holds), unmarked pauses +0.045 [−0.121, +0.227] (2 fails), inside a fact
  +0.022 [−0.067, +0.133] (3 fails), marks +0.35 [+0.27, +0.43] (4 holds), 15–25 s 51 against 41 (5 holds), no phrase
  left silent (6 holds). Second reading against the plan: does not hold (51 against 53 on the longer messages; 52
  asked). Two of its held silences stand inside an amount (`tf04`, between `நாற்பத்தொன்பது` and `ரூபாய்`).
- X41, reported (F3 failed on the development replies): on unread replies it hears what the plan hears in one call,
  83 and 53, no phrase dropped, codes 11 of 12. Its speaker measure on these clips is read with the next speaker job.
- FLEURS control by the six (reported): fails 2 and 3 for H4 (+0.11 [+0.02, +0.21]; +0.09 [0.00, +0.24]); every fact
  heard in every arm.
- Where H4's unmarked pauses are (`grid_pauses.py`, beside the run): 13 in 66 single-reply clips against A's 10, 8 of
  them at the edge of a fact (A 4); 4 directly after the first word of a phrase that follows a held silence (A 3).
  The sixth stage's first-word pattern hardly shows on these replies.

## Eighth stage: layer-disentangled guidance, and the plan's structure in one call (opened 20 Nov 2026, on the user's "start the research, there is no any limit on gpu usage … i need better results including a novel architecture")

The GPU ceiling is lifted (the ledger's budget is unlimited); every other rule of the study stands.

**What the data already says** (mined from the finished clips before this stage; no audio):

1. *Lost words answer to the push towards the text more than to time.* Part 2 speaker, Tamil, one call against the
   current handoff on the same replies and seeds: the plan's length in one call (+16% time) 16 → 11 facts missed of
   108; text 4.0 and prompt 1.0 at the same time 16 → 2, no phrase dropped; prompt 4.0 16 → 31.
2. *The length of the prompt is not the cause.* The team speaker's enrollment alone (14.4 s) drops as many phrases
   as the 22 s Part 2 prompt (0.18 and 0.13 a clip); the studio prompts of 20 to 28 s drop almost none.
3. *Timing lives in the first codebook layer.* In 684 kept grids a frame's silence is read from layer 0 alone with a
   balanced accuracy of 0.92, from layers 1 to 7 with 0.70 to 0.81. The sampler writes layer 0 first (its layer
   penalty).

**Question.** Can the push towards the text be put where content and timing are written (the first codebook layers)
and the push towards the prompt where the voice is (the later layers), so that one call hears what the plan hears,
does not copy a slow prompt's pauses, and keeps the voice? And with the plan's short held silences in the same grid,
does one call then replace the plan: its facts, its comma pauses, without its restarts and its extra calls?

**The architecture: plan-structured, layer-disentangled decoding.** All of it at inference, in the study's own
copy of the package's loop (`infill.fill`), no weights changed:

| Part | What it does | Where it comes from |
|---|---|---|
| The plan's structure in the grid | each phrase its own frames; between two phrases a short silence made of the voice's own pause, held | the sixth stage (H4) |
| Three passes a step | with text and prompt (c), with the text alone (t), with neither (u) | the seventh stage (`split`) |
| Layer-disentangled guidance | layer *l* is scored `c + p_l·(c − t) + x_l·(t − u)`: on the first layers the push towards the text (x) is high and towards the prompt (p) low; on the later layers the package's balance | this stage |

**Arms**, development replies, three seeds, both languages.

| Arm | Calls | Layers 0–1: text, prompt | Layers 2–7: text, prompt | Voices |
|---|---|---|---|---|
| A, the plan | one / one per phrase | 2, 2 | 2, 2 | Part 2 speaker |
| X22 | one | 2, 2 | 2, 2 (three passes: the control) | both |
| X41 | one | 4, 1 | 4, 1 | Part 2 speaker |
| Lc41 | one | 4, 1 | 2, 2 | Part 2 speaker |
| L1c41 | one | 4, 1 on layer 0 only | 2, 2 on layers 1–7 | Part 2 speaker |
| Lc41f3 | one | 4, 1 | 2, 3 | Part 2 speaker |
| H4 | one | 2, 2 | 2, 2; short held silences | Part 2 speaker |
| H4X41 | one | 4, 1 | 4, 1; short held silences | Part 2 speaker |
| H4Lc41 | one | 4, 1 | 2, 2; short held silences (the full architecture) | Part 2 speaker |
| X20, Lc20, Lc40 | one | 2, 0 / 2, 0 / 4, 0 | 2, 0 / 2, 2 / 2, 2 | the slow development prompt (with A and X22) |

**Mining while the pilot was queued** (no audio; exploratory; written before any clip of the pilot was read). From
the kept token grids of step 2 and Part 2's per-clip speaker measure (Part 2 speaker, Tamil):

- *Where the tokens move when the voice goes.* Jensen–Shannon divergence of each arm's token distribution from A's,
  speech frames, by codebook layer (A against A in two halves: 0.020 to 0.035): X42 0.020 to 0.028 and H4 0.015 to
  0.021, at the noise floor in every layer; X41 0.046 to 0.102, in **every** layer, largest in layers 4, 2 and 0.
- *Which layer predicts a clip losing the voice.* Within X41's 72 clips, the correlation of the speaker measure with
  each layer's typicality under A's distribution is 0.80 to 0.89, every layer alike; fitted together no layer
  stands out. When the voice goes, all eight layers go together.
- *Which replies lose it.* Under X41 the loss grows as the reply gets shorter: correlation with the number of
  spoken words +0.42, with the share of English words −0.02 (`one_call_mining.py lengths`; first written as +0.56 and
  +0.11 from source-text words, corrected on 20 Nov). Single replies of 7 to 12 words lose 0.21 to 0.42, messages of
  25 to 39 words 0.06 to 0.19.

So the voice does not appear to sit in the later layers alone; a reading consistent with these figures is that layer
0 is written first, everything after is predicted from it, and a longer clip carries the voice in its own frames.
**Expectation recorded before the pilot is read: Lc41 and L1c41 may lose the voice much as X41 does.** If they keep
it, the layer split works for a reason this mining does not see; if they lose it, the voice is bound to the push
towards the prompt on the first layers too. The rule decides either way.

**Mining, second part: where one call loses its words** (no audio; exploratory; before any clip of this stage was read).
Every one-call clip of the current handoff in the Part 2 speaker's voice over all runs (1,679 clips, 250 dropped
runs of words):

- *The start of a reply.* 59% of the dropped runs found whole in the reply begin in its first third and 6% in the
  last (125 runs, median position 0.27); placing the runs not found whole by their first word, 69% and 8% (250
  runs, median 0.21). *(Corrected on 20 Nov when the figures were computed again with `one_call_mining.py`: first
  written as the second reading alone.)* Per native word, on the 15–25 s messages: words inside a fact are dropped at 0.114 in the
  first third, 0.066 in the middle and 0.010 in the last; other words at 0.060, 0.044 and 0.013. On single replies
  the rates are lower (0.002 to 0.023) and the start shows less.
- *The start is rushed.* Share of a clip's speech time taken by the first third of its words, fully aligned clips
  (an even share is 0.333). Tamil 15–25 s messages: current handoff 0.298, the last third 0.360; the plan 0.346, X42
  0.345, X41 0.334, H4 0.329, X22 0.302. Tamil single replies: 0.300 against the plan's 0.310. Hindi messages: 0.316.
- *The push towards the text stops it.* No dropped run at all under X42 or X41 (72 and 150 clips); X22 1 (8 with the
  second reading), G30 5 (16).

These figures are reproduced by `one_call_mining.py` (`position`, `time-shares`, `layers`, `lengths`); its outputs
are in `outputs/prosody_research/mining/one_call_*.md`.

A reading consistent with this: one call at the generator's length runs through the beginning of a long reply too
fast and makes the time back at the end, and the words it loses on the way are the early ones, often a fact.

**A second expectation, recorded before the pilot is read**: if the push towards the text keeps the words to their
time (above), the held silences of H4X42 should land on their mark more often than H4's. H4 on the Tamil development
replies, Part 2 speaker: 14 of 111 off their mark, 5 inside a fact (with guidance 3.0, H4G30: 14 of 109, 2). Reported
with the pilot, no rule.

**A second family, `push_ta_v1` and `push_hi_v1`** (declared after the mining above, before any audio of it or of
the pilot was read). Step 2 says the voice holds while the push towards the prompt is 2.0 and goes below it. So the
push towards the prompt is kept at 2.0 or more on every layer and the push towards the text raised: X62 (text 6.0,
prompt 2.0), X63 (6.0, 3.0), X84 (8.0, 4.0), with X42 beside them. Part 2 speaker: A, the plan, X42, X62, X63, X84;
the slow development prompt, where X42 has not been run: A, X42, X62, X63. Development replies, three seeds, both
languages. The same criteria (F1 to F3; P1 to P4); these arms join the one-call and the slow-prompt choices of this
stage under the same rules (`layer_pilot.py` reads every run of a language).

**A third line, `slowfix_ta_v1` and `slowfix_hi_v1`: a slow prompt with its pauses cut short, and the push
towards the text** (declared on 20 Nov 2026 while the pilot ran, before any of its audio and before any audio of
this line). Two mechanisms are each measured: the prompt with its own pauses cut to 0.1 s takes the copied pauses away
without losing the voice but in one call loses comma pauses and facts (the fourth pilot; held silences gave the
commas back, Ht); the push towards the text at 4.0 with the push towards the prompt at 2.0 gives one call its facts
and keeps the voice (X42). Together they have not been run. The slow development prompt, development single replies,
three seeds, calibration clips under both prompts: A, the plan under the tightened prompt, At and Ht (the sixth
stage's clips again), and **AtX42** (the tightened prompt, one call, text 4.0, prompt 2.0) and **HtX42** (the same
with the plan's held silences).

*Criteria* for AtX42 and HtX42, per language: S1 facts and codes against A (no more than 2 and 1 fewer); S2 unmarked
pauses per reply against A, the upper end below 0; S3 a share of places inside a fact with a pause no larger than
A's; S4 marks with a pause against A, the lower end not under −0.10 (the comma pauses of the prompt as served are
kept, within a small loss); S5 for HtX42, a phrase left silent in no more than one clip in a hundred; S6 Part 2's
speaker measure against the served prompt, the lower end not under −0.03 and no clip under 0.5. **Carried: among
those that pass, the one with the largest fall in unmarked pauses**, to the held-out round on `cases_*_v7` in the
three held-out slow voices of the language (calibration clips under both prompts there), where it holds for slow
prompts when S1 to S6 hold in two of the three voices. Judged by `layer_pilot.py`.

**Mechanics first, `smoke_v13`**: the layered form with every layer at the package's pushes must give the scalar
split's tokens exactly (recorded at bind time, `layered_equals_split`); the pilot's clips are read only when it does.

*Read on 20 Nov 2026 (`prosody_smoke_13`, 192514, 36 clips, before any pilot clip):* the layered form with every
layer at the package's pushes gives the scalar split's tokens exactly in both languages (`layered_equals_split` true
for `ta05` and `hi05`); the grid loop is the package's (243 and 207 frames, token for token). As in `smoke_v12`, a
batch of three rounds differently from a batch of two on the Hindi reply (first-step agreement 0.939; finished grids
0.13 equal), which is what the control X22 is for. The pilot's clips may be read.

**Criteria and what is carried**, per language. Single replies: repeats averaged within a reply, intervals by
bootstrap over replies; codes read with names written together counted; the speaker measure is Part 2's ECAPA.

- *One call, Part 2 speaker* (X41, Lc41, L1c41, Lc41f3): F1 facts and codes against the plan, F2 no new pauses
  against A, F3 Part 2's speaker measure against the enrollment (seventh stage, unchanged). Reported beside: each
  arm's similarity against X41's, paired. **Carried: among the arms for which F1 to F3 hold, the one with the higher
  mean similarity to the enrollment** (the point of the layer split is the voice); if level to three decimals, more
  facts over both lengths.
- *The architecture* (H4X41, H4Lc41): the grid pilot's K1 (facts and codes against the plan, and the longer
  messages not under A), K2 (marks with a pause against A), K3 (no new pauses against A), K4 (every phrase spoken),
  and F3. **Carried: among those that pass all five, the higher mean similarity**, as above. Reported: the rise in
  pitch after a comma against the plan, seconds to generate.
- *Slow prompt* (X20, Lc20, Lc40): P1 to P4 (seventh stage). **Carried: among those that pass, the one with the
  largest fall in unmarked pauses.**
- *The control*: no difference of a split arm against A is put down to its pushes unless it is larger than X22's.
- Judged by `layer_pilot.py`, written before the audio.

**The held-out round, declared now**, on the fifth set of fresh replies (`cases_*_v7`, frozen before any audio of
this stage: 16 replies with facts, 6 without, 4 messages of 15–25 s a language). Its tables are frozen once the
pilot has chosen, before any of their audio.

- *Part 2 speaker and the FLEURS control*: A, the plan, the carried one-call arm, the carried architecture arm.
  The one-call arm **holds on unread replies** when F1 to F3 hold. The architecture **holds as a one-call
  replacement of the plan for the Part 2 speaker in that language** when K1 to K4 and F3 hold. The control is judged
  by the same and reported.
- *Slow prompts*: the three held-out slow voices of the language, A and the carried slow arm; it **holds for slow
  prompts** when P1 to P4 hold in at least two of the three voices.
- A language in which nothing is carried has no held-out round for that kind of arm.

**Not changed by any of it:** the text (the current handoff), the length the generator's rule gives a call (and the
plan's frames for the grid arms), the prompt, the seed, the model. Nothing is promoted; no listener has heard any
of it.

**Step 3 of the seventh stage is withdrawn before it ran** (`prosody_sampler_03`, 192484, cancelled while queued, no
clip made). The cluster lets this account hold six jobs in the queue, and this stage's pilot repeats most of it:
the Hindi split arms A, the plan, X41 and X22 in both voices, X20 in the slow prompt, and H4X41 in Tamil. What only
it had (Hindi X42, X24, X21, and X41 in the slow prompt) is not run. Three of this stage's submissions were refused by
the same cap and never reached the scheduler; their reservations were dropped from the ledger and they were sent
again when the queue had room.

### The eighth stage's pilot, Part 2 speaker: facts, codes and pauses (20 Nov 2026; Part 2's speaker measure still to be read)

`prosody_ta_layer_fast_01` (192515) and `prosody_hi_layer_fast_01` (192523), 728 requests each, judged by
`layer_pilot.py` (output beside each run). A, the plan, H4 and X41 came out as the earlier pilots' clips. The speaker
job over them is `prosody_spk_07`; until it is read nothing here is carried.

| Part 2 speaker, development replies | Tamil: facts single / 15–25 s | codes | marks with a pause | unmarked pauses, arm − A | Hindi: facts single / 15–25 s | codes | marks with a pause | unmarked pauses, arm − A |
|---|---|---:|---:|---|---|---:|---:|---|
| A | 57 / 35 | 25 | 0.49 | | 60 / 42 | 24 | 0.53 | |
| the plan | 61 / 45 | 27 | 0.95 | | 62 / 45 | 27 | 0.95 | |
| X22 (control) | 57 / 33 | 25 | 0.50 | +0.02 | 60 / 43 | 24 | 0.50 | 0.00 |
| X41 | 62 / 44 | 27 | 0.63 | −0.05 | 62 / 45 | 26 | 0.48 | 0.00 |
| Lc41 | 62 / 45 | 27 | 0.60 | −0.02 | 62 / 45 | **24** | 0.47 | +0.02 |
| L1c41 | 62 / 44 | **24** | 0.50 | −0.05 | 63 / 45 | 27 | 0.36 | +0.02 |
| Lc41f3 | 61 / 44 | 26 | 0.51 | −0.03 | 62 / 45 | **25** | 0.46 | +0.06 |
| H4 | 57 / 38 | 23 | 0.97 | +0.02 | 63 / 45 | 27 | 0.98 | +0.02 |
| H4X41 | 61 / 45 | 27 | 0.93 | −0.03 | 63 / 44 | 26 | 1.00 | +0.02 |
| H4Lc41 | 60 / 45 | 26 | 0.94 | −0.06 | 63 / 45 | 27 | 0.98 | +0.06 |

(bold: F1 fails on codes.)

- **One call**: F1 and F2 hold for X41, Lc41 and Lc41f3 in Tamil and for X41 and L1c41 in Hindi. Every split arm
  hears more than A and drops no phrase (A 7 and 8); the control X22 hears what A hears.
- **The architecture: H4X41 and H4Lc41 pass K1 to K4 in both languages.** In Tamil that is new: H4 alone fails K1
  (57 and 38 facts, 23 codes) and the held silences failed in every earlier Tamil test; with the push towards the
  text in the same grid the facts are the plan's (61 and 60 of 63, 45 of 45), every comma has its pause (0.93 and
  0.94) and there are no new pauses (−0.03 and −0.06 a reply against A). Seconds to generate a 15–25 s message 2.6
  against the plan's 5.4.
- **The prediction about where holds fall** (written before this was read) holds only in part. Tamil, Part 2 speaker:
  held silences off their mark 14 of 111 under H4, 12 of 111 under H4X41 and 12 of 108 under H4Lc41, nearly the same;
  inside a fact 5, 1 and 0. Hindi: none off its mark under any of them (101, 104, 104).
- F3 decides: X41's pushes lost the voice in step 2.

### A sentence-by-sentence variant of the architecture, `sentence_ta_v1` and `sentence_hi_v1` (declared 20 Nov 2026, before any of its audio and before the pilot's speaker table)

**Why.** One call is ready only when all of it is: for a 15–25 s message the architecture's first audio comes after
1.6 to 2.6 s, the plan's first phrase after 0.9 to 1.0 s. One call per *sentence*, with the plan's short held
silences inside each sentence and the plan's 0.5 s between sentences, should start about as soon as the plan and
restart only where a sentence ends (`infill.by_sentence`).

**Arms**, Part 2 speaker, three seeds, calibration clips first: A, the plan, H4X42 and H4Lc41 (one call; the
pilot's clips again), **S4X42** and **S4Lc41** (one call per sentence with the same holds and pushes). Replies: the
development replies of 5 to 25 s and the 15–25 s messages of the earlier fresh sets `cases_*_v2`, `_v3` and `_v5`,
read once already and used here as development material (12 messages a language; 48 of 99 clips a language have more
than one sentence).

**Criteria** for S4X42 and S4Lc41, per language: K1 to K4 against the plan and A and F3, as for the architecture;
and **L, first audio**: on the 15–25 s messages, the seconds to the first audio, S-arm − its one-call counterpart,
paired per message, the upper end of the interval below 0, and the S-arm's mean no more than 1.3 s. **An S-arm that
passes joins the held-out round on `cases_*_v7`** beside the architecture arm the pilot carries, judged there by the
same criteria. Reported: the rise in pitch and the level step at the sentence joins against one call; seconds to
generate a message. Judged by `layer_pilot.py` (L is read from the tables it prints).

### The extra table, `prosody_layer_extra_01` (192568; 20 Nov 2026; the speaker measure still to be read)

The plan's short holds with X42's pushes (H4X42), and Hindi X42, Part 2 speaker, development replies.

| Part 2 speaker | Facts single / 15–25 s | Codes | Marks with a pause | Unmarked pauses, arm − A |
|---|---|---:|---:|---|
| Tamil H4X42 | 61 / **43** (plan 61 / 45) | 27 | 0.92 | −0.03 [−0.21, **+0.16**] |
| Hindi H4X42 | 63 / 45 (plan 62 / 45) | 27 | 1.00 | +0.02 [0.00, +0.05] |
| Hindi X42 (one call) | 60 / 44 | 26 | 0.40 | +0.02 [0.00, +0.05] |

- Tamil H4X42 fails K1 (43 against 45 on the longer messages; 44 asked) and K3 (unmarked pauses, upper end +0.16
  against +0.15). Hindi H4X42 passes K1 to K4; Hindi X42 passes F1 and F2.
- (`layer_pilot.py` first read this run as one language and judged the Tamil arms against a missing plan; it now
  loads each language of a run on its own.)

**Continuity at the plan's comma cuts, the architecture arms against the plan** (`pitch.py`; reported, no rule;
read before the speaker table). Rise in pitch after a comma (st) and the size of the level step (dB), arm − plan:

| Arm | Tamil: rise | Tamil: step | Hindi: rise | Hindi: step |
|---|---|---|---|---|
| H4 | −0.61 [−1.03, −0.27] | −0.65 [−0.99, −0.34] | −0.35 [−0.63, −0.06] | −0.21 [−0.50, +0.07] |
| H4X42 | −0.50 [−1.07, +0.09] | −0.81 [−1.46, −0.19] | −0.25 [−0.47, −0.04] | −0.23 [−0.55, +0.06] |
| H4X41 | −0.46 [−1.15, +0.25] | −0.47 [−0.95, −0.01] | +0.11 [−0.76, +0.88] | +0.45 [−0.16, +1.08] |
| H4Lc41 | −0.22 [−0.93, +0.50] | −0.69 [−1.14, −0.22] | +0.16 [−0.56, +0.83] | +0.39 [−0.01, +0.80] |

With the push towards the prompt kept at 2.0 (H4, H4X42) one call restarts less than the plan in both languages.
Where it is lowered on layers 0–1 the pitch at the cuts varies far more (intervals three times as wide) and the
advantage is gone in Hindi. A reading, not a finding: the prompt's intonation, like its pauses, comes in through
the push towards the prompt on the first layers.

### What the pilot carries, Part 2 speaker (21 Nov 2026; Part 2's speaker measure read from `prosody_spk_06` and `prosody_spk_07`)

F3 against the enrollment alone (the paired difference against A, lower end not under −0.03; no clip under 0.5):

| Arm | Tamil: similarity (A 0.795) | arm − A | under 0.5 | F3 | Hindi: similarity (A 0.774) | arm − A | under 0.5 | F3 |
|---|---:|---|---:|---|---:|---|---:|---|
| X41 | 0.533 | −0.262 [−0.305, −0.214] | 41 | fails | 0.566 | −0.208 [−0.259, −0.158] | 32 | fails |
| X42 | 0.786 | −0.009 [−0.022, +0.004] | 0 | holds | (spk_09) | | | |
| Lc41 | 0.743 | −0.051 [−0.076, −0.029] | 1 | fails | 0.713 | −0.061 [−0.088, −0.035] | 4 | fails |
| L1c41 | 0.782 | −0.013 [−0.024, −0.002] | 0 | holds | 0.768 | −0.006 [−0.017, +0.005] | 0 | holds |
| Lc41f3 | 0.757 | −0.038 [−0.063, −0.020] | 1 | fails | 0.720 | −0.054 [−0.079, −0.032] | 4 | fails |
| H4X41 | 0.728 | −0.067 [−0.090, −0.045] | 2 | fails | 0.652 | −0.122 [−0.188, −0.062] | 22 | fails |
| **H4Lc41** | **0.780** | **−0.015 [−0.023, −0.006]** | **0** | **holds** | 0.728 | −0.046 [−0.076, −0.018] | 3 | fails |
| H4X42 | (spk_09) | | | | (spk_09) | | | |

- **Splitting by layer keeps most of the voice** the all-layer push lost: Tamil 0.533 → 0.743 (Lc41), 0.782
  (L1c41); in the architecture 0.728 → 0.780. The expectation written before (that the layered arms would lose the
  voice as X41 did) was wrong; the revised one, from their tokens, held.
- **Tamil: carried, by the rules.** One call: **X42** (the only arm for which F1 to F3 hold; L1c41 fails F1 on
  codes, 24 of 27). The architecture: **H4Lc41**, the only arm for which K1 to K4 and F3 all hold (H4X42 fails K1 and
  K3 on the extra table). Written to `layer_choice.json`; **the Tamil held-out round in the Part 2 speaker's voice
  and the FLEURS control is frozen as `layer_confirm_ta_v1`**, before any audio of `cases_ta_v7`.
- **Hindi, waiting for `prosody_spk_09`**: one call, L1c41 passes F1 to F3 (and X42 is still to be read); the
  architecture, neither layered arm passes F3, and H4X42 (which passes K1 to K4) is still to be read.
- The slow-prompt arms are judged when their speaker checks are read; their held-out round is a separate table
  (`layer_confirm_slow_*_v1`).
- The sentence variant has not run yet. If an S-arm passes later, `cases_*_v7` will have been read in other arms, and
  its test there is reported as a second look.

### The eighth stage's pilot, slow development prompt, Tamil (20 Nov 2026; the speaker measure still to be read)

`prosody_ta_layer_slow_01` (192562, 315 clips). Speaker job `prosody_spk_08` (192714).

| Tamil, slow development prompt, single replies | Facts (of 63) | Codes | Unmarked pauses per reply | Arm − A | Places inside a fact with a pause | Marks with a pause | Seconds |
|---|---:|---:|---:|---|---:|---:|---:|
| A | 62 | 15 | 3.38 | | 37/132 | 0.96 | 10.8 |
| X22 (control) | 61 | 15 | 3.37 | −0.02 [−0.14, +0.10] | 43/135 | 0.96 | 10.8 |
| X20 (no push towards the prompt on any layer) | 63 | 15 | 2.46 | −0.92 [−1.32, −0.52] | 34/154 | 0.98 | 9.9 |
| Lc20 (none on layers 0–1; the package's on 2–7) | 63 | 15 | 2.51 | −0.87 [−1.19, −0.54] | 33/148 | 0.96 | 10.1 |
| Lc40 (text 4.0 and none towards the prompt on layers 0–1) | 63 | 15 | 2.24 | −1.14 [−1.62, −0.71] | 26/146 | 0.90 | 10.2 |

- P1 to P3 hold for X20, Lc20 and Lc40. **Taking the push towards the prompt away on layers 0 and 1 alone removes as
  many of the copied pauses as taking it away everywhere** (−0.87 against −0.92), which is what timing in layer 0
  predicts. Lc40 removes the most.
- X20 lost the voice in step 2 (0.638 against 0.813 to the served prompt). Whether Lc20 and Lc40 keep it is P4.

### The eighth stage's pilot, slow development prompt, Hindi (20 Nov 2026; the speaker measure still to be read)

`prosody_hi_layer_slow_01` (192564, 315 clips).

| Hindi, slow development prompt, single replies | Facts (of 63) | Codes | Unmarked pauses per reply | Arm − A | Places inside a fact with a pause | Marks with a pause | Seconds |
|---|---:|---:|---:|---|---:|---:|---:|
| A | 63 | 15 | 1.14 | | 8/80 | 0.98 | 8.3 |
| X22 (control) | 63 | 15 | 1.17 | +0.03 [−0.06, +0.16] | 7/78 | 0.96 | 8.4 |
| X20 | 63 | 14 | 0.70 | −0.44 [−0.73, −0.18] | 7/120 | 0.88 | 7.6 |
| Lc20 | 63 | 15 | 0.60 | −0.54 [−0.81, −0.29] | 6/94 | 0.95 | 7.7 |
| Lc40 | 63 | 15 | 0.71 | −0.43 [−0.79, −0.03] | 5/96 | 0.93 | 7.9 |

P1 to P3 hold for all three; **Lc20 removes the most here**, about half of the copied pauses, with every fact and code.
Token divergence from A, layers 2–7: Lc20 0.024–0.031, X20 0.038–0.077 (paired floor, X22: 0.007–0.011).

**The pilot's tokens, read before its speaker table** (`one_call_mining.py layers`; exploratory, no rule). Divergence of
each arm's token distribution from A's, by codebook layer, on the same replies and seeds; the paired floor is X22
against A (0.004 to 0.013):

| Arm | Layers 0–1 | Layers 2–7 |
|---|---|---|
| X41 (every layer pushed), Tamil / Hindi | 0.066–0.078 / 0.066–0.090 | 0.046–0.102 / 0.050–0.099 |
| Lc41, Tamil / Hindi | 0.039–0.060 / 0.046–0.076 | 0.022–0.026 / 0.033–0.042 |
| L1c41 (layer 0 only), Tamil / Hindi | 0.021–0.046 / 0.020–0.048 | 0.015–0.021 / 0.018–0.025 |
| H4Lc41, Tamil / Hindi | 0.032–0.044 / 0.042–0.062 | 0.019–0.025 / 0.029–0.036 |
| X20, slow prompt, Tamil | 0.039–0.045 | 0.033–0.065 |
| Lc20, slow prompt, Tamil | 0.040–0.047 | 0.021–0.029 |

The layered arms change layers 0 and 1 and leave the later layers close to A's, where X41 and X20 moved all of
them. This revises the expectation written above from step 2's tokens ("Lc41 may lose the voice much as X41 does"):
under X41 every layer was pushed; under the layered arms the later layers keep the package's pushes and stay near
the current handoff's tokens. Whether that keeps the voice is F3 and P4.

### The Tamil held-out round on `cases_ta_v7`, before its speaker measure (21 Nov 2026)

`prosody_ta_layer_confirm_01` (192836, 640 clips), judged by `layer_pilot.py --held-out`; the speaker job is
`prosody_spk_10`. The fifth fresh replies, read here for the first time.

| Tamil, Part 2 speaker, `cases_ta_v7` | Facts single (of 81) | 15–25 s (of 51) | Codes (of 18) | Dropped phrases | Marks with a pause | Unmarked pauses, arm − A | Inside a fact, arm − A |
|---|---:|---:|---:|---:|---:|---|---|
| A | 77 | 44 | 15 | 19 | 0.48 | | |
| the plan | 78 | 47 | 17 | 1 | 1.00 | | |
| **H4Lc41** | **81** | **51** | **18** | 0 | 0.94 | −0.03 [−0.23, **+0.18**] | 0.00 [−0.07, +0.07] |
| X42 (one call) | 80 | 50 | 18 | 6 | 0.61 | −0.15 [−0.29, −0.02] | −0.04 [−0.11, 0.00] |

- **H4Lc41, the architecture, hears every fact and every code on unread replies**, more than the plan (78, 47, 17)
  and the current handoff (77, 44, 15), with a pause at 0.94 of the marks. **K3 fails by the upper end of the
  unmarked pauses** (+0.18 against +0.15); K1, K2 and K4 hold. By the rule it does not hold as a replacement of the
  plan, whatever F3 says.
- X42 in one call: F1 and F2 hold (80 and 50, codes 18 of 18, fewer unmarked pauses than A); F3 waits.
- FLEURS control (reported): H4Lc41 hears 81, 51 and 18 (the plan 78, 48, 14); X42 80, 51, 18.

### The second family and the third line, before their speaker measure (21 Nov 2026)

`prosody_ta_push_01` (192651), `prosody_hi_push_01` (192691), `prosody_ta_slowfix_02` (192709),
`prosody_hi_slowfix_01` (192710); speaker job `prosody_spk_10`.

- **Second family, Part 2 speaker.** X62 (text 6.0, prompt 2.0) passes F1 and F2 in both languages and hears more
  than X42: Tamil 63, 45 and 27 of 63, 45 and 27 (X42 61, 44, 26; the plan 61, 45, 27); Hindi 62, 45, 27. X63 and X84
  fail F1 in Tamil (42 and 41 on the longer messages) and pass in Hindi.
- **Second family, slow prompt.** With the push towards the prompt kept at 2.0 or more, the copied pauses do not
  fall by the rule: unmarked pauses against A, Tamil X42 −0.16 [−0.57, +0.22], X62 −0.33 [−0.71, +0.05], X63 −0.37
  [−0.76, 0.00]; Hindi −0.19, −0.32, −0.14, every interval reaching 0. The push towards the prompt carries them.
- **Third line, slow prompt** (S1 to S5; S6 waits):

| Slow development prompt | Tamil: facts | codes | marks with a pause | unmarked pauses | arm − A | Hindi: facts | codes | marks | unmarked | arm − A |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| A | 62 | 15 | 0.96 | 3.38 | | 63 | 15 | 0.98 | 1.14 | |
| At (reference) | 56 | 10 | 0.50 | 1.38 | −2.00 | 61 | 13 | 0.47 | 0.37 | −0.78 |
| Ht (reference) | 63 | 15 | 0.95 | 1.40 | −1.98 | 63 | 15 | 1.00 | 0.46 | −0.68 |
| AtX42 | 63 | 15 | 0.74 | 1.40 | −1.98 [−2.49, −1.52] | 63 | 15 | 0.72 | 0.37 | −0.78 [−1.05, −0.51] |
| **HtX42** | 62 | 14 | **1.00** | 1.51 | −1.87 [−2.37, −1.43] | 63 | 15 | **1.00** | 0.56 | −0.59 [−0.83, −0.37] |

  The push towards the text gives the tightened prompt its facts and codes back in one call (Tamil 56 → 63 facts,
  10 → 15 codes) but not its comma pauses (0.74; S4 fails). **HtX42 passes S1 to S5 in both languages**; Ht (the
  sixth stage's arm, a reference here) misses S4 in Tamil by its lower end (−0.16 against −0.10).

### What the pilot carries: Hindi, and the slow prompts' layered arms (21 Nov 2026; `prosody_spk_08`, `prosody_spk_09`)

| Arm | Similarity (A) | arm − A | under 0.5 | F3 / P4 |
|---|---|---|---:|---|
| Hindi Part 2 speaker, X42 | 0.773 (0.774) | −0.001 [−0.010, +0.009] | 0 | holds |
| Hindi Part 2 speaker, **H4X42** | 0.766 | −0.008 [−0.015, 0.000] | 0 | **holds** |
| Tamil Part 2 speaker, H4X42 | 0.778 (0.795) | −0.017 [−0.026, −0.007] | 0 | holds (K1 and K3 fail) |
| Tamil slow prompt, Lc20 | 0.759 (0.813) | −0.054 [−0.073, −0.037] | 3 | **fails** |
| Tamil slow prompt, Lc40 | 0.644 | −0.169 [−0.214, −0.126] | 12 | fails |
| Hindi slow prompt, Lc20 | 0.740 (0.815) | −0.075 [−0.134, −0.030] | 7 | **fails** |
| Hindi slow prompt, Lc40 | 0.586 | −0.228 [−0.296, −0.167] | 23 | fails |
| Hindi slow prompt, X20 | 0.614 | −0.201 [−0.270, −0.141] | 11 | fails |

- **Hindi, the architecture: H4X42 is carried** (the only arm for which K1 to K4 and F3 hold; H4Lc41 and H4X41 fail
  F3). **One call**: X42 and L1c41 pass F1 to F3, X42 with the higher similarity; X62 passes F1 and F2 and waits for
  `prosody_spk_10`. **The Hindi held-out round is frozen as `layer_confirm_hi_v1`** with H4X42, X42 and X62, before
  any audio of `cases_hi_v7`; the one-call arm it judges is the one the pilot's rule picks between X42 and X62 from the
  pilot's own speaker data, and the other is reported.
- **For slow prompts the layer split does not keep the voice.** Taking the push towards the prompt off layers 0 and
  1 removed the copied pauses (above) and lowered the similarity to the served prompt by 0.05 to 0.08, with clips
  under Part 2's 0.5 in both languages. Unlike the Part 2 speaker's prompt, the slow prompts' voice is carried on
  the first layers too. The slow candidate left is the third line's HtX42 (the push towards the prompt kept at 2.0),
  whose P4 waits for `prosody_spk_10`.

### The speaker measure of the Tamil held-out round, the second family and the third line (21 Nov 2026; `prosody_spk_10`, 194209)

| Arm | Similarity (A) | arm − A | under 0.5 | F3 / P4 |
|---|---|---|---:|---|
| Tamil held-out (`cases_ta_v7`), Part 2 speaker, **X42** | 0.791 (0.809) | −0.018 [−0.028, −0.008] | 0 | **holds** |
| Tamil held-out, Part 2 speaker, H4Lc41 | 0.795 | −0.014 [−0.023, −0.005] | 0 | holds (K3 fails) |
| Tamil held-out, FLEURS control, X42 | 0.747 (0.807) | −0.060 [−0.073, −0.049] | 0 | fails (reported) |
| Tamil held-out, FLEURS control, H4Lc41 | 0.731 | −0.076 [−0.098, −0.057] | 0 | fails (reported) |
| Tamil, Part 2 speaker, X62 / X63 / X84 | 0.558 / 0.766 / 0.760 (0.795) | −0.237 / −0.029 / −0.035 | 40 / 0 / 0 | fail |
| Hindi, Part 2 speaker, X62 / X63 / X84 | 0.613 / 0.766 / 0.746 (0.774) | −0.161 / −0.008 [−0.017, +0.001] / −0.028 | 30 / 0 / 0 | fails / holds / fails |
| Tamil slow prompt, HtX42 | 0.778 (0.813) | −0.035 [−0.042, −0.027] | 0 | **fails** |
| Hindi slow prompt, HtX42 | 0.788 (0.815) | −0.026 [−0.032, −0.021] | 0 | **fails** |
| Tamil / Hindi slow prompt, AtX42 | 0.768 / 0.772 | −0.045 / −0.042 | 0 | fail |
| Tamil / Hindi slow prompt, Ht (reference) | 0.799 / 0.806 | −0.013 / −0.008 | 0 | hold |

- **The Tamil held-out round: one call holds, the architecture does not.** X42 (text 4.0, prompt 2.0, one call)
  passes F1 to F3 on the fifth fresh Tamil replies, read for the first time: 80 of 81 facts in single replies, 50 of
  51 in the 15–25 s messages, 18 of 18 codes (A 77, 44, 15; the plan 78, 47, 17), fewer unmarked pauses than A
  (−0.15 [−0.29, −0.02]) and Part 2's speaker measure within its bound. It is the first change of the generator's
  guidance confirmed on unread replies by rules written before them, for one voice in one language. H4Lc41 hears
  every fact and code (81, 51, 18) and keeps the voice, and fails K3 by the upper end of its unmarked pauses (+0.18
  against +0.15): it does not hold as a replacement of the plan.
- **Hindi: X62 fails F3** on the pilot's development replies (30 clips under 0.5). By the rule written with the
  freeze (above), the one-call arm the Hindi held-out round judges is X42; `layer_choice.json` records it
  (`judged_one_call`) before any audio of `cases_hi_v7` (`prosody_hi_layer_confirm_01`, 194251, queued when written).
  X63 passes F1 to F3 in Hindi; X42 has the higher similarity, so nothing changes.
- **The slow prompts: nothing carried.** HtX42 passes S1 to S5 and fails S6 (P4) in both languages by the lower end
  of the speaker measure (−0.042 and −0.032 against −0.03). `layer_confirm_slow_*` is not run.
- **The push towards the text costs the voice.** In every voice where it was measured, raising it above the push
  towards the prompt lowers the similarity: X62 against X42, −0.23 and −0.16 in the Part 2 speaker's voice; X42 in
  the FLEURS control −0.06 and in the slow prompt −0.03 to −0.04. Raising the push towards the prompt with it (X63,
  X84) brings part of the voice back and, in Tamil, loses facts on the longer messages.

### Outcome of the sentence-by-sentence variant (21 Nov 2026; `prosody_ta_sentence_02`, 194210, and `prosody_hi_sentence_01`, 194214; Part 2's speaker measure `prosody_spk_11` still to be read)

Part 2 speaker; development replies and twelve 15–25 s messages a language; three seeds. Facts single (of 63) /
15–25 s (of 45) / codes (of 27); unmarked pauses a reply against A; first audio on the 15–25 s messages.

| Arm | Tamil: facts | unmarked, arm − A | first audio (s), arm − one call | Hindi: facts | unmarked, arm − A | first audio (s), arm − one call |
|---|---|---|---|---|---|---|
| A | 57 / 35 / 25 | | | 60 / 42 / 24 | | |
| the plan | 61 / 45 / 27 | | | 62 / 45 / 27 | | |
| H4X42 (one call) | 61 / 43 / 27 | −0.03 [−0.21, +0.16] | | 63 / 45 / 27 | +0.02 [0.00, +0.05] | |
| H4Lc41 (one call) | 60 / 45 / 26 | −0.06 [−0.21, +0.08] | | 63 / 45 / 27 | +0.06 [+0.02, +0.13] | |
| **S4X42** | 61 / 45 / 27 | **−0.13 [−0.24, −0.02]** | 1.67; −0.88 [−1.03, −0.75] | 63 / 45 / 27 | +0.02 [0.00, +0.05] | 1.46; −0.83 [−0.95, −0.72] |
| S4Lc41 | 60 / 44 / 26 | −0.11 [−0.22, −0.02] | 1.69; −0.87 [−1.02, −0.75] | 63 / 45 / 27 | +0.06 [+0.02, +0.13] | 1.48; −0.83 [−0.94, −0.71] |

- **K1 to K4 hold for both sentence arms in both languages**; in Tamil the sentence arms are the first one-grid
  arrangement whose unmarked pauses are below A's with the whole interval (S4X42 −0.13 [−0.24, −0.02]), where the
  same holds and pushes in one call fail K1 and K3 (H4X42) on these replies. Marks with a pause 0.98 in both.
- **L fails in both languages by the cap on the mean**: the first audio comes 0.83 to 0.88 s sooner than the same
  arm in one call, but at 1.46 to 1.69 s against the 1.3 s written. **Nothing of this line is carried**, whatever F3
  says. A 15–25 s message takes 4.0 to 4.3 s to generate sentence by sentence against 2.3 to 2.6 s in one call and
  5.5 to 5.9 s for the plan.
- **F3, read from `prosody_spk_11` (194383) after the rest:** S4X42 keeps the voice best of every arrangement of the
  eighth and ninth stages so far, Tamil 0.802 (arm − A −0.005 [−0.014, +0.004]), Hindi 0.780 (−0.003 [−0.009,
  +0.003]); S4Lc41 holds in Tamil (−0.012) and fails in Hindi (−0.055 [−0.078, −0.034], 2 clips under 0.5). **S4X42
  passes every criterion of the line in both languages but L**, which it misses by its mean (1.67 and 1.46 s against
  1.3 s). By the rule it is not carried; it is the nearest miss of the stage, and a later test of it would need a new
  declaration (for instance a first sentence capped in length), not a looser L read on these clips.
- The reading, not a finding: one call per sentence cuts each grid where a reply's own sentences end, and the Tamil
  pauses after a phrase's first word do not occur. Whether that comes from the shorter grid, from the room each
  sentence gets (each sentence is its own call under the length rule), or from the restart is not separated here.

### The sentence line's follow-up: the first call capped, `firstcap_ta_v1` and `firstcap_hi_v1` (declared 21 Nov 2026 after the sentence pilot was read, before any audio of the arm)

**Why.** S4X42 failed only L, by its mean: the first call is the whole first sentence, and on the 15–25 s messages
that takes 1.46 to 1.69 s to generate. **The change** (`infill.first_capped`, grid key `first_cap_s`): when the first
sentence's planned speech is longer than 5.0 s, the first call covers only the longest run of its first phrases
within 5.0 s (at least one phrase), the rest of that sentence is the next call, and the two are joined with the plan's
pause at that mark; every other sentence is one call as before. Arm **S4X42c**.

**Run**: the sentence pilot's replies and seeds (development replies and the 15–25 s messages of `cases_*_v2`, `_v3`
and `_v5`), the Part 2 speaker, calibration clips first: A, the plan, H4X42, S4X42 (the sentence pilot's clips again)
and S4X42c. **Criteria**: the sentence line's, unchanged (K1 to K4 and F3; L against H4X42: the upper end below 0 and
the mean no more than 1.3 s). **Carried**: S4X42c if every criterion holds, to the ninth stage's held-out round on
`cases_*_v8`. Reported: S4X42c against S4X42 (facts, unmarked pauses, the restart in pitch at the extra cut).

*Mechanics read on 21 Nov 2026 (`prosody_smoke_16`, 194400, 185 s; two 15–25 s messages a language, one seed), and
an arm added before any pilot audio:* the cap works (the first call is the first phrase; a first phrase longer than
5 s stays whole, `ta_mid2` 153 frames) and every phrase is spoken, but the first audio falls only from 1.45–1.69 s to
1.19–1.54 s: a call's cost is mostly fixed (an 86-frame call took 1.36 s, a 184-frame one 1.62 s), since every step
reads the whole prompt, three times under the split. The plan's own first phrase, with the package's two rows, came
in 0.92 to 1.11 s. **Added: S4X42p**, S4X42c with its first call under the package's own guidance (`first_plain`;
the phrase plan's setting for that one phrase, with the plan's short holds there being none inside one phrase), the
rest as S4X42. Same criteria; if both S4X42c and S4X42p pass, the higher similarity, then more facts, is carried.

### Outcome of the Hindi held-out round on `cases_hi_v7` (21 Nov 2026; `prosody_hi_layer_confirm_01`, 194251; `prosody_spk_12`, 194456)

The fifth fresh Hindi replies, read here for the first time. Judged by `layer_pilot.py --held-out`.

| Hindi, Part 2 speaker, `cases_hi_v7` | Facts single (of 81) | 15–25 s (of 54) | Codes (of 15) | Marks with a pause | Unmarked pauses, arm − A | Similarity to the enrollment (arm − A) | Generation, 15–25 s (s) |
|---|---:|---:|---:|---:|---|---|---:|
| A | 77 | 39 | 10 | 0.33 | | | 1.50 |
| the plan | 81 | 54 | 15 | 1.00 | | | 8.13 |
| **H4X42** (the architecture) | **81** | **54** | **15** | **1.00** | +0.045 [0.000, +0.091] | 0.769 (−0.005 [−0.012, +0.002]), 0 under 0.5 | **2.40** |
| X42 (one call, judged) | 76 | 51 | 11 | 0.25 | +0.030; inside a fact +0.051 [0.000, +0.128] | 0.769 (−0.005) | 2.15 |
| X62 (reported) | 79 | 53 | 14 | 0.32 | 0.000 | 0.659 (−0.115), 18 under 0.5 | 2.15 |

- **The architecture holds in Hindi: H4X42 passes K1 to K4 and F3 on unread replies.** One call with the plan's short
  held silences and the two pushes set apart hears every fact and every code the plan hears, pauses at every mark,
  adds no unmarked pause beyond the bound, keeps Part 2's speaker within it, and makes a 15–25 s message in 2.4 s
  against the plan's 8.1 s. With the seventh stage's H4 (the same holds, the package's pushes; `cases_hi_v6`) it is
  the second one-call arrangement confirmed for this voice in Hindi, now with every fact on the longer messages
  (H4 had 46 of 48 there).
- **One call without the holds does not hold in Hindi**: X42 hears fewer facts than the plan (76 and 51; codes 11
  against 15) and adds pauses inside facts (F1 and F2 fail). In Tamil it held (above): the push towards the text
  recovers the lost words of the Tamil voice, not of the Hindi one.
- **FLEURS control (reported):** both pushes cost that voice heavily (X42 −0.146, 15 clips under 0.5; H4X42 −0.133,
  14 under 0.5; X62 −0.484). Whatever is confirmed here is confirmed for the Part 2 speaker's prompt only; the
  ninth stage's anchored order is the candidate for other voices.

### The first call capped, before the speaker measure (21 Nov 2026; `prosody_ta_firstcap_01`, 194421, `prosody_hi_firstcap_01`, 194422)

| Part 2 speaker | Tamil: facts single / 15–25 s / codes | unmarked, arm − A | first audio (s); − H4X42 | Hindi: facts | unmarked, arm − A | first audio (s); − H4X42 |
|---|---|---|---|---|---|---|
| H4X42 (one call) | 61 / 43 / 27 | −0.03 [−0.21, +0.16] | | 63 / 45 / 27 | +0.02 [0.00, +0.05] | |
| S4X42 | 61 / 45 / 27 | −0.13 [−0.24, −0.02] | 1.67; −0.88 | 63 / 45 / 27 | +0.02 | 1.46; −0.83 |
| S4X42c (first call ≤ 5 s) | 61 / 44 / 26 | −0.06 [−0.16, +0.03] | **1.41**; −1.13 | 63 / 45 / 27 | +0.02 | 1.22; −1.08 [−1.20, −0.95] |
| **S4X42p** (… under the package's guidance) | 61 / 44 / 26 | −0.08 [−0.21, +0.03] | **1.04**; −1.50 [−1.64, −1.38] | 63 / 45 / 27 | +0.02 | **0.93**; −1.37 [−1.49, −1.25] |

- **S4X42p passes K1 to K4 and L in both languages**; S4X42c passes them in Hindi and misses L in Tamil (1.41 s).
  The first audio of S4X42p is the plan's (the plan's first phrase: 0.9 to 1.1 s). F3 waits for `prosody_spk_14`.
- **F3, read from `prosody_spk_14` (194528):** S4X42p keeps the voice in both languages, Tamil 0.806 (arm − A
  −0.000 [−0.011, +0.009]), Hindi 0.785 (+0.002 [−0.003, +0.007]); S4X42c 0.799 and 0.784. **S4X42p passes every
  criterion of the sentence line in both languages and is carried** to the ninth stage's held-out round on
  `cases_*_v8` (`anchor_choice.json`, written before any of its audio; `anchor_confirm_ta_v1`, `anchor_confirm_hi_v1`:
  the Part 2 speaker and the FLEURS control, A, the plan, S4X42p, and H4X42 as the reference of L only; judged by
  `layer_pilot.py --held-out` with the sentence line's criteria, K1 to K4, L and F3, for S4X42p alone).

## Ninth stage: the voice-anchored order of the two pushes (declared 21 Nov 2026, before any of its audio)

**Why.** Written as a sum of rows, the eighth stage's split is `(1 + p) c + (x − p) t − x u`: a push towards the
text (x) above the push towards the prompt (p) *adds* the row `t`, which sees the reply's text and no prompt, a
generic voice. That is where the voice goes (last section).

**The change** (`infill.guided_voice`, `infill.third_inputs(anchor="voice")`). The third row sees the prompt and not
the reply's text: `q`, the package's own inputs with an empty reply text (style, the prompt's text, the prompt's
audio, the target). The two pushes are taken in the other order, `c + x (c − q) + p (q − u)` =
`(1 + x) c + (p − x) q − p u`: what the reply's text adds is measured with the voice present on both sides, and a
stronger push towards the text subtracts the textless row in the same voice instead of adding a voiceless one. Equal
pushes are again the package's guidance. The order is the one of two-condition guidance in image editing (the image
condition first, the text push given it; Brooks, Holynski and Efros, InstructPix2Pix, 2023). It is not known whether
OmniVoice has seen a prompt with nothing to say in training; if `q` writes silence, `c − q` pushes away from silence
everywhere and pauses at marks may go in one call (the holds write them into the grid).

**Hypothesis, written before the audio.** At the same pushes, V42 keeps more of the voice than X42 where X42 loses
it (the FLEURS control, the slow prompt) and as much in the Part 2 speaker's voice; a stronger push towards the text
(V62, V82) keeps the voice where X62 lost it, and so may hear more than X42.

**Arms** (`design.ANCHORED`, `design.GRID`): V22 (the control: both pushes at 2.0 through the anchored three-row
path), V42, V62, V82 (text 4, 6, 8; prompt 2.0); H4V42, H4V62 (the plan's short holds made of the model's own pause,
H4, with those pushes); AtV42 and HtV42 (the tightened slow prompt in one call, and with the plan's held silences,
as AtX42 and HtX42). In the same runs, as references: A, the carried plan, X42, H4X42; HtX42 in the slow prompt.

**Runs.** `anchor_fast_ta_v1`, `anchor_fast_hi_v1`: development replies, three seeds; the Part 2 speaker (calibration
clips first; single replies and the 15–25 s messages): A, the plan, X42, V22, V42, V62, V82, H4X42, H4V42, H4V62;
the FLEURS control voice on the same replies: A, the plan (F1 is read against it), X42, V42, V62. `anchor_slow_ta_v1`, `anchor_slow_hi_v1`: the slow
development prompt, single development replies, three seeds, calibration clips under both prompts: A, the plan under
the tightened prompt, X42, V42, V62, AtV42, HtX42, HtV42. **Mechanics first, `smoke_v14`** (one development reply
and one 15–25 s message a language, Part 2 speaker, one seed: A, V22, V42, H4V42): the bind stage runs
`split_parity(anchor="voice")`; the pilot is read only when the anchored path repeats itself exactly, its third row
agrees with the same sequence run alone and unpadded as closely as the eighth stage's third row did, and equal
pushes give the package's guided scores at the first step to fp16 rounding.

**Criteria**, unchanged from the eighth stage: one call in the Part 2 speaker's voice F1 to F3; the architecture K1
to K4 and F3; the slow prompt in one call P1 to P4; the tightened slow prompt S1 to S6 (S5 where there are holds).
**A new comparison, N1**: V42 − X42 and V62 − X62 in similarity, paired per reply, in each voice; the hypothesis
holds in a voice when the lower end of V42 − X42 is above 0 (reported in every voice).

*Mechanics read on 21 Nov 2026 (`prosody_smoke_14`, 194288, 192 s, 36 clips, before any pilot clip):* the anchored
path repeats itself exactly (`ta05`, `hi05`); its third row, the prompt without the reply's text, equals the same
sequence run alone and unpadded to the last bit in both languages (the eighth stage's third row missed that in Hindi,
0.963 of the most likely tokens); equal pushes give the package's guided scores at the first step to 4e-6 and 8e-6.
The third row is not the conditional row (mean |c − q| 0.39 and 0.55). As in `smoke_v12`/`_v13`, a batch of three
rounds differently from a batch of two on the Hindi reply (first-step agreement 0.939), which V22 controls. The
grid loop is the package's (243 and 207 frames, token for token). The pilot's clips may be read.

*21 Nov 2026, before any clip of the run was read:* `prosody_hi_anchor_fast_01` (194327) stopped with an error on
the FLEURS control's `hi_mid3`, which under that prompt runs past the 30 s the package generates in one piece (32 s
by its length rule; the Tamil messages reach 28 s). The Hindi table is sent again as `anchor_fast_hi_v2`, the same
less that message in the FLEURS voice (15 clips), as `prosody_hi_anchor_fast_02`. Nothing else changes.

**What is carried**, per language, judged by `layer_pilot.py` (the eighth stage's choice rules within each kind):
- Part 2 speaker, one call: the chosen V arm replaces X42 only if it passes F1 to F3 and either its similarity
  against X42 (paired) has a lower end above 0, or it hears more facts and codes over both lengths than X42 with
  that lower end not under −0.01. Otherwise X42 stays (confirmed in Tamil, judged in Hindi).
- Part 2 speaker, the architecture: an H4V arm that passes K1 to K4 and F3 is carried to a held-out round in Tamil
  (where nothing holds) and, in Hindi, beside H4X42 when its similarity against H4X42 has a lower end not under
  −0.01.
- The slow prompt: among the V arms that pass (P1 to P4 in one call; S1 to S6 under the tightened prompt), the one
  with the largest fall in unmarked pauses, to a held-out round in the three held-out slow voices (two of three).
- The FLEURS control: judged by F1 to F3 against its served prompt and N1, reported, never carried.

The held-out round, if anything is carried, is on fresh replies (`cases_*_v8`) written before any audio of them.

### The ninth stage's slow-prompt pilot, with Part 2's speaker measure (21 Nov 2026; `prosody_ta_anchor_slow_01`, 194328, `prosody_hi_anchor_slow_01`, 194334; `prosody_spk_12`, 194456)

**N1 holds in every pair, in both languages: at the same pushes the voice-anchored order keeps more of the slow
prompt's voice than the eighth stage's order** (similarity to the served prompt, paired; the eighth stage's arm from
the same run, or from the run where it was made, same replies and seeds):

| Slow development prompt | V42 − X42 | V62 − X62 | HtV42 − HtX42 | AtV42 − AtX42 |
|---|---|---|---|---|
| Tamil | +0.024 [+0.014, +0.033] | +0.070 [+0.046, +0.098] | +0.013 [+0.005, +0.021] | +0.013 [+0.004, +0.021] |
| Hindi | +0.038 [+0.031, +0.045] | +0.170 [+0.110, +0.239] | +0.020 [+0.013, +0.027] | +0.024 [+0.018, +0.030] |

| Slow development prompt | facts / codes | unmarked pauses a reply (arm − A) | marks with a pause | similarity (arm − A) | verdict |
|---|---|---|---|---|---|
| Tamil A | 62 / 15 | 3.38 | 0.96 | 0.813 | |
| Tamil HtX42 (reference) | 62 / 14 | 1.51 (−1.87) | 1.00 | 0.778 (−0.035) | fails S6 |
| Tamil **HtV42** | 62 / **13** | 1.32 (−2.06 [−2.71, −1.49]) | 0.97 | 0.791 (−0.021 [−0.028, −0.015]) | **fails S1** (codes) |
| Tamil V42 / V62, one call | 60 / 15; 63 / 15 | 3.40; 3.35 | 1.00; 0.91 | 0.798; 0.776 | fail P2 |
| Hindi A | 63 / 15 | 1.14 | 0.98 | 0.815 | |
| Hindi HtX42 (reference) | 63 / 15 | 0.56 (−0.59) | 1.00 | 0.788 (−0.026) | fails S6 |
| Hindi **HtV42** | 63 / 15 | 0.60 (−0.54 [−0.83, −0.25]) | 1.00 | **0.808 (−0.006 [−0.013, −0.000])** | **holds, S1 to S6** |
| Hindi AtV42 | 63 / 15 | 0.65 | 0.42 | 0.796 | fails S4 |
| Hindi V42 / V62, one call | 63 / 15 | 1.21; 1.33 | 0.98; 0.93 | 0.820 (+0.006); 0.816 | fail P2 |

- **Hindi: HtV42 is carried** to the held-out slow voices on `cases_hi_v8` (`anchor_choice.json`, written before any
  audio of them; `anchor_confirm_slow_hi_v1`: the three held-out slow voices, A, the plan under the tightened prompt
  and HtV42, calibration under both prompts; it holds for slow prompts when S1 to S6 hold in two of the three).
  The eighth stage's HtX42 missed S6 by its lower end; the anchored order brings the voice back within the bound.
- **Tamil: nothing carried.** HtV42 keeps the voice and removes the most copied pauses of any arm (3.38 → 1.32 a
  reply) but loses two spelled codes (13 against 15; S1 allows one).
- **In one call, neither order removes a slow prompt's copied pauses**: V42 and V62 leave them where A has them
  (P2 fails), as the eighth stage found for X42; the prompt's pauses come in through the push towards the prompt,
  which the anchored order keeps. The anchoring is a remedy for the voice, not for the pauses.

### Outcome of the Hindi slow held-out round on `cases_hi_v8` (21 Nov 2026; `prosody_hi_anchor_confirm_slow_01`, 194482; `prosody_spk_17`, 194549)

The sixth fresh Hindi replies, read here for the first time, in the three held-out slow voices. HtV42 against A:

| Held-out slow voice | facts / codes (A) | unmarked pauses a reply, A → HtV42 (arm − A) | marks with a pause | similarity to the served prompt (arm − A) | S1–S6 |
|---|---|---|---|---|---|
| `v3_bn_male_bn_hi` | 81 / 9 (80 / 9) | 0.48 → 0.14 (−0.35 [−0.55, −0.17]) | 1.00 | 0.871 (−0.017 [−0.026, −0.010]) | **hold** |
| `v3_gu_female_en_hi` | 81 / 9 (81 / 9) | 3.70 → 0.70 (−3.00 [−3.52, −2.49]) | 1.00 | 0.812 (**−0.035 [−0.042, −0.029]**) | S6 fails |
| `v3_gu_male_en_hi` | 80 / 9 (79 / 9) | 1.24 → 1.00 (**−0.24 [−0.56, +0.08]**) | 1.00 | 0.907 (−0.001) | S2 fails |

- **It does not hold for slow prompts in Hindi: one voice of three.** In the voice that pauses most (3.70 copied
  pauses a reply) HtV42 removes four in five of them, with every fact and code and a pause at every mark, and
  loses 0.035 of similarity, just past the bound; in the voice that pauses least the fall is not sure. The pattern
  of the sixth and eighth stages repeats: the more copied pauses a slow prompt has, the more the tightened prompt
  removes, and the more of the voice goes with them.

### The ninth stage's pilot, Part 2 speaker and FLEURS control, Tamil (21 Nov 2026; `prosody_ta_anchor_fast_01`, 194326; `prosody_spk_13`, 194497)

| Tamil, development replies | facts single / 15–25 s / codes | similarity (arm − A) | N1: arm − the eighth stage's arm, paired | verdict |
|---|---|---|---|---|
| Part 2 speaker, A | 57 / 35 / 25 | 0.795 | | |
| X42 | 61 / 44 / 26 | 0.786 (−0.009) | | F1–F3 hold |
| V42 | 59 / **38** / 26 | 0.787 (−0.008) | V42 − X42 +0.001 [−0.008, +0.010] | **F1 fails** |
| V62 | 59 / 37 / 25 | 0.772 (−0.023) | **V62 − X62 +0.214 [+0.162, +0.265]** | F1, F3 fail |
| V82 | 58 / 37 / 25 | 0.761 (−0.034) | | F1, F2, F3 fail |
| H4V42 / H4V62 | 61 / 41 / 25 | 0.780 / 0.772 | +0.002; −0.006 against H4X42 | K1, K3 fail |
| FLEURS control, A | 63 / 45 / 26 | 0.789 | | |
| X42 | 63 / 45 / 27 | 0.736 (−0.053 [−0.068, −0.040]) | | F3 fails |
| **V42** | 63 / 45 / 27 | **0.777 (−0.012 [−0.022, −0.002])** | **V42 − X42 +0.041 [+0.031, +0.053]** | **F1–F3 hold** (reported) |

- **The hypothesis holds where it was put:** at the same pushes the anchored order keeps more of the voice wherever
  the eighth stage's order lost it (the FLEURS control, +0.041; the Part 2 speaker at text 6, +0.214; the slow
  prompt, every pair) and as much where it did not (the Part 2 speaker at text 4, +0.001). In the FLEURS control V42
  passes F1 to F3 where X42 fails F3.
- **But for the Part 2 speaker it does not bring the words back**: on the 15–25 s messages V42 hears 38 of 45 where
  X42 hears 44 (A 35; the plan 45), and the stronger pushes do not help (37). With the holds the same (H4V42 41 of
  45, unmarked pauses +0.13). Nothing is carried for this voice; X42 stays. What the Part 2 speaker's one call lacks
  is the words, and the voiceless row is what gives them; for a voice that keeps its words (FLEURS) the anchored
  order is the better one. This is what the third line (above) tests: the voiceless row for the words, the
  prompt-only row for the voice.

### The ninth stage's pilot, Part 2 speaker and FLEURS control, Hindi (21 Nov 2026; `prosody_hi_anchor_fast_02`, 194452; `prosody_spk_15`, 194533)

| Hindi, development replies | facts single / 15–25 s / codes | similarity (arm − A) | N1 | verdict |
|---|---|---|---|---|
| Part 2 speaker, A | 60 / 42 / 24 | 0.774 | | |
| X42 | 60 / 44 / 26 | 0.773 (−0.001) | | F1–F3 hold |
| V42 / V62 / V82 | 61 / 43 / 23; 61 / 40 / 24; 61 / 40 / 21 | 0.767; 0.769; 0.757 | V42 − X42 −0.006 [−0.017, +0.004]; **V62 − X62 +0.156 [+0.101, +0.215]** | F1 fails |
| H4X42 | 63 / 45 / 27 | 0.766 (−0.008) | | K1–K4, F3 hold |
| **H4V42** | 63 / 45 / 27 | 0.767 (−0.007 [−0.015, −0.000]) | − H4X42 +0.001 [−0.004, +0.006] | **K1–K4, F3 hold** |
| H4V62 | 62 / 44 / 26 | 0.766 | − H4X42 +0.000 | K1–K4, F3 hold |
| FLEURS control, X42 | 63 / 27 / 21 | 0.558 (−0.144 [−0.222, −0.077]), 15 under 0.5 | | F3 fails |
| FLEURS control, **V42** | 63 / 27 / 21 | **0.689 (−0.014)**, 0 under 0.5 | **V42 − X42 +0.131 [+0.069, +0.203]** | F2 fails (+0.08 [−0.06, +0.24]) |

- **N1 holds again where the eighth stage's order lost the voice** (the FLEURS control +0.131; the Part 2 speaker at
  text 6 +0.156) and the two orders are level where it did not (text 4, −0.006; with the holds, +0.001).
- **The architecture with the anchored order, H4V42, passes K1 to K4 and F3**, level with H4X42; by the ninth stage's
  rule (a lower end against H4X42 not under −0.01) it is **carried beside H4X42**. Its own case is the FLEURS
  control on unread replies, where H4X42 lost the voice (`cases_hi_v7`: −0.133). The Hindi held-out round, frozen
  with S4X42p and not yet started, was withdrawn while queued (194542, no audio made) and sent again with H4V42 as a
  second judged arm (`anchor_choice.json`).
- One call: the anchored order does not bring the Hindi words back either (V62 and V82 40 of 45; X42 44).

### The ninth stage's second line: the architecture's room (declared 21 Nov 2026, after the Tamil held-out round was read, before any audio of these arms)

**Why** (`grid_pauses.py` on `prosody_ta_layer_confirm_01`, exploratory, written beside the run as
`grid_pauses_H4Lc41.md`). H4Lc41's unmarked pauses on `cases_ta_v7` sit after the first word of a phrase that follows
a held silence (8 of 13, all at a change of language: `berth | கீழ்` four times, `இரண்டு | seat` twice), and in the
replies whose grid gives the words more frames than the one call: the half of the replies given the most (+4% and
more) have 7 unmarked pauses more than A, the other half 9 fewer; `tg04`, `tg06c`, `tg10c` (+20%, +35%, +17%) hold 8
of them. The plan gives every phrase what its own call would get, and the generator's length rule raises a text under
two seconds (`50 * (est / 50) ** (1 / 3)` frames): a short phrase gets room the one call would not give it. On the
development replies (+3.4% overall) none of these pauses occurs; on `cases_ta_v6` (H4, without the push towards the
text) the room did not separate the replies (+1 and +2).

**The change** (`infill.call_room`, grid key `room="call"`): the speech of the grid gets the frames the package's one
call of the joined text gets, divided among the phrases by text weight; the held silences are added to it as before.
Arms H4Lc41r and H4X42r: H4Lc41 and H4X42 with that room.

**Runs** (`room_ta_v1`, `room_hi_v1`): the Part 2 speaker, three seeds, single replies and the 15–25 s messages,
calibration clips first. Tamil on `cases_ta_v1`, `_v6` and `_v7`, Hindi on `cases_hi_v1` and `_v6` (all read before;
development material here; `cases_hi_v7` is not used until its round is read): A, the plan, H4Lc41 and H4X42 (Tamil),
H4X42 (Hindi), and the room arms.

**Criteria**: K1 to K4 against the plan and A and F3, as for the architecture, over all the run's replies; K3 also
reported per set. Reported: the room table and the pauses after a phrase's first word. **Carried**: among the room
arms that pass, the higher similarity, then more facts, to the held-out round on `cases_*_v8` (with the ninth
stage's arms, if any). **Mechanics first, `smoke_v15`** (A, the plan, H4X42, H4X42r; one reply and one 15–25 s message a
language, one seed): every grid filled, the room arm's speech frames equal to the one call's own length.

*Read on 21 Nov 2026 (`prosody_smoke_15`, 194312, 157 s, 32 clips, before any pilot clip):* every grid filled, no
held silence written over; the room arm's speech frames are A's own length where the joined text is A's text
(`hi05` 175 against the plan's 207; `hi_mid1` 354 against 378; `ta05` 243) and one frame short of it where the
plan's joined text differs by a character (`ta_mid1` 387 against 388). The pilot's clips may be read.

### Outcome of the room line (21 Nov 2026; `prosody_ta_room_01`, 194335, `prosody_hi_room_02`, 194340; `prosody_spk_13`, `prosody_spk_16`)

| Part 2 speaker | facts single / 15–25 s / codes | unmarked pauses, arm − A | after a phrase's first word | phrases left silent | similarity (arm − A) | verdict |
|---|---|---|---|---|---|---|
| Tamil (`ta_v1`, `_v6`, `_v7`), A | 210 / 120 / 48 of 228 / 150 / 57 | (34 pauses) | 6 | | 0.807 | |
| the plan | 220 / 145 / 55 | (18) | 9 | | | |
| H4Lc41 | 224 / 150 / 56 | −0.046 [−0.139, +0.051] (25) | 12 | 0 | 0.792 (−0.015) | K1–K4, F3 hold |
| **H4Lc41r** | 224 / 149 / 55 | **−0.113 [−0.185, −0.041]** (12) | **2** | 2 of 216 | **0.793 (−0.014 [−0.021, −0.008])** | **holds; carried** |
| H4X42 / H4X42r | 223 / 147 / 54; 222 / 150 / 56 | −0.015; −0.067 [−0.144, +0.005] | | 0 | 0.788; 0.788 | hold |
| Hindi (`hi_v1`, `_v6`), H4X42 | 147 / 93 / 39 of 147 / 93 / 39 | +0.031 | | 0 | | holds |
| H4X42r | 144 / 91 / **37** | +0.008 | | **2 of 132** | | **K1, K4 fail** |

- **Tamil: the room was the cause.** With the one call's frames for its speech, the pauses after a phrase's first
  word fall from 12 to 2 and the unmarked pauses from 25 to 12 (A 34, the plan 18): H4Lc41r is the first
  arrangement whose unmarked pauses are below A's with the whole interval over these 65 replies, with as many facts
  as the plan or more and the voice kept. **Carried** (the higher similarity of the two room arms that pass) to
  `cases_ta_v8`, as a supplement to the Tamil round that had started (`anchor_confirm_ta_v1b`; `anchor_choice.json`,
  written before any clip of `cases_ta_v8` was read).
- **Hindi: the room is needed.** With the one call's frames the Hindi speaker speaks faster (6.0 → 6.8 syllables a
  second of articulation) and loses words (codes 37 of 39; 2 phrases left silent). The length rule's extra room for a
  short phrase is what the Hindi phrases use; it is what the Tamil phrases fill with a pause.

### The ninth stage's third line: the split and a push towards the voice alone, four rows a step (declared 21 Nov 2026, after the anchored pilot's facts were read and before its speaker measure; before any audio of these arms)

**Why.** For the Part 2 speaker in Tamil the voice-anchored order brings far fewer words back than the eighth
stage's (15–25 s messages: V42 38, V62 37 of 45 against X42 44; `prosody_ta_anchor_fast_01`), while for the slow
prompts it keeps more of the voice at the same pushes (N1, above). A reading: the voiceless row `t` sees the reply's
text without the 22-second prompt beside it, and that is what restores the words; the same row is what draws the
voice towards a generic one. So keep `t` for the words, and add a separate push towards the speaker that carries
no text: `c + p (c − t) + x (t − u) + v (q − u)` (`infill.guided_both`; `q` the prompt without the reply's text, as
in the anchored order). As rows, `(1 + p) c + (x − p) t + v q − (x + v) u`; `v = 0` is the eighth stage's split.

**Arms** (`design.BOOSTED`, `design.GRID`, `design.slowfix_arms`): Y420 (X42 through the four-row path, the
control), Y421 and Y422 (X42 with the push towards the voice alone at 1.0 and 2.0); H4Y421, H4Y422 (the plan's
short holds with them); HtY421, HtY422 (the tightened slow prompt with the plan's held silences, as HtX42).

**Runs** `boost_ta_v1`, `boost_hi_v1`: development replies, three seeds. The Part 2 speaker (calibration first;
single replies and the 15–25 s messages): A, the plan, X42, Y420, Y421, Y422, H4X42, H4Y421, H4Y422. The FLEURS
control (the same replies; in Hindi less `hi_mid3`, which runs past one piece): A, the plan, X42, Y421, Y422. The
slow development prompt (single replies; calibration under both prompts): A, the plan under the tightened prompt,
HtX42, HtY421, HtY422. **Mechanics first, `smoke_v17`**: the four-row path with `v = 0` and equal pushes gives the
package's first-step scores to fp16 rounding, repeats itself, and both extra rows equal their unpadded runs.

**Criteria**, unchanged: F1 to F3; K1 to K4 and F3; S1 to S6. **N2**: Y421 − X42, Y422 − X42, H4Y42v − H4X42 and
HtY42v − HtX42 in similarity, paired; the hypothesis holds in a voice when the lower end is above 0.

**What is carried** (the ninth stage's rules within each kind): for the Part 2 speaker a Y arm replaces X42 (one
call) or joins a held-out round beside H4X42 (Hindi) only if it passes and its similarity against the eighth
stage's arm has a lower end above 0, or it hears more facts and codes with that lower end not under −0.01; in Tamil
an H4Y arm that passes K1 to K4 and F3 is carried (nothing holds there). For the slow prompt, in a language where
nothing is carried (Tamil), the HtY arm that passes with the largest fall in unmarked pauses goes to the held-out
slow voices; in Hindi HtY is reported beside HtV42. The FLEURS control: judged and reported, never carried; N2 there
is the question this line asks. Held-out rounds on `cases_*_v8`.

*Mechanics read on 21 Nov 2026 (`prosody_smoke_17`, 194510, 211 s, 40 clips, before any pilot clip):* the four-row
path repeats itself, its layered form equals its scalar form, and with `v = 0` and equal pushes it gives the same
tokens as the package's formula on the same batch (1.000 of cells) and the package's first-step scores to 8e-6 and
1.5e-5. The two extra rows agree with their unpadded runs to the half-precision step, not bit for bit (largest logit
difference 0.125; most likely token the same in 0.978 and 0.966 of cells for `t`, 1.000 and 0.999 for `q`), and a
batch of four rounds differently from a batch of two in both languages (0.11 and 0.24 of finished cells equal), as
three rows did in Hindi: the written words "equal their unpadded runs" hold only to that rounding, and Y420 (the
four-row path with `v = 0`) is the control. On this one seed Y422 drops the opening words of `ta05` and `hi05`
(`hi05` loses its whole first phrase), which a push towards a voice with nothing to say might do. **Added before any
pilot clip: Y4205, H4Y4205, HtY4205** (the push towards the voice alone at 0.5), judged with the others.

### Outcome of the ninth stage's Tamil held-out round on `cases_ta_v8` (21 Nov 2026; `prosody_ta_anchor_confirm_01`, 194541, and its supplement `prosody_ta_anchor_confirm_room_01`, 194561; `prosody_spk_20`, 194597)

The sixth fresh Tamil replies, read here for the first time. Judged arms S4X42p and H4Lc41r (`anchor_choice.json`).

| Tamil, `cases_ta_v8` | facts single (of 81) / 15–25 s (of 45) / codes (of 18) | marks with a pause | unmarked pauses a reply, arm − A | inside a fact, arm − A | similarity (arm − A) | verdict |
|---|---|---|---|---|---|---|
| A | 68 / 34 / 10 | 0.55 | (0.45 a reply) | | 0.823 | |
| the plan | 79 / 44 / 16 | 1.00 | (0.17) | | 0.823 | |
| **H4Lc41r** (supplement) | **79 / 45 / 18** | **1.00** | **−0.379 [−0.561, −0.212]** (0.08) | −0.042 [−0.146, +0.042] | 0.803 (−0.020 [−0.027, −0.013]) | **holds: K1–K4, F3** |
| S4X42p | 79 / 45 / 17 | 0.99 | −0.273 [−0.455, −0.091] | +0.012 [−0.143, **+0.155**] | 0.815 (−0.008) | **K3 fails** (inside a fact, bound +0.10) |
| H4X42 (reference) | 80 / 44 / 15 | 0.99 | −0.318 [−0.500, −0.151] | −0.059 | 0.801 (−0.022) | (passes; reported) |

- **The architecture holds in Tamil on unread replies, with the room fix.** H4Lc41r (one call, the plan's short
  holds, the layer-split pushes, the one call's own frames for the speech) hears every code (18 of 18; the plan
  16, A 10), pauses at every mark, has fewer unmarked pauses than A over the whole interval (0.08 a reply against
  0.45; the plan 0.17) and keeps the voice. It is the first one-call architecture confirmed in Tamil: the earlier
  Tamil rounds failed on exactly these extra pauses, and the room line found and removed their cause.
- **S4X42p fails K3 in Tamil by the bound on pauses inside a fact**: 3 such pauses in 110 places against A's 4 in
  101 (point estimate +0.012 a reply), with an interval too wide for the bound (+0.155 against +0.10). Everything
  else holds (first audio 1.01 s; voice −0.008).
- FLEURS control (reported): H4Lc41r loses that voice (−0.109) and five codes; S4X42p keeps it (+0.003).

### The third line, Tamil (21 Nov 2026; `prosody_ta_boost_01`, 194539; `prosody_spk_20`)

- **Part 2 speaker: nothing carried.** The voice-alone push does not change this voice (Y − X42 +0.001 to +0.006)
  and costs words on the 15–25 s messages (Y4205 and Y421 42, Y422 36 of 45, against X42 44; F1 fails); with the
  holds K1 or K3 fail (H4Y4205: K1 43 of 45, K3 inside a fact).
- **FLEURS control: the push towards the voice alone gives the voice back** (reported): Y422 0.790 (+0.001 against
  A), Y421 −0.013, both passing F1 to F3 where X42 loses 0.053 (N2 +0.054 and +0.041).
- **Slow prompt: nothing carried.** HtY421 misses S6 by its lower end (−0.025 [−0.033, −0.018]); HtY422 keeps more
  voice (−0.022) and loses codes (11 of 15).

### Outcome of the ninth stage's Hindi held-out round on `cases_hi_v8` (21 Nov 2026; `prosody_hi_anchor_confirm_02`, 194543; `prosody_spk_19`, 194581)

The sixth fresh Hindi replies, read here for the first time. Judged arms S4X42p and H4V42 (`anchor_choice.json`).

| Hindi, `cases_hi_v8` | facts single (of 81) / 15–25 s (of 39) / codes (of 15) | marks with a pause | unmarked pauses, arm − A | first audio, 15–25 s (s) | similarity (arm − A) | verdict |
|---|---|---|---|---|---|---|
| A | 73 / 30 / 12 | 0.47 | | 1.43 | 0.787 | |
| the plan | 80 / 39 / 15 | 1.00 | | | | |
| **S4X42p** | **81 / 39 / 15** | **1.00** | +0.015 [−0.045, +0.076] | **0.88** | **0.795 (+0.008 [+0.001, +0.016])** | **holds: K1–K4, L, F3** |
| H4V42 | 81 / 38 / 14 | 0.98 | **+0.121 [+0.030, +0.227]** | | 0.777 (−0.010) | K3 fails |
| H4X42 (reference) | 81 / 39 / 15 | 1.00 | +0.061 [−0.015, **+0.151**] | | 0.780 (−0.007) | (K3 fails by 0.001) |
| FLEURS control (reported): H4X42 / S4X42p / **H4V42** | all facts | | | | −0.246 (31 under 0.5) / −0.154 (23) / **−0.016 (0)** | |

- **S4X42p holds in Hindi on unread replies**: one call per sentence with the plan's short holds inside, the pushes
  set apart, and a short first call under the package's guidance hears every fact and code, pauses at every mark,
  adds no unmarked pause, keeps the team speaker's voice (a little closer than the current handoff) and starts in
  0.88 s, as early as the plan. With H4X42 on `cases_hi_v7` it is the second arrangement confirmed for this voice in
  Hindi, and the first that is also as quick to start as the plan.
- **H4V42 does not hold** (it adds unmarked pauses on these replies). But in the FLEURS control, on unread replies,
  the anchored order keeps that voice where the eighth stage's order loses it: H4V42 −0.016 with no clip under 0.5,
  against H4X42 −0.246 with 31 and S4X42p −0.154 with 23 (reported; never carried). For a voice other than the Part 2
  speaker's, the anchored order is the one that keeps the voice.

### The third line, Hindi (21 Nov 2026; `prosody_hi_boost_01`, 194540; `prosody_spk_18`, 194575)

| Hindi, development replies | facts single / 15–25 s / codes | similarity (arm − A) | N2: arm − the eighth stage's arm, paired | verdict |
|---|---|---|---|---|
| Part 2 speaker, X42 | 60 / 44 / 26 | 0.773 (−0.001) | | F1–F3 hold |
| Y420 (four rows, `v = 0`) | 59 / 44 / 26 | | − X42 +0.001 [−0.005, +0.005] | control |
| **Y4205** | **62 / 44 / 27** | 0.773 (−0.001 [−0.009, +0.007]) | −0.000 [−0.008, +0.007] | **F1–F3 hold; carried** |
| Y421 / Y422 | 61 / 45 / 26; 60 / 44 / 26 | 0.768; 0.757 | −0.005; −0.017 [−0.029, −0.006] | hold |
| H4X42 | 63 / 45 / 27 | | | |
| H4Y4205 / H4Y421 / H4Y422 | 63 / 44 / 27; 63 / 45 / 27; 63 / 44 / 27 | 0.768; 0.768; 0.759 | +0.001; +0.002; −0.007 against H4X42 | hold; not carried (neither more voice nor more facts) |
| FLEURS control, X42 | | 0.558 (−0.144), 15 under 0.5 | | F3 fails |
| FLEURS, Y4205 / Y421 / Y422 | | 0.573; 0.639; 0.671 | +0.014 [−0.015, +0.053]; **+0.081 [+0.032, +0.135]**; **+0.113 [+0.062, +0.173]** | F3 fails (−0.130, −0.064, −0.032) |
| slow prompt, HtX42 | 63 / 15 | 0.788 (−0.026 [−0.032, −0.021]) | | S6 fails |
| slow, HtY4205 / HtY421 / HtY422 | 63 / 15; 63 / 15; 62 / 15 | 0.791 (−0.024); 0.794 (−0.021); 0.801 (−0.014) | +0.003; **+0.006 [+0.001, +0.010]**; **+0.013 [+0.006, +0.020]** | **S1–S6 hold** (reported: Hindi's slow arm was HtV42) |

- **The push towards the voice alone brings the voice back by degrees, and costs words above 1.0**: in the FLEURS
  control +0.081 and +0.113 at `v` = 1 and 2 (N2 holds), still short of F3 and of the anchored order (V42 +0.131);
  in the slow prompt +0.006 and +0.013, enough for S6 (HtX42 missed it by its lower end). For the Part 2 speaker,
  whose voice X42 keeps, nothing to win; at `v = 2` it costs (−0.017).
- **Carried, Hindi one call: Y4205** (by the rule: it passes F1 to F3 and hears more facts and codes than X42, 133
  against 130, with its similarity against X42 not under −0.01 at the lower end). X42 itself failed the Hindi
  held-out round on `cases_hi_v7`, so Y4205 is a new candidate there. Its held-out round needs replies nobody has
  read: `cases_hi_v8` has been read for the other arms by now, so a seventh set, `cases_*_v9`, is being written
  before any of its audio, for this and any later carried arm.

### The ninth stage's fourth line: the sentence architecture with the anchored order, for voices other than the Part 2 speaker's (declared 21 Nov 2026 after the Hindi round on `cases_hi_v8` was read, before any audio of the arm)

**Why.** On unread replies in the FLEURS control voice the eighth stage's order loses the voice under the sentence
architecture (S4X42p −0.154, 23 clips under 0.5) and the anchored order keeps it (H4V42 −0.016, none), while for the
Part 2 speaker the anchored order costs it words in one call but not with the plan's holds. **Arm S4V42p**: S4X42p with
the anchored order (`guided_voice`, text 4, prompt 2) in every call after the first (the first call stays under the
package's guidance). **Runs** `voicegen_ta_v1`, `voicegen_hi_v1`: the sentence pilot's replies and seeds (development
replies and the 15–25 s messages of `cases_*_v2`, `_v3`, `_v5`); the Part 2 speaker: A, the plan, H4X42 (L's
reference), S4X42p, S4V42p; the FLEURS control with its own calibration clips: A, the plan, S4X42p, S4V42p.

**Criteria.** Part 2 speaker: the sentence line's (K1 to K4, L, F3). FLEURS control: **N3**, S4V42p − S4X42p in
similarity to the served prompt, paired, the lower end above 0; and K1 against the plan. **Carried** to the round on
`cases_*_v9` when both hold in a language (a voice-general sentence architecture); otherwise reported.

### The ninth stage's fifth line, Tamil: the sentence architecture with the room fix (declared 21 Nov 2026 after the Tamil round on `cases_ta_v8` was read, before any audio of these arms)

**Why.** In Tamil the room fix confirmed H4Lc41r on unread replies (unmarked pauses 0.08 a reply), and the sentence
architecture S4X42p failed there only by pauses inside a fact; S4X42p starts in about 1 s, H4Lc41r in 2.6 s on a
15–25 s message. **Arms** S4X42pr and S4Lc41pr: S4X42p, and the same with the layer-split pushes of Lc41, each
sentence's speech given its own one-call length (`room="call"` inside every sentence's call; the first call capped
and under the package's guidance as before). **Run** `sentroom_ta_v1`: the room line's replies and seeds
(`cases_ta_v1`, `_v6`, `_v7`; read before), the Part 2 speaker after calibration: A, the plan, H4X42 (L's
reference), H4Lc41r, S4X42p, S4X42pr, S4Lc41pr. **Criteria**: the sentence line's (K1 to K4, L, F3). **Carried**:
among the two new arms that pass, the higher similarity, then more facts, to a Tamil round on `cases_ta_v9`.

### Outcome of the fourth line (21 Nov 2026; `prosody_ta_voicegen_01`, 194602, `prosody_hi_voicegen_01`, 194603; `prosody_spk_23`, 194683; `prosody_spk_24`, 194684)

| Development replies | Part 2 speaker: facts single / 15–25 s / codes | first audio (s) | similarity (arm − A) | FLEURS control: similarity (arm − A) | N3: S4V42p − S4X42p, FLEURS | verdict |
|---|---|---|---|---|---|---|
| Hindi S4X42p | 63 / 45 / 27 | 0.94 | 0.785 (+0.002) | 0.644 (−0.062), 13 under 0.5 | | |
| **Hindi S4V42p** | 63 / 45 / 27 | 0.94 | 0.785 (+0.002 [−0.004, +0.008]) | **0.730 (+0.024 [+0.015, +0.033]), 0 under 0.5** | **+0.086 [+0.055, +0.121]** | **holds; carried** |
| Tamil S4X42p | 61 / 44 / 26 | 1.04 | 0.806 (−0.000) | 0.807 (+0.008) | | |
| Tamil S4V42p | 61 / **43** / 26 | 1.04 | 0.809 (+0.003) | 0.814 (+0.014) | +0.006 [+0.002, +0.011] | **K1 fails** |

- **Hindi: a voice-general sentence architecture.** With the anchored order in every call after the first, S4V42p
  is S4X42p for the Part 2 speaker (level, +0.000) and keeps the FLEURS voice where S4X42p loses it (+0.086; it
  sounds closer to that prompt than the current handoff does, +0.024). **Carried** to `cases_hi_v9` as a supplement
  (`ninth_confirm_hi_v1b`; `ninth_choice.json`), frozen before any clip of the Hindi rounds on `cases_hi_v9`, which
  had finished and been pulled, was read.
- **Tamil: not carried.** The anchored order leaves one fact unsaid on the 15–25 s messages (43 of 45; the plan 45),
  as it did in one call. In the Tamil FLEURS voice the sentence architecture keeps the voice with either order
  (S4X42p +0.008, S4V42p +0.014 against A): what the Hindi FLEURS voice loses under S4X42p, the Tamil one does not.

### The ninth stage's rounds on the seventh fresh replies, Hindi (declared 21 Nov 2026, before any audio of `cases_hi_v9`)

`ninth_choice.json`. **One call**: Y4205 (the third line's carried arm), judged by F1 to F3 against A and the plan,
with X42 beside it as N2's reference; the Part 2 speaker and the FLEURS control (`ninth_confirm_hi_v1`). **Slow
prompts, a new round**: HtV42 held in one held-out slow voice of three on `cases_hi_v8`; the third line's own rule
on development replies picks HtY421 among the Hindi slow arms that pass S1 to S6 (the largest fall in unmarked
pauses); judged by S1 to S6 in the three held-out slow voices, holding for slow prompts in Hindi in two of three
(`ninth_confirm_slow_hi_v1`). Two rounds after one failure: this is the second slow arm put to a held-out test in
Hindi in this stage, and is reported as such. The fourth line (S4V42p) was still running when this was written; if
it is carried, its run on `cases_*_v9` is frozen before any clip of these rounds is read.

### Outcome of the Hindi rounds on `cases_hi_v9` (21 Nov 2026; `prosody_hi_ninth_confirm_01`, 194613, `prosody_hi_ninth_confirm_slow_01`, 194614; `prosody_spk_21`, `_22`)

The seventh fresh Hindi replies, read here for the first time (after the fourth line's supplement was frozen).

| Hindi, `cases_hi_v9`, Part 2 speaker | facts single (of 81) / 15–25 s (of 42) / codes (of 15) | unmarked pauses, arm − A | similarity (arm − A) | verdict |
|---|---|---|---|---|
| A | 76 / 34 / 11 | | 0.793 | |
| the plan | 78 / 41 / 13 | | 0.808 | |
| **Y4205** (judged) | **80 / 40 / 14** | −0.015 [−0.076, +0.030] | 0.793 (−0.001 [−0.007, +0.006]) | **holds: F1–F3** |
| X42 (reference) | 78 / 40 / 12 | −0.015 | 0.793 (−0.000) | (passes; reported) |
| FLEURS control (reported): X42 / Y4205 | all facts | | −0.105 (8 under 0.5) / −0.089 (9) | |

| Held-out slow voice, HtY421 | facts / codes | unmarked pauses, arm − A | inside a fact (A) | similarity (arm − A) | S1–S6 |
|---|---|---|---|---|---|
| `v3_bn_male_bn_hi` | 81 / 9 | −0.49 [−0.65, −0.32] | 1/163 (6/75) | 0.866 (**−0.025 [−0.034, −0.017]**) | S6 fails |
| `v3_gu_female_en_hi` | 81 / 9 | −2.67 [−3.26, −2.09] | 2/47 (20/88) | 0.805 (**−0.037 [−0.044, −0.030]**) | S6 fails |
| `v3_gu_male_en_hi` | 81 / 9 | −0.59 [−0.86, −0.32] | **3/46 (1/37)** | 0.908 (−0.002) | S3 fails |

- **One call holds in Hindi with the four-row push**: Y4205 (the split, and a push towards the voice alone at 0.5)
  hears more facts and codes than the plan on unread replies, adds no unmarked pause and keeps the voice. X42 alone
  failed the Hindi round on `cases_hi_v7` and passes here (reported), so the difference between the two on Hindi
  replies is not settled by these rounds; what is confirmed is Y4205.
- **The ninth stage's slow arms do not hold in Hindi: none of the three voices.** (The sixth stage's Ht, the tightened
  prompt with held silences and the package's own pushes, held for slow prompts in Hindi in two held-out voices of
  three on `cases_hi_v5`; what fails here is adding the push towards the text to it.) HtY421 removes the copied pauses in every
  voice (most in the voice that pauses most, 3.5 → 0.8 a reply) with every fact and code and a pause at every mark,
  and in two voices loses more of the voice than the bound allows. This is the second slow arm put to a held-out
  test in Hindi in this stage (HtV42 held in one voice of three on `cases_hi_v8`). Across the sixth, eighth and
  ninth stages the same trade repeats: the tightened prompt takes the copied pauses away and some of the voice with
  them; with the push towards the text added (for the facts and codes), no push tried has kept that voice within the
  bound in two held-out voices of three.

### The ninth stage's sixth line, Tamil slow prompts: a softer cut of the prompt's pauses (declared 21 Nov 2026, before any audio of these arms)

**Why.** In Tamil no slow-prompt arrangement has held: the sixth stage's Ht held in one held-out voice of three, and
on the development prompt the ninth stage's arms each miss by a little, either the voice (HtX42 −0.035, HtY421
−0.033, HtY4205 −0.031 at the lower end against −0.03) or the codes (HtV42 13, HtY422 11 of 15). The tightened
prompt itself costs part of the voice (At −0.022, Ht −0.013 on the development prompt). **The change**: the prompt's
own pauses cut to 0.25 s instead of 0.10 s (`design.SOFT`, `acoustics.tighten(cap_s=0.25)`; the same transcript,
built through the package's own preprocessing): fewer copied pauses taken out, more of the voice left in. **Arms**
Hs (the plan's held silences, the package's pushes), HsX42 (with X42's pushes), HsY421 (with the four-row push);
beside them Ht, HtX42 and HtY421 (the 0.10 s cut) as references. **Run** `softslow_ta_v1`: the Tamil slow
development prompt, single development replies, three seeds, calibration clips under the prompt as served, tightened
and softly tightened; A and the plan under the tightened prompt. **Criteria** S1 to S6 (as the third line).
**Carried**: among Hs, HsX42 and HsY421 that pass, the largest fall in unmarked pauses, to the three held-out Tamil
slow voices on `cases_ta_v9` (two of three). No separate smoke: the edit is the same function with another cap; the
bind stage records each edited prompt (its cuts and the pauses left) before any clip is read.

### Outcome of the sixth line on the development prompt (21 Nov 2026; `prosody_ta_softslow_01`, 194733; `prosody_spk_25`, 194787)

| Tamil slow development prompt | facts / codes | unmarked pauses a reply (arm − A) | marks with a pause | similarity (arm − A) | S1–S6 |
|---|---|---|---|---|---|
| A | 62 / 15 | 3.38 | 0.96 | 0.813 | |
| Ht (0.10 s cut; reference) | 63 / 15 | 1.40 (−1.98) | 0.95 | 0.799 (−0.013) | S4 fails |
| HtY421 (reference) | 63 / 15 | 1.33 (−2.05) | 0.98 | 0.787 (−0.025 [−0.033, −0.018]) | S6 fails |
| **Hs** (0.25 s cut) | 63 / 15 | 2.89 (**−0.49 [−0.81, −0.18]**) | 0.98 | **0.811 (−0.002 [−0.007, +0.003])** | **hold; carried** |
| HsX42 | 62 / 15 | 2.95 (−0.43) | 1.00 | 0.780 (−0.033) | S6 fails |
| HsY421 | 63 / 15 | 3.02 (−0.37) | 1.00 | 0.797 (−0.015) | hold |

- **The softer cut keeps the voice and takes out a seventh of the copied pauses** (the 0.10 s cut took out three in
  five and part of the voice). Hs is the first Tamil slow-prompt arrangement to pass S1 to S6; it is carried to the
  three held-out Tamil slow voices on `cases_ta_v9` (`ninth_choice.json`; calibration under every prompt it uses).
  The prompt edit cut 10 of the development prompt's pauses and 6.4 s of it (the 0.10 s cut: 15 and 8.2 s).
  The fifth line (S4X42pr) was waiting for its speaker measure when this round was sent; if it is carried, its
  round on `cases_ta_v9` is frozen before any clip of this one is read.

### Outcome of the fourth line's round on `cases_hi_v9` (21 Nov 2026; `prosody_hi_ninth_confirm_vg_01`, 194710; `prosody_spk_27`, 194814)

| Hindi, `cases_hi_v9` | Part 2 speaker: facts single (of 81) / 15–25 s (of 42) / codes (of 15) | unmarked, arm − A | similarity (arm − A) | FLEURS control: similarity (arm − A) | verdict |
|---|---|---|---|---|---|
| A / the plan | 76 / 34 / 11; 78 / 41 / 13 | | 0.793 | | |
| **S4V42p** (judged) | 79 / 42 / **10** | +0.076 [−0.030, **+0.197**] | 0.796 (+0.003) | **0.738 (+0.031), 0 under 0.5** | **K1, K3 fail** |
| S4X42p (N3's reference) | 79 / 41 / 13 | +0.045 [−0.045, +0.167] | 0.799 (+0.006) | 0.621 (−0.085), 14 under 0.5 | (K3 fails) |
| H4X42 (L's reference) | 81 / 42 / 13 | 0.000 | 0.786 (−0.008) | 0.544 (−0.162), 21 under 0.5 | |

- **S4V42p does not hold for the Part 2 speaker** (codes 10 of 15 against the plan's 13; unmarked pauses not shown
  within the bound). **N3 holds again on unread replies** in the FLEURS voice: S4V42p − S4X42p +0.116 [+0.079,
  +0.157]; S4V42p is closer to that prompt than the current handoff (+0.031), where the eighth stage's order loses
  0.085 to 0.162 of it. The anchored order is a remedy for a voice the push towards the text pulls away; on these
  replies it cost the Part 2 speaker spelled codes.

### Outcome of the fifth line (21 Nov 2026; `prosody_ta_sentroom_01`, 194616; `prosody_spk_26`, 194813)

| Tamil (`ta_v1`, `_v6`, `_v7`), Part 2 speaker | facts single / 15–25 s / codes (of 228 / 150 / 57) | unmarked, arm − A | inside a fact, arm − A | first audio (s) | similarity (arm − A) | verdict |
|---|---|---|---|---|---|---|
| A / the plan | 210 / 120 / 48; 220 / 145 / 55 | | | | 0.807 | |
| H4Lc41r (confirmed, `cases_ta_v8`) | 224 / 149 / 55 | −0.113 [−0.185, −0.041] | −0.023 | 2.7 (one call) | 0.793 (−0.014) | holds |
| S4X42p | 219 / 147 / **53** | −0.082 [−0.169, +0.005] | +0.000 | 1.04 | 0.805 (−0.002) | K1 fails here |
| **S4X42pr** | 219 / 146 / 54 | **−0.092 [−0.174, −0.010]** | **−0.033 [−0.065, −0.008]** | **1.03** | **0.805 (−0.002 [−0.008, +0.003])** | **holds; carried** |
| S4Lc41pr | 218 / 146 / 54 | −0.036 | +0.016 | 1.03 | 0.799 (−0.009) | holds |

- **The sentence architecture with the room fix holds in Tamil on these replies**, with fewer pauses inside facts
  than A over the whole interval (the bound S4X42p missed on `cases_ta_v8`), the voice as A's, and the first audio
  at about 1 s. **Carried** to `cases_ta_v9` (`ninth_confirm_ta_v1`), frozen before any clip of the Tamil slow round
  on those replies was read.

### Outcome of the Tamil slow round on `cases_ta_v9` (21 Nov 2026; `prosody_ta_ninth_confirm_slow_01`, 194815; `prosody_spk_28`, 194853)

| Held-out Tamil slow voice | facts / codes, Hs (A) | unmarked pauses a reply, A → Hs (arm − A) | marks with a pause | S2 |
|---|---|---|---|---|
| `v3_bn_male_bn_ta` | 79 / 9 (81 / 9) | 2.89 → 2.80 (−0.09 [−0.46, +0.29]) | 0.98 | fails |
| `v3_gu_female_en_ta` | 81 / 9 (80 / 9) | 8.09 → 8.42 (+0.33 [−0.15, +0.82]) | 1.00 | fails |
| `v3_gu_male_en_ta` | 79 / 8 (76 / 9) | 3.24 → 3.12 (−0.12 [−0.56, +0.36]) | 1.00 | fails |

- **The softer cut does not hold: in no held-out voice does it take the copied pauses out** (S2 fails in all three,
  whatever S6 says). On the development prompt it removed a seventh of them; in voices that pause eight times a
  reply it removes none that can be told apart from A. For Tamil slow prompts the trade stays where the sixth stage
  found it: cutting a prompt's pauses to 0.10 s takes the copied pauses out and part of the voice with them, cutting
  them to 0.25 s keeps the voice and leaves the pauses.
- S6, read after the verdict: Hs keeps the voice in all three (+0.007, −0.007, +0.004 against A; no clip under 0.5).

### Outcome of the Tamil round on `cases_ta_v9` (22 Nov 2026; `prosody_ta_ninth_confirm_01`, 194830; `prosody_spk_29`, 194866)

The seventh fresh Tamil replies, read here for the first time (the slow round on them was read after this round was
frozen). Judged arm S4X42pr.

| Tamil, `cases_ta_v9`, Part 2 speaker | facts single (of 81) / 15–25 s (of 45) / codes (of 15) | marks with a pause | unmarked, arm − A | first audio (s) | similarity (arm − A) | verdict |
|---|---|---|---|---|---|---|
| A | 78 / 40 / 15 | 0.64 | (0.56 a reply) | 1.81 (one call) | 0.820 | |
| the plan | 78 / 44 / 13 | 1.00 | (0.17) | | | |
| **S4X42pr** | **80 / 44 / 14** | 0.99 | **−0.379 [−0.591, −0.182]** (0.18) | **1.02** | **0.815 (−0.005 [−0.012, +0.001])** | **holds: K1–K4, L, F3** |
| H4Lc41r (reference) | 81 / 44 / 14 | 0.99 | −0.409 | | 0.804 (−0.016) | (K4: one phrase left silent in 78 clips) |
| H4X42 (reference) | 81 / 44 / 14 | 1.00 | −0.409 | | 0.804 (−0.016) | (passes) |
| FLEURS control (reported): S4X42pr / H4Lc41r / H4X42 | | | | | −0.005 / −0.117 / −0.060 | |

- **The sentence architecture with the room fix holds in Tamil on unread replies**: every fact the plan hears and
  more, a pause at every mark, a third of the current handoff's unmarked pauses, the voice kept, and the first audio
  in about a second. With S4X42p in Hindi (`cases_hi_v8`) the sentence architecture now holds in both languages,
  each with the language's own room rule (Tamil: the one call's frames; Hindi: each phrase's own). In the FLEURS
  control it also keeps that voice (−0.005), where the one-call arrangements lose it.

### The ninth stage's seventh line, slow prompts: the pace from the tightened prompt, the voice from the prompt as served (declared 22 Nov 2026, before any audio of these arms)

**Why.** Every slow-prompt arrangement so far takes its pace and its voice from one prompt: the 0.10 s cut takes
the copied pauses out and part of the voice with them, the 0.25 s cut keeps the voice and leaves the pauses
(`cases_ta_v9`, above). The four-row path has a row for the voice alone (`q`, the prompt without the reply's
text); here that row is built from **the prompt as served**, while the call itself (and the conditional row)
stays under the tightened prompt: `c_tight + p (c_tight − t) + x (t − u) + v (q_served − u)` (`infill.anchor_of`
"both_served", `infill.SERVED_PROMPT`, set by the job before each request). `v = 0` is HtX42. **Arms** HtW421 and
HtW422 (HtX42 with `v` = 1 and 2 from the served prompt); beside them Ht, HtX42 and HtY421 (the same push from the
tightened prompt), as references. **Runs** `twoprompt_ta_v1`, `twoprompt_hi_v1`: the slow development prompt, single
development replies, three seeds, calibration under both prompts. **Mechanics first, `smoke_v18`**: the bind stage
runs `split_parity(anchor="both_served")`; the served prompt's row must equal its own unpadded run to the
half-precision step. **Criteria** S1 to S6; **N4**, HtW42v − HtY42v (paired; is the served prompt's voice row worth
more than the tightened one's?), reported. **Carried**: among HtW421 and HtW422 that pass, the largest fall in unmarked
pauses, to the held-out slow voices on fresh replies not yet written (`cases_*_v9` have been read in those voices),
declared before any of their audio.

*Mechanics read on 22 Nov 2026 (`prosody_smoke_18`, 194854; before any pilot clip):* the path repeats itself and its
layered form is its scalar form in both languages; in Tamil the text row and the served prompt's voice row equal
their unpadded runs to the last bit, in Hindi to the half-precision step (most likely token the same in 0.970 and
0.978 of cells, as four rows did before); `v = 0` with equal pushes gives the package's first-step scores to 8e-6.
The pilot's clips may be read.

### Outcome of the seventh line on the development prompt (22 Nov 2026; `prosody_ta_twoprompt_01`, 194863, `prosody_hi_twoprompt_01`, 194864; `prosody_spk_30`, 194895)

| Slow development prompt | facts / codes | unmarked a reply (arm − A) | similarity (arm − A) | N4 | S1–S6 |
|---|---|---|---|---|---|
| Tamil A | 62 / 15 | 3.38 | 0.813 | | |
| Tamil HtX42 / HtY421 (references) | 62 / 14; 63 / 15 | 1.51; 1.33 | −0.035; −0.025 [−0.033, −0.018] | | S6 fails |
| **Tamil HtW421** | 63 / 15 | 1.48 (**−1.91 [−2.41, −1.41]**) | **0.792 (−0.020 [−0.028, −0.013])** | − HtY421 +0.005 [+0.002, +0.008] | **hold; carried** |
| Tamil HtW422 | 61 / **13** | 1.51 (−1.87) | 0.797 (−0.015) | − HtX42 +0.020 | S1 fails |
| Hindi A | 63 / 15 | 1.14 | 0.815 | | |
| Hindi HtX42 / HtY421 (references) | 63 / 15 | 0.56; 0.48 | −0.026; −0.021 | | S6 fails; holds |
| **Hindi HtW421** | 63 / 15 | 0.46 (**−0.68 [−0.92, −0.46]**) | 0.796 (−0.019 [−0.025, −0.012]) | − HtY421 +0.002 [−0.001, +0.005] | **hold; carried** |
| Hindi HtW422 | 62 / 14 | 0.52 (−0.62) | 0.802 (−0.013) | − HtX42 +0.014 | hold |

- **In Tamil, the first slow-prompt arrangement on the development prompt that takes most copied pauses out and
  keeps the voice within the bound**: HtW421, three in five copied pauses removed (3.38 → 1.48 a reply), every fact
  and code, the voice −0.020. Taking the voice row from the prompt as served is worth a little over taking it from
  the tightened one (N4 +0.005 in Tamil; +0.002, not shown to be above 0, in Hindi).
- **Carried in both languages: HtW421** (the largest fall among the arms that pass), to the three held-out slow voices
  on the eighth fresh replies `cases_*_v10` (`tenth_choice.json`; `tenth_confirm_slow_*_v1`; two of three), written
  before any of their audio.

### Outcome of the slow rounds on `cases_*_v10` (22 Nov 2026; `prosody_ta_tenth_confirm_slow_01`, 194930, `prosody_hi_tenth_confirm_slow_01`, 194931; `prosody_spk_31`, 195011)

The eighth fresh replies, read here for the first time, in the three held-out slow voices. HtW421 against A:

| Held-out slow voice | facts / codes, HtW421 (A) | unmarked pauses a reply, A → HtW421 | marks with a pause | similarity to the served prompt (arm − A) | S1–S6 |
|---|---|---|---|---|---|
| Hindi `v3_bn_male_bn_hi` | 81 / 8 (81 / 9) | 0.64 → 0.26 (−0.38 [−0.65, −0.14]) | 1.00 | 0.880 (−0.017 [−0.023, −0.010]) | **hold** |
| Hindi `v3_gu_female_en_hi` | 81 / 9 (81 / 9) | 3.98 → 0.94 (−3.05 [−3.76, −2.30]) | 1.00 | 0.810 (**−0.040 [−0.046, −0.034]**) | S6 fails |
| Hindi `v3_gu_male_en_hi` | 81 / 9 (79 / 9) | 1.30 → 0.71 (−0.59 [−0.89, −0.30]) | 0.99 | 0.907 (−0.001 [−0.004, +0.002]) | **hold** |
| Tamil `v3_bn_male_bn_ta` | 81 / 9 (79 / 9) | 2.64 → 1.50 (−1.14 [−1.62, −0.65]) | 0.98 | 0.833 (−0.024 [−0.030, −0.018]) | **hold** |
| Tamil `v3_gu_female_en_ta` | 81 / 9 (78 / 9) | 8.91 → 3.89 (−5.02 [−5.82, −4.29]) | 1.00 | 0.823 (**−0.046 [−0.053, −0.039]**) | S6 fails |
| Tamil `v3_gu_male_en_ta` | 81 / 9 (78 / 6) | 3.42 → 2.68 (−0.74 [−1.24, −0.23]) | 1.00 | 0.864 (−0.026 [**−0.031**, −0.021]) | S6 fails by 0.001 |

- **Hindi: HtW421 holds for slow prompts** (two held-out voices of three): the tightened prompt with the plan's held
  silences, the pushes set apart and a push towards the voice alone taken from the prompt as served removes the
  copied pauses (in the voice that pauses most, three in four), hears every fact and code, pauses at every mark and
  keeps the voice within the bound in two voices. With the sixth stage's Ht (no push towards the text) it is the
  second slow arrangement confirmed in Hindi, and the first with the push towards the text, which brings back the
  facts and codes a slow prompt's one call loses.
- **Tamil: one voice of three; it does not hold.** Every fact and code in every voice and the copied pauses cut in
  all three (in the voice that pauses most from 8.9 to 3.9 a reply), but the voice past the bound in two, one of
  them by its lower end only (−0.031 against −0.030).
- **The same voice fails in both languages**: `v3_gu_female_en`, the voice with the most copied pauses (4.0 and 8.9
  a reply), loses 0.040 and 0.046 of its similarity, in every round of this stage. The more of a prompt's pauses are
  cut, the more of its voice goes; the voice row from the prompt as served gives some of it back, not all.

### The ninth stage's eighth line, Tamil slow prompts: a stronger push towards the tightened prompt (declared 22 Nov 2026, before any audio of these arms)

**Why.** HtW421 cut the copied pauses in every held-out Tamil slow voice on `cases_ta_v10` and kept every fact and
code, and missed the voice bound in two voices (−0.046; −0.031 at the lower end). Under the tightened prompt the
prompt's long pauses are already cut, so a stronger push towards that prompt should bring more of the voice back
without bringing the copied pauses back (under the prompt as served it carried them, second family). **Arms**
HtW431 (HtW421 with the push towards the prompt at 3.0) and HtW331 (with the push towards the text at 3.0 too); HtW421
as the reference. **Run** `promptup_ta_v1`: the Tamil slow development prompt, single development replies, three
seeds, calibration under both prompts; A and the plan under the tightened prompt. **Criteria** S1 to S6. **Carried**:
among HtW431 and HtW331 that pass, the higher similarity (the voice is what HtW421 lacked), then the larger fall in
unmarked pauses, to the three held-out Tamil slow voices on fresh replies (`cases_ta_v11`, being written before any
of their audio).

### Outcome of the eighth line on the development prompt (22 Nov 2026; `prosody_ta_promptup_01`, 195017; `prosody_spk_33`, 195028)

| Tamil slow development prompt | facts / codes | unmarked a reply (arm − A) | marks with a pause | similarity (arm − A) | S1–S6 |
|---|---|---|---|---|---|
| A | 62 / 15 | 3.38 | 0.96 | 0.813 | |
| HtW421 (reference) | 63 / 15 | 1.48 (−1.91) | 0.98 | 0.792 (−0.020 [−0.028, −0.013]) | hold |
| HtW431 | 61 / 14 | 1.49 (−1.89) | 0.98 | 0.804 (−0.009 [−0.016, −0.002]) | hold |
| **HtW331** | 63 / 15 | 1.54 (**−1.84 [−2.38, −1.33]**) | 0.97 | **0.807 (−0.005 [−0.013, +0.002])** | **hold; carried** |

- **Under the tightened prompt a stronger push towards it gives back most of the voice and keeps the pauses out**:
  with the push towards the prompt at 3.0 the similarity is within 0.005 to 0.009 of A's, where HtW421 lost 0.020,
  and three in five copied pauses still go. HtW331 (the push towards the text at 3.0 too) keeps every fact and code.
  Carried (the higher similarity) to the three held-out Tamil slow voices on `cases_ta_v11` (`eleventh_choice.json`;
  `eleventh_confirm_slow_ta_v1`; two of three). The v11 single replies run a little longer than v10's (text weight
  170.6 against 154.4 on average).
- **The same arms in Hindi** (`promptup_hi_v1`, declared 22 Nov 2026 before any of its audio): reported beside HtW421,
  which already holds for Hindi slow prompts; if HtW331 or HtW431 keeps more of the voice there (paired against
  HtW421, the lower end above 0), it is a candidate for a Hindi round on fresh replies, declared before their audio.
- **Read in Hindi** (`prosody_hi_promptup_01`, 195034; `prosody_spk_34`, 195053): every arm passes S1 to S6; HtW331
  keeps the voice entirely (0.815, +0.000 [−0.008, +0.008] against A; against HtW421 +0.019 [+0.012, +0.026]) and
  takes out as many copied pauses as HtW421 (−0.68 [−0.97, −0.41] a reply); HtW431 −0.009 (against HtW421 +0.009
  [+0.003, +0.017]). By the rule above HtW331 is a candidate for a Hindi round in the held-out slow voices; those
  voices have read `cases_hi_v10`, so fresh Hindi replies (`cases_hi_v11`) were written for it (a subagent, checked
  here; every older set still freezes to its file byte for byte) and the round frozen before any of their audio
  (`eleventh_confirm_slow_hi_v1`; two of three).
- A submission of the speaker job (`prosody_spk_32`) failed before reaching the scheduler (ssh, exit 255, at the
  remote folder); the scheduler and the remote folder were checked empty, the reservation dropped, and the job sent
  again as `prosody_spk_33`.

### Outcome of the Tamil slow round on `cases_ta_v11` (22 Nov 2026; `prosody_ta_eleventh_confirm_slow_01`, 195033; `prosody_spk_35`, 195066)

The ninth fresh Tamil replies, read here for the first time, in the three held-out Tamil slow voices. HtW331 against A:

| Held-out Tamil slow voice | facts / codes, HtW331 (A) | unmarked pauses a reply, A → HtW331 (arm − A) | marks with a pause | similarity to the served prompt (arm − A) | S1–S6 |
|---|---|---|---|---|---|
| `v3_bn_male_bn_ta` | 79 / 8 (81 / 9) | 3.23 → 2.50 (−0.73 [−1.17, −0.27]) | 1.00 | 0.862 (+0.014 [+0.009, +0.019]) | **hold** |
| `v3_gu_female_en_ta` | 81 / 9 (77 / 9) | 9.62 → 4.73 (−4.89 [−5.65, −4.11]) | 0.99 | 0.858 (−0.006 [−0.012, +0.000]) | **hold** |
| `v3_gu_male_en_ta` | 77 / 8 (74 / 8) | 4.45 → 2.73 (−1.73 [−2.26, −1.20]) | 0.99 | 0.888 (+0.003 [−0.001, +0.007]) | **hold** |

- **Slow prompts hold in Tamil, in all three held-out voices**: the tightened prompt with the plan's held silences,
  the two pushes at 3.0 and a push towards the voice alone at 1.0 taken from the prompt as served cuts the copied
  pauses (in the voice that pauses most from 9.6 to 4.7 a reply), keeps the facts and codes within S1 and keeps the
  voice in every voice, including `v3_gu_female_en_ta`, which lost it in every earlier round of this stage. The
  first slow-prompt arrangement confirmed in Tamil since the study began.
- What made the difference, step by step on the same development prompt: the 0.10 s cut took the pauses and part of
  the voice; the push towards the text brought the facts back and cost more voice; the voice row from the prompt as
  served brought part of it back; a push of 3.0 towards the tightened prompt (whose long pauses are cut already)
  brought back the rest.

### Outcome of the Hindi slow round on `cases_hi_v11` (22 Nov 2026; `prosody_hi_eleventh_confirm_slow_01`, 195067; `prosody_spk_36`, 195091)

The ninth fresh Hindi replies, read here for the first time, in the three held-out Hindi slow voices. HtW331 against A:

| Held-out Hindi slow voice | facts / codes, HtW331 (A) | unmarked pauses a reply, A → HtW331 (arm − A) | marks with a pause | similarity to the served prompt (arm − A) | S1–S6 |
|---|---|---|---|---|---|
| `v3_bn_male_bn_hi` | 81 / 9 (80 / 8) | 0.67 → 0.15 (−0.52 [−0.73, −0.30]) | 1.00 | 0.890 (−0.004 [−0.012, +0.003]) | **hold** |
| `v3_gu_female_en_hi` | 81 / 9 (81 / 8) | 4.17 → 1.08 (−3.09 [−3.64, −2.56]) | 0.99 | 0.828 (−0.020 [−0.025, −0.015]) | **hold** |
| `v3_gu_male_en_hi` | 81 / 9 (81 / 9) | 1.68 → 0.68 (−1.00 [−1.39, −0.64]) | 0.99 | 0.912 (+0.006 [+0.004, +0.008]) | **hold** |

- **HtW331 holds for slow prompts in Hindi in all three held-out voices**, as in Tamil on `cases_ta_v11`: the same
  arrangement holds in all six held-out slow voices of the two languages, each on replies read for the first time.
  `v3_gu_female_en_hi`, which lost 0.040 under HtW421 on `cases_hi_v10`, loses 0.020 here; three in four of its
  copied pauses go. It replaces HtW421 as the Hindi slow arrangement the study recommends (HtW421 held in two of
  three).

### The ninth stage's replication round (declared 22 Nov 2026, before any audio of `cases_*_v12`)

**Why.** Each arrangement the stage recommends has held once on fresh replies (Hindi H4X42 twice counting the eighth
stage's round). Each is tested once more, unchanged, on a tenth set of fresh replies written for this round
(`cases_ta_v12`, `cases_hi_v12`), by the criteria it was confirmed under. Nothing is chosen here: the outcome is
whether each holds again, reported per arrangement.

| Language | Arrangement | First held on | Criteria |
|---|---|---|---|
| Tamil | S4X42pr (sentence calls, the room fix) | `cases_ta_v9` | K1–K4, L (H4X42 as L's reference, in the run), F3 |
| Tamil | X42 (one call) | `cases_ta_v7` | F1–F3 |
| Tamil | HtW331 (slow prompts) | `cases_ta_v11` | S1–S6 in the three held-out slow voices, two of three |
| Hindi | S4X42p (sentence calls) | `cases_hi_v8` | K1–K4, L (H4X42), F3 |
| Hindi | Y4205 (one call) | `cases_hi_v9` | F1–F3 |
| Hindi | HtW331 (slow prompts) | `cases_hi_v11` | S1–S6, two of three |

**Runs** (`replicate_{ta,hi}_v1`: the Part 2 speaker and the FLEURS control, A, the plan, H4X42, the sentence arm and the
one-call arm; `replicate_slow_{ta,hi}_v1`: the three held-out slow voices, A, the plan under the tightened prompt,
HtW331), judged by `layer_pilot.py --held-out` with the arms named in `replicate_choice.json`. Reported beside them:
the FLEURS control (not judged).

### Outcome of the replication round on `cases_*_v12` (22 Nov 2026; `prosody_ta_replicate_01`, 195865, `prosody_hi_replicate_01`, 195867, `prosody_ta_replicate_slow_01`, 195868, `prosody_hi_replicate_slow_01`, 195869; `prosody_spk_37` to `_39`)

The tenth fresh replies, read here for the first time. Each recommended arrangement, unchanged, by its own criteria.

| Language | Arrangement | First held on | On `cases_*_v12` | What it rests on |
|---|---|---|---|---|
| Hindi | **S4X42p** | `cases_hi_v8` | **holds again** (K1–K4, L, F3) | facts 81 / 39 / 18 of 81 / 39 / 18 (A 70 / 31 / 18); a pause at 0.98 of the marks; first audio 1.00 s; similarity +0.006 [−0.001, +0.013] |
| Tamil | **HtW331** (slow) | `cases_ta_v11` | **holds again, three voices of three** | copied pauses 2.58 → 1.47, 8.18 → 3.08, 3.62 → 2.24 a reply; similarity +0.008, −0.004, +0.002 |
| Hindi | **HtW331** (slow) | `cases_hi_v11` | **holds again, two voices of three** | copied pauses 0.61 → 0.26, 3.50 → 0.71, 0.97 → 0.62; similarity −0.010, −0.025 [**−0.031**, −0.019] (fails by 0.001), +0.005 |
| Tamil | S4X42pr | `cases_ta_v9` | **does not hold: K4** | one phrase left silent in 78 clips (the bound allows none); K1–K3, L (1.03 s) and F3 (−0.002) hold |
| Tamil | X42 (one call) | `cases_ta_v7` | **does not hold: F1** | 15–25 s messages 32 of 39 (the plan 38), codes 14 of 18 (17) |
| Hindi | Y4205 (one call) | `cases_hi_v9` | **does not hold: F1** | single replies 75 of 81 (the plan 79) |

- **What repeats is the structure, not the push alone.** The sentence architecture in Hindi and the slow-prompt
  arrangement in both languages hold on a second set of unread replies. Neither one-call remedy does: one call
  with the pushes set apart hears more than the current handoff on every set (Tamil 32 against 27 on the longer
  messages here; Hindi 75 against 70), but not always as much as the plan, and which replies it loses words on
  changes from set to set.
- The Tamil sentence architecture with the room fix misses by one phrase left silent in one clip of 78; with the
  Hindi one and H4Lc41r it is the arrangement for Tamil to test again first.

### The ninth stage's ninth line, Tamil: a room between the two (declared 22 Nov 2026 after the replication round was read, before any audio of the arm)

**Why.** Under the one call's room every phrase left silent so far was a two-word time phrase (`நாளை மாலை`, `இன்று
மாலை`, `காலை நேரத்தில்`): 6 of 435 two-word phrases, none of any other length, across every Tamil run with that room; it
is the one clip that failed S4X42pr's replication (K4). Under each phrase's own room the same short phrases are where
the Tamil pauses after a first word were. **The change** (`infill.mid_room`, grid key `room="mid"`): each phrase gets
the geometric mean of its own call's frames and its share of the one call's, never less than that share. **Arm**
S4X42pm (S4X42p with the middle room). **Run** `midroom_ta_v1`: the Tamil replies read before (`cases_ta_v1`, `_v6`,
`_v7`, `_v8`, `_v12`; the last two contain the silent phrases' kind), three seeds, the Part 2 speaker after
calibration: A, the plan, H4X42 (L's reference), S4X42p, S4X42pr, S4X42pm. **Criteria**: the sentence line's (K1 to
K4, L, F3); reported: two-word phrases left silent, pauses after a phrase's first word. **Carried**: S4X42pm if it
passes, to a Tamil round on fresh replies written before any of their audio.

*The Tamil round on `cases_ta_v13`, fixed on 22 Nov 2026 before the ninth line's pilot is read and before any audio of
those replies:* it judges **H4Lc41r** (held once, on `cases_ta_v8`, and never run again) whatever the pilot says, and
S4X42pm as well if the ninth line carries it; H4X42 runs as L's reference. The Part 2 speaker and the FLEURS control,
three seeds, held-out mode, the criteria each arm was carried under (K1 to K4 and F3; L for a sentence arm). The
round's choice file (`midroom_choice.json`) is written once the pilot is read, before any audio of `cases_ta_v13`.

### Outcome of the ninth line (22 Nov 2026; `prosody_ta_midroom_01`, 195926, 9412 s; `prosody_spk_41`, 196061)

The Tamil replies read before (`cases_ta_v1`, `_v6`, `_v7`, `_v8`, `_v12`), three seeds, the Part 2 speaker. Facts
single (of 390) / 15–25 s (of 234) / codes (of 93).

| Arm | facts | unmarked, arm − A | inside a fact, arm − A | phrases left silent | after a phrase's first word (327 clips) | first audio (s) | similarity (arm − A) | verdict |
|---|---|---|---|---|---|---|---|---|
| A | 345 / 181 / 69 | | | | 11 | | | |
| the plan (Pj) | 379 / 227 / 88 | | | | 11 | | | |
| H4X42 (one call) | 384 / 229 / 85 | −0.159 | −0.031 | 0 of 372 | 13 | | 0.791 (−0.018) | K1 fails (codes) |
| S4X42p | 377 / 231 / 88 | −0.196 | −0.022 | 0 of 372 | 8 | 1.06 | 0.806 (−0.003) | passes |
| S4X42pr | 377 / 230 / 88 | −0.193 | −0.045 | **2 of 372** (`காலை நேரத்தில்`, `நாளை மாலை`) | 9 | 1.06 | 0.806 (−0.003) | passes (K4 allows 1%) |
| **S4X42pm** | 377 / 230 / 88 | −0.199 | −0.040 | **0 of 372** | 8 | 1.06 | 0.806 (−0.003) | **passes every criterion** |

- **S4X42pm passes K1 to K4, L and F3** and leaves no phrase silent where the one call's room left two, both again
  two-word time phrases. **Carried** to the Tamil round on `cases_ta_v13`, beside H4Lc41r (fixed before this pilot
  was read); `midroom_choice.json`.
- On these replies S4X42p passes too, as on the development replies before; it failed K3 on `cases_ta_v8` (a pause
  inside a fact) and the three sentence arms are level on the voice; the general pick (more facts) would name
  S4X42p by one fact, but the line carries the arm it was declared for.

### The ninth stage's tenth line: the slow arrangement one call per sentence (declared 22 Nov 2026, before any audio of these arms)

**Why.** A slow prompt's arrangement (HtW331: the tightened prompt, the plan's held silences, pushes 3 / 3 / 1 with
the voice from the prompt as served) is one call, and has been measured on single replies only: on a 15–25 s message
its first audio waits for the whole message. The fast voice's sentence architecture cut that wait without losing a
fact. **The change**: HtW331's holds and pushes one call per sentence (`SLOWSENT`), the first call no longer than
5 s of planned speech, and that first call under the package's own two rows *only when another call follows it*
(`infill.plain_first`, grid key `first_plain="several"`): with S4X42p's rule a reply of one short call would lose its
pushes and be Ht. **Arms** StW331p (each phrase's own room) and StW331pm (the middle room of the ninth line).
**Run** `sentslow_ta_v1`, `sentslow_hi_v1`: the slow development prompt, calibration under both prompts; the
development replies (single and 15–25 s) and the 15–25 s messages of `cases_*_v2`, `_v3`, `_v5` (the sentence
pilot's), three seeds: A, the plan under the tightened prompt, Ht, HtW331 (the one-call reference), StW331p,
StW331pm. Mechanics first (`smoke_v19`: one single reply of several phrases and one 15–25 s message a language, one
seed). **Criteria**, per arm: the slow line's S1 to S6 on single replies, unchanged; S5 (every phrase spoken, at most
1% of clips with a phrase left silent) over every clip; **M1**: facts on the 15–25 s messages no fewer than HtW331's
less one; **L**: first audio on the 15–25 s messages, arm − HtW331 paired per message, the upper end below 0 and the
arm's mean no more than 1.3 s. **Carried**: an arm that passes every criterion in a language, to a slow round on
fresh replies with messages, written before any of their audio (if both pass: the higher similarity, then more
facts). Reported: unmarked pauses on the messages, the generation time of a message.

### Outcome of the tenth line (22 Nov 2026; `prosody_ta_sentslow_01`, 195934, `prosody_hi_sentslow_01`, 195935; `prosody_spk_40`, 195987)

The slow development prompt, development replies and the sentence pilot's 15–25 s messages, three seeds. Facts single
(of 63) / 15–25 s (of 45) / codes (of 27); unmarked pauses a single reply and a message; first audio on the messages.

| Arm | Tamil: facts | unmarked, single / message | first audio (s) | similarity | Hindi: facts | unmarked, single / message | first audio (s) | similarity |
|---|---|---|---|---|---|---|---|---|
| A | 62 / 40 / 24 | 3.38 / 10.03 | 3.48 | | 63 / 42 / 26 | 1.14 / 3.31 | 3.14 | |
| Ht | 63 / 45 / 27 | 1.40 / 5.61 | 2.04 | 0.806 | 63 / 45 / 25 | 0.46 / 1.39 | 1.92 | 0.819 |
| HtW331 (one call) | 63 / 45 / 27 | 1.54 / 5.97 | 3.91 | 0.816 | 63 / 45 / 27 | 0.46 / 1.25 | 3.70 | 0.827 |
| StW331p | 61 / **40** / **22** | 1.03 / 3.72 | 1.01 | 0.817 | 63 / 45 / 27 | 0.44 / 1.19 | **1.00** | 0.828 |
| StW331pm | 61 / **42** / 23 | 1.08 / 3.92 | 1.01 | 0.816 | 63 / 45 / 27 | 0.43 / 1.06 | **1.00** | 0.828 |

- **Hindi: both arms pass every criterion** (S1–S6, S5 over every clip, M1, L: first audio −2.70 s [−2.92, −2.48]
  against HtW331, 1.00 s on average; similarity −0.003 against A, none under 0.5). Level on similarity to three
  decimals and on facts; **StW331pm** is carried by the tie-breaks of both picks used so far (the architecture's: the
  arm name last; the slow line's: the larger fall in unmarked pauses, −0.714 against −0.698).
- **Tamil: neither passes: M1** (40 and 42 of 45 on the messages against HtW331's 45), and StW331p also P1 (codes 22
  against 24). Every loss is on two phrases, a customer ID and an eleven-digit mobile number split by a comma. When
  such a phrase opens a call, the slow voice sometimes says something that is not in the text first (`…போர்ட்டால்
  உதவுகிறது`), starts the phrase again and runs out of frames before the number ends; in one call, with the
  speech before it in the grid, it does not. The voice is kept (−0.010, −0.011) and unmarked pauses fall by a third.
- Reading, not a finding: what the Tamil sentence calls lack is the speech before them. The sixth stage's left
  context (everything said so far in the grid) lowered the Tamil rise after a comma by 0.57 st; the eleventh line
  below tests the cheapest form of it.

### The tenth line's Hindi round on `cases_hi_v13` (declared 22 Nov 2026, before any audio of those replies)

**Arm** StW331pm, unchanged (`sentslow_choice.json`). **Run** `sentslow_confirm_hi_v1`: the three held-out slow
voices, the fresh replies `cases_hi_v13` (16 fact, 6 control, eight two-sentence 15–25 s messages), three seeds,
calibration of development replies under both prompts first: A, the plan under the tightened prompt, HtW331, StW331pm.
**Criteria** the line's (S1–S6 on single replies, S5 over every clip, M1, L), per voice; **holds** in two voices of
three (the slow rounds' rule). Judged by `layer_pilot.py --held-out`, which reads only StW331pm's verdict.

### The ninth stage's eleventh line, Tamil: the last phrase of a call carried into the next (declared 22 Nov 2026, before the ninth line's pilot is read and before any audio of these arms but their smoke)

**Why.** Two Tamil costs of one call per sentence share a cause, the speech a call does not have before it. With a
slow prompt a call that opens on a long code says something not in the text first and loses the code's end (the
tenth line's M1). With the Part 2 speaker the phrase after a join starts higher and louder than at the same place
in one call (`cut_pitch.py`, development messages read before: +0.95 st [+0.24, +1.78] and +0.74 dB at the first-cap
cut, +0.83 st at sentence ends; Hindi +0.01 st). The sixth stage's left context (everything said so far in the grid)
lowered the Tamil rise after a comma but cost more than the plan. **The change** (`infill.by_sentence`, grid key
`carry=1`): every call after the first starts with the last phrase of the call before it, its finished frames
written into the grid and kept, then the plan's hold at that mark, then its own phrases with the frames they would
have without it (under the arm's room); the carried phrase and the hold are cut off the call's audio before the join.
The first call, and so the first audio, is unchanged. *Mechanics read before this declaration* (`prosody_smoke_20`,
195990, `c2bc4e6`, one message `ta_mid3`, one seed): every phrase spoken in every call; the carried frames are the
previous call's; a message takes 1.0–1.5 s more to generate.

**Arms** S4X42prk, S4X42pmk (the Part 2 speaker: S4X42pr and S4X42pm with the carry); StW331pk, StW331pmk (a slow
prompt: StW331p and StW331pm with the carry). **Runs** `carry_ta_v1`: the ninth line's replies and seeds, the Part 2
speaker after calibration: A, the plan, H4X42, S4X42pr, S4X42pm, S4X42prk, S4X42pmk. `carry_slow_ta_v1`: the tenth
line's replies and seeds in the slow development prompt: A, the plan under the tightened prompt, HtW331, StW331p,
StW331pm, StW331pk, StW331pmk. **Criteria**: the Part 2 speaker's carried arms, the sentence line's (K1 to K4, L
against H4X42, F3) and **J**: the rise in pitch at the joins of the 15–25 s messages (the first-cap cut and the
sentence ends; `cut_pitch.joins`), arm − the same arm without the carry, paired per message, the upper end below 0;
the slow prompt's carried arms, the tenth line's (S1 to S6, S5, M1, L against HtW331), J reported. If both arms of a
voice pass: the higher similarity, then more facts. **Carried**: a Part 2 speaker arm that passes, added to the Tamil
round on `cases_ta_v13` before any of its audio; a slow-prompt arm that passes, to a Tamil slow round on `cases_ta_v14`.
Reported: two-word phrases left silent, the loudness step at the joins, a message's generation time.

### Outcome of the tenth line's Hindi round on `cases_hi_v13` (22 Nov 2026; `prosody_hi_sentslow_confirm_01`, 195988, 5674 s; `prosody_spk_43`, 196116)

The eleventh fresh Hindi replies, read here for the first time; judged by `layer_pilot.py --held-out` (StW331pm's
verdict only). Facts single (of 81) / 15–25 s (of 81) / codes (of 18); unmarked pauses a single reply and a message.

| Held-out slow voice | arm | facts | unmarked, single / message | first audio (s) | a message generated in (s) | similarity (arm − A) | verdict |
|---|---|---|---|---|---|---|---|
| v3_bn_male_bn_hi | HtW331 | 80 / 80 / 16 | 0.33 / 0.62 | 3.46 | 3.5 | 0.891 (−0.009) | (P2 fails) |
| | **StW331pm** | 81 / 81 / 18 | 0.12 / 0.50 | **1.04** | 5.5 | 0.909 (+0.009) | **holds** |
| v3_gu_female_en_hi | HtW331 | 81 / 79 / 17 | 0.89 / 2.38 | 3.26 | 3.3 | 0.832 (**−0.027**) | (S6 fails) |
| | **StW331pm** | 81 / 80 / 17 | 0.97 / 1.75 | **0.96** | 4.8 | 0.855 (−0.004) | **holds** |
| v3_gu_male_en_hi | HtW331 | 81 / 81 / 18 | 0.53 / 1.92 | 4.19 | 4.2 | 0.916 (+0.005) | (P3 fails) |
| | StW331pm | 81 / 81 / 18 | 0.65 / 1.71 | 1.11 | 6.0 | 0.918 (+0.006) | P3 fails (a pause inside a fact at 2 of 37 places, A 2 of 38) |

- **StW331pm holds in two held-out Hindi slow voices of three: the round holds.** In every voice it hears at
  least what one call hears, starts speaking a 15–25 s message 2.3 to 3.1 s sooner (about 1 s after the request),
  and leaves fewer unmarked pauses on the messages. In two voices it keeps more of the voice than one call
  (+0.018 and +0.023 in mean similarity). The third voice misses P3 by one pause inside a fact.
- On these replies HtW331 in one call fails a criterion in each voice (reported; it was confirmed on single replies
  only, `cases_hi_v11` and `_v12`).
- Pack `hi_16` (HtW331 against StW331pm, 30 trials with the messages; zero ratings).

*Streaming, reported (`stream_check.py`, exploratory, read after the rounds above):* if playback starts when a
sentence arm's first call is done, no 15–25 s message would stall: every later call was ready before playback
reached it, on the job's A100 one request at a time (S4X42p, S4X42pr, S4X42pm on the Tamil read replies, 57
messages each: the tightest call +0.63 s, median +3.0 s; StW331p/pm/pk/pmk in the Tamil slow prompt, 36 each:
+2.40 s at least; StW331pm on `cases_hi_v13`, 72: +0.46 s at least, median +3.5 s; S4X42p on `cases_hi_v12`,
24: +1.02 s). A call's audio is taken as its grid's frames; a slower GPU or several requests at once would shrink the margins.

### Outcome of the eleventh line, slow prompt (22 Nov 2026; `prosody_ta_carry_slow_01`, 196014, 3763 s; `prosody_spk_42`, 196094)

The tenth line's replies and seeds, the Tamil slow development prompt. Facts single (of 63) / 15–25 s (of 45) / codes
(of 27); unmarked pauses a single reply and a message; J: the rise in pitch at the joins, arm − the same arm without
the carry (st; reported for a slow prompt).

| Arm | facts | unmarked, single / message | first audio (s) | a message generated in (s) | similarity (arm − A) | J at the first-cap cut / at sentence ends | verdict |
|---|---|---|---|---|---|---|---|
| HtW331 (one call) | 63 / 45 / 27 | 1.54 / 5.97 | 3.91 | 3.9 | 0.816 (−0.012) | | passes (reference) |
| StW331p | 61 / 40 / 22 | 1.03 / 3.72 | 0.99 | 6.0 | 0.817 (−0.010) | | M1, P1 fail |
| StW331pm | 61 / 42 / 23 | 1.08 / 3.92 | 0.99 | 6.0 | 0.816 (−0.011) | | M1 fails |
| **StW331pk** | 62 / **45** / **27** | 1.21 / 4.17 | 0.99 | 7.2 | 0.813 (−0.014) | −0.89 [−1.40, −0.44] / +0.44 [−0.68, +1.49] | **passes every criterion** |
| StW331pmk | 61 / 44 / 27 | 1.17 / 4.22 | 0.99 | 7.2 | 0.812 (−0.015) | −1.09 [−1.58, −0.63] / +0.91 [−0.16, +2.32] | passes every criterion |

- **The carried phrase gives the sentence calls back every fact and code they lost** (messages 40 → 45, codes 22 →
  27), with the first audio unchanged (0.99 s against one call's 3.91 s) and a third fewer unmarked pauses than
  one call keeps (1.21 against 1.54 a single reply). It costs 1.2 s more to generate a message (7.2 s against
  6.0 s, one call 3.9 s), all of it after the first audio.
- At the first-cap cut the next phrase rises about 0.9 st less than without the carry; at sentence ends it does not
  change. **StW331pk** is carried by the line's rule (the higher similarity) to the Tamil slow round on `cases_ta_v14`.

### Outcome of the Tamil round on `cases_ta_v13` (23 Nov 2026; `prosody_ta_midroom_confirm_01`, 196076; `prosody_spk_44`, 196138)

The eleventh fresh Tamil replies, read here for the first time (after the eleventh line's supplement on them was
frozen and sent). Judged by `layer_pilot.py --held-out` (H4Lc41r and S4X42pm). Facts single (of 81) / 15–25 s (of
39) / codes (of 18).

| Arm | facts | marks with a pause | unmarked, arm − A | inside a fact, arm − A (bound +0.10) | phrases left silent | first audio (s) | similarity (arm − A) | verdict |
|---|---|---|---|---|---|---|---|---|
| A | 65 / 28 / 7 | 0.57 | | (1 of 114 places) | | | 0.809 | |
| the plan (Pj) | 81 / 37 / 12 | 1.00 | | (2 of 143) | | | 0.809 | |
| H4X42 (L's reference) | 80 / 36 / 12 | 1.00 | −0.303 | −0.024 | 0 of 78 | | 0.783 (−0.026) | (F3 fails) |
| **S4X42pm** | 80 / **38** / 12 | 0.99 | −0.242 | **+0.083 [+0.000, +0.179]** (3 of 134) | 0 of 78 | 1.03 | 0.803 (−0.006) | **K3 fails** |
| **H4Lc41r** | 81 / 39 / 13 | 0.95 | −0.091 | **+0.179 [+0.026, +0.359]** | **1 of 78** | | 0.787 (**−0.022**) | **K3, K4, F3 fail** |

- **Neither holds.** S4X42pm misses only K3, by pauses inside a fact at 3 of 134 places against A's 1 of 114: two
  of the three are where the phrase plan pauses too on the same reply and seed (`எண்ணூற்று | அறுபது` inside a number,
  `மணி | பத்து` inside a clock time), the third a clock time again. It hears the most on the messages (38 of 39) and
  leaves no phrase silent. H4Lc41r, confirmed once on `cases_ta_v8`, does not repeat.
- The Tamil sentence architecture has now held on one set of unread replies of four (S4X42pr on `cases_ta_v9`;
  S4X42p on `_v8` and S4X42pm on `_v13` by pauses inside a fact, S4X42pr on `_v12` by one phrase left silent). The
  eleventh line's S4X42prk on the same replies is running (`prosody_ta_carry_confirm_01`).

### Outcome of the eleventh line, the Part 2 speaker (23 Nov 2026; `prosody_ta_carry_01`, 196013, 10951 s; `prosody_spk_45`, 196279)

The ninth line's replies and seeds (the Tamil replies read before); the arms without the carry are the ninth line's
clips again (the same seeds). Facts single (of 390) / 15–25 s (of 234) / codes (of 93); J: the rise in pitch at the
joins, arm − the same arm without the carry (126–127 joins over 19 messages).

| Arm | facts | unmarked, arm − A | phrases left silent | first audio (s) | a message generated in (s) | similarity (arm − A) | J (st) | verdict |
|---|---|---|---|---|---|---|---|---|
| S4X42pr | 377 / 230 / 88 | −0.193 | 2 of 372 | 1.06 | 5.0 | 0.806 (−0.003) | | passes |
| S4X42pm | 377 / 230 / 88 | −0.199 | 0 of 372 | 1.08 | 5.0 | 0.806 (−0.003) | | passes |
| **S4X42prk** | **379 / 232 / 91** | −0.174 | 2 of 372 (the same two clips) | 1.08 | 5.6 | 0.803 (−0.006) | **−0.42 [−0.65, −0.19]** | **passes every criterion** |
| S4X42pmk | 377 / 232 / 89 | −0.193 | 0 of 372 | 1.07 | 5.6 | 0.803 (−0.006) | −0.43 [−0.64, −0.21] | passes every criterion |

- **The carried phrase lowers the restart at the joins** (at sentence ends −0.60 st [−0.84, −0.35] and 0.44 dB
  quieter against S4X42pr; against one call, H4X42, what is left at sentence ends is +0.17 [−0.19, +0.53] st) and
  hears two more facts on the messages, with the first audio unchanged and 0.6 s more to generate a message.
- Both pass; level on similarity to three decimals, **S4X42prk** by more facts (the line's rule). Its two silent
  phrases are S4X42pr's, in the same clips (`காலை நேரத்தில்`, `நாளை மாலை`, the first call, which the carry does not
  touch): the risk that failed S4X42pr's replication stays with it. S4X42prk goes to a supplement of the Tamil round
  on `cases_ta_v13`, frozen before any clip of that round is read: `carry_confirm_ta_v1` (the Part 2 speaker and the
  FLEURS control, A, the plan, S4X42prk, S4X42pr for J, H4X42 for L; the round's seeds), judged by the line's
  criteria; `carry_choice.json`.

### The eleventh line's Tamil slow round on `cases_ta_v14` (declared 22 Nov 2026, before any audio of those replies)

**Arm** StW331pk, unchanged (`carry_choice.json`). **Run** `carry_confirm_slow_ta_v1`: the three held-out Tamil slow
voices, `cases_ta_v14` (16 fact, 6 control, eight two-sentence 15–25 s messages), three seeds, calibration under both
prompts first: A, the plan under the tightened prompt, HtW331, StW331pk. **Criteria** the tenth line's, per voice;
holds in two voices of three. Judged by `layer_pilot.py --held-out`, which reads only StW331pk's verdict.

### Outcome of the eleventh line's Tamil slow round on `cases_ta_v14` (23 Nov 2026; `prosody_ta_carry_confirm_slow_01`, 196114, 6893 s; `prosody_spk_46`, 196291)

The twelfth fresh Tamil replies, read here for the first time; judged by `layer_pilot.py --held-out` (StW331pk's
verdict only). Facts single (of 81) / 15–25 s (of 81) / codes (of 18).

| Held-out slow voice | A | HtW331 (one call, reported) | **StW331pk** | first audio, StW331pk − HtW331 (s) | similarity, StW331pk (arm − A) | verdict |
|---|---|---|---|---|---|---|
| v3_bn_male_bn_ta | 80 / 73 / 16 | 78 / 76 / 14 (P1 fails) | 77 / 79 / 15 | 1.19; −3.17 | 0.874 (+0.016) | **P1 fails** (single facts 77 against 80) |
| v3_gu_female_en_ta | 78 / 80 / 17 | 80 / 78 / 14 (P1 fails) | 80 / 81 / 18 | 0.93; −3.12 | 0.864 (−0.006) | **holds** |
| v3_gu_male_en_ta | 70 / 78 / 16 | 76 / 76 / 13 (P1 fails) | 76 / 78 / 13 | 1.20; −4.00 | 0.883 (−0.001) | **P1 fails** (codes 13 against 16) |

- **StW331pk holds in one held-out voice of three: the round does not hold.** It fails P1, the comparison with the
  current handoff, in two voices.
- Reported: on these replies the confirmed one-call arrangement (HtW331) fails P1 in all three voices. StW331pk hears
  at least what it hears in every voice on the messages (79, 81, 78 against 76, 78, 76) and in codes, with the
  first audio 3.1 to 4.0 s sooner and the voice no further from A. The codes lost are mostly in one message
  (`to_mid2`), which the plan under the tightened prompt also loses in one voice (0 of 3) while the current handoff
  hears it every time: the tightened prompt costs that code, and every slow arrangement here inherits it.

*What the Tamil slow sentence calls said first, measured after the rounds above were read (`prompt_leak.py`,
exploratory):* the words inserted before a code in the tenth line (`… வேஷம் போட்டால் போகிறது`) are the Tamil slow
prompts' own reference text, which ends `… கொஞ்சம் பேசி, வேஷம் போட்டால் போகிறது.` (or, in two held-out voices,
`ஆனால் அவன் எதிர்பார்த்த சந்தர்ப்பம் ஒன்றும் கிட்டவில்லை.`): the generator reads on from the prompt at the start of
a call. Clips whose transcript holds one of the prompt's last eight words that no reply of the run asks for:

| Tamil slow prompt | A | Ht | HtW331 | Pt | StW331p | StW331pm | StW331pk | StW331pmk |
|---|---|---|---|---|---|---|---|---|
| development prompt (`carry_slow_ta_v1`, 99 clips an arm) | 6 | (2) | 3 | 2 | 2 | 2 | **0** | **0** |
| `cases_ta_v14`, three held-out voices (270 clips an arm) | 8 | | 3 | 0 | | | 3 | |

The current handoff does it too. The carried phrase stopped it on the development prompt and not entirely on the
fresh replies (three clips, all the word `ஆனால்` at a sentence start, in the voice whose prompt ends on a sentence
that begins with it). No Hindi prompt, the Part 2 speaker's Tamil prompt nor the FLEURS prompt shows it (0 in every
arm of `carry_ta_v1`, `midroom_confirm_ta_v1` and `sentslow_confirm_hi_v1`). A recogniser's reading, not a listener's.

### The tenth line's Hindi replication on `cases_hi_v14` (declared 23 Nov 2026, before any audio of those replies)

StW331pm held once (`cases_hi_v13`, two held-out slow voices of three); every recommendation so far has been run
twice. **Run** `sentslow_replicate_hi_v1`: StW331pm and HtW331, unchanged, in the three held-out Hindi slow voices,
on the thirteenth fresh Hindi replies `cases_hi_v14` (16 fact, 6 control, eight two-sentence 15–25 s messages),
three seeds, calibration under both prompts first, with A and the plan under the tightened prompt. **Criteria** the
tenth line's, per voice; holds in two voices of three. Judged by `layer_pilot.py --held-out` (StW331pm's verdict).

### Outcome of the eleventh line's supplement on `cases_ta_v13` (23 Nov 2026; `prosody_ta_carry_confirm_01`, 196306, 3157 s; `prosody_spk_47`, 196964)

Frozen before any clip of the Tamil round on those replies was read; the round's seeds. Facts single (of 81) / 15–25 s
(of 39) / codes (of 18).

| Arm | facts | unmarked, arm − A | inside a fact, arm − A (bound +0.10) | phrases left silent | first audio (s) | J (st) | similarity (arm − A) | verdict |
|---|---|---|---|---|---|---|---|---|
| S4X42pr (J's twin) | 79 / 36 / 12 | −0.227 | +0.083 [+0.000, +0.179] (3 of 128) | 0 of 78 | 1.03 | | 0.801 (−0.008) | (K3 fails) |
| **S4X42prk** | 80 / 38 / 12 | −0.076 [−0.348, +0.182] | **+0.115 [+0.026, +0.218]** (4 of 127) | 0 of 78 | 1.03 | **−1.05 [−1.46, −0.64]** | 0.793 (−0.016) | **K3 fails** |

- **S4X42prk does not hold: K3** (pauses inside a fact, and the unmarked pauses' upper end over the bound). J holds by
  a wide margin: the carried phrase takes 1.05 st off the rise at the joins on unread replies. On these replies
  every arm that follows the plan pauses inside a Tamil numeral a little more often than the current handoff (the
  plan 2 of 143 places, H4X42 2 of 139, the sentence arms 3 to 4 of about 130; A 1 of 114).
- *Reported, exploratory:* the frames a phrase gets do not explain those pauses. Over the Tamil runs of the ninth line
  onward, phrases holding a fact with a pause inside it got the same frames per unit of text weight as those
  without (1.50–1.51 in every arm); they were slightly longer phrases.

### Outcome of the tenth line's Hindi replication on `cases_hi_v14` (23 Nov 2026; `prosody_hi_sentslow_replicate_01`, 196354, 5521 s; `prosody_spk_47`)

| Held-out slow voice | arm | facts (of 81 / 81 / 18) | unmarked, single / message | first audio (s) | similarity (arm − A) | verdict |
|---|---|---|---|---|---|---|
| v3_bn_male_bn_hi | HtW331 | 80 / 79 / 16 | 0.27 / 0.58 | 3.68 | 0.890 (−0.003) | (P1 fails) |
| | StW331pm | 80 / 80 / 16 | 0.20 / 0.21 | 1.09 | 0.905 (+0.012) | **P1 (codes 16 against A's 18), P3 fail** |
| v3_gu_female_en_hi | HtW331 | 79 / 79 / 13 | 1.26 / 2.75 | 3.47 | 0.820 (**−0.030**) | (P1, P4, S6 fail) |
| | StW331pm | 80 / 81 / 16 | 0.94 / 1.88 | 0.93 | 0.849 (−0.001) | **P1 fails** (codes 16 against 18) |
| v3_gu_male_en_hi | HtW331 | 80 / 81 / 18 | 0.64 / 2.25 | 4.38 | 0.915 (+0.004) | (holds) |
| | **StW331pm** | 81 / 81 / 18 | 0.79 / 1.38 | 1.12 | 0.915 (+0.005) | **holds** |

- **StW331pm holds in one held-out voice of three: the replication does not hold.** In two voices it reads a spelled
  code wrong more often than the current handoff (16 of 18 against 18). The one-call arrangement HtW331 does
  worse on the same replies (16 and 13 codes). Where HtW331 loses the voice (−0.030), StW331pm keeps it (−0.001).
- On both new sets the slow arrangements lose codes that the current handoff reads in full, in both languages, more
  in the voices whose prompts lose more pause to the edit. The fifth stage's served seconds (a phrase holding a
  code given no fewer seconds than the prompt as served would give it) restored Tamil codes under the tightened
  plan but gave unmarked pauses back. Under held silences and the prompt push of 3, that cost may not come back:
  this is the twelfth line below.

### The ninth stage's twelfth line: spelled codes at the length the prompt as served gives them (declared 23 Nov 2026, before any audio of these arms)

**Why.** On the two newest sets of unread replies the slow arrangements lose spelled codes the current handoff reads
in full, in both languages: HtW331 13–16 of 18 where A reads 16–18, and StW331pm and StW331pk fail P1 by codes
(`cases_hi_v14`, `cases_ta_v14`). The tightened prompt is shorter, and the generator sizes speech from the prompt,
so a code under it gets fewer frames: a code read faster than the voice reads it loses a digit (`… சி கே த்ரீ சிக்ஸ்
டூ ஃபைவ் நைன்` for `C K, eight three, six two five nine`). The fifth stage gave each phrase holding a code no fewer
seconds than the prompt as served would give it (St). That restored Tamil codes under the tightened plan (+0.15
[+0.08, +0.22]) but gave unmarked pauses back, under phrases generated one at a time. Under held silences and the
prompt push of 3, which keep the copied pauses out, the floor may not bring them back. **The change**
(`design.served_codes`): the carried plan with `served_floor` on every phrase that holds a spelled code, nothing else.
**Arms** HtW331c (HtW331 with it), StW331pkc (StW331pk with it: one call per sentence, the carried phrase, each phrase
its own room, so that the floor is not divided away). **Run** `served_ta_v1`, `served_hi_v1`: the slow development
prompt, calibration under both prompts; the read replies whose codes were lost (`cases_*_v13`, `_v14`; single and
15–25 s), three seeds: A, the plan under the tightened prompt, HtW331, HtW331c, StW331pk, StW331pkc. The development
prompt is cut about as much as the held-out ones (to 0.84–0.86 of its length; they 0.82–0.98), and the held-out
voices stay out of development. **Criteria**, per floored arm: the slow line's (S1 to S6, S5 over every clip; for
StW331pkc also M1 and L against HtW331). Reported: on the replies that hold a code, codes exact, arm − its twin
without the floor, paired per reply; unmarked pauses, arm − twin (the fifth stage's cost). **Carried**: a floored arm
that passes in a language, to a slow round on fresh replies in the three held-out voices written before any of their
audio (`cases_ta_v15`; a new Hindi set). If both pass, StW331pkc (the first audio).

### Outcome of the twelfth line (24 Nov 2026; `prosody_ta_served_01`, 197015, `prosody_hi_served_01`, 197017; `prosody_spk_48`, 198269)

The slow development prompt on the read replies `cases_*_v13` and `_v14`, three seeds. Both pulls first broke off
(ssh 255 during the copy); each run was pulled again and every clip checked against the hash its job recorded (760 of
760, 832 of 832) before anything was measured. Facts single (of 162) / 15–25 s (of 120 Tamil, 162 Hindi) / codes (of 36).

| Arm | Tamil: facts | unmarked, single / message | similarity | Hindi: facts | unmarked, single / message | similarity |
|---|---|---|---|---|---|---|
| A | 155 / 116 / 29 | 5.45 / 11.33 | 0.829 | 159 / 152 / 31 | 1.64 / 3.81 | 0.838 |
| HtW331 | 158 / 118 / 31 | 2.83 / 5.50 | 0.825 | 162 / 160 / 35 | 0.64 / 1.48 | 0.843 |
| HtW331c | 158 / 119 / 28 | 2.93 / 6.06 | 0.826 | 161 / 161 / 32 | 0.65 / 1.60 | 0.843 |
| StW331pk | 157 / 118 / 32 | 2.08 / 4.58 | 0.830 | 161 / 161 / 34 | 0.61 / 1.23 | 0.844 |
| StW331pkc | 157 / 117 / 34 | 2.08 / 4.58 | 0.830 | 161 / 162 / 34 | 0.61 / 1.10 | 0.844 |

- **Every arm passes every criterion in both languages**, the twins without the floor included. In this prompt the
  slow arrangements lose no codes to the current handoff on these replies (A 29 and 31 of 36), so the line's reason
  is not present here. Codes exact on the replies that hold one, arm − its twin: HtW331c −0.083 [−0.222, +0.083]
  (Tamil) and −0.083 [−0.194, +0.028] (Hindi); StW331pkc +0.056 [−0.139, +0.278] and 0.000 [−0.083, +0.083]. No gain
  is seen. The fifth stage's cost does not come back either (unmarked pauses within 0.1 of each twin's but HtW331c
  on the Tamil messages, +0.56).
- By the line's rule **StW331pkc is carried in both languages** (both floored arms pass; the sentence arm). In
  Hindi this is also the first run of the carried phrase: StW331pk passes every criterion there.

### The twelfth line's rounds on `cases_ta_v15` and `cases_hi_v15` (declared 24 Nov 2026, before any audio of those replies)

**Run** `served_confirm_ta_v1`, `served_confirm_hi_v1`: the three held-out slow voices of each language, the fresh
replies `cases_ta_v15` / `cases_hi_v15` (16 fact, 6 control, eight 15–25 s messages; three spelled codes each),
three seeds, calibration under both prompts first: A, the plan under the tightened prompt, HtW331, StW331pk (the
twin without the floor) and **StW331pkc** (`served_choice.json`). **Criteria** the tenth line's for StW331pkc, per
voice; holds in two voices of three. Reported: codes exact, StW331pkc − StW331pk, paired per reply (whether the
floor gives back what the held-out voices lose); StW331pk's own verdicts.

### Outcome of the twelfth line's rounds on `cases_ta_v15` and `cases_hi_v15` (24 Nov 2026; `prosody_ta_served_confirm_01`, 198335, `prosody_hi_served_confirm_01`, 198336; `prosody_spk_49`, 199396)

The thirteenth fresh replies of each language, read here for the first time; judged by `layer_pilot.py --held-out`
(StW331pkc's verdict). The pulls were stopped once by the machine running short of memory; both runs were pulled
again and every clip checked against its job's hash (1209/1209, 1191/1191) before anything was measured, one run at
a time. Facts single (of 81) / 15–25 s (of 81) / codes (of 18); first audio on the messages.

| Held-out slow voice | A | HtW331 (one call) | StW331pk (no floor, reported) | **StW331pkc** | StW331pkc: first audio (s); similarity (arm − A) | verdict |
|---|---|---|---|---|---|---|
| Tamil v3_bn_male_bn_ta | 80 / 78 / 17 | 79 / 79 / 15 | 80 / 81 / 17 (holds) | 81 / 80 / 18 | 1.2; +0.013 | **holds** |
| Tamil v3_gu_female_en_ta | 78 / 80 / 18 | 81 / 78 / 16 | 81 / 81 / 18 (holds) | 81 / 80 / 16 | 0.9; −0.009 | P1 fails (codes 16 against 18) |
| Tamil v3_gu_male_en_ta | 68 / 76 / 14 | 81 / 79 / 14 | 79 / 77 / 15 (M1 fails) | 79 / 78 / 17 | 1.2; −0.001 | **holds** |
| Hindi v3_bn_male_bn_hi | 81 / 79 / 13 | 81 / 79 / 15 | 80 / 81 / 14 (P2 fails) | 80 / 81 / 12 | 1.1; +0.007 | P2 fails (−0.26 [−0.58, +0.08]) |
| Hindi v3_gu_female_en_hi | 81 / 81 / 18 | 81 / 81 / 17 (voice −0.030, fails) | 81 / 81 / 18 (holds) | 81 / 81 / 18 | 0.9; −0.001 | **holds** |
| Hindi v3_gu_male_en_hi | 79 / 80 / 16 | 81 / 80 / 15 | 81 / 81 / 17 (holds) | 81 / 81 / 17 | 1.1; +0.003 | **holds** |

- **StW331pkc holds in two held-out slow voices of three in both languages**: the first slow-prompt arrangement with
  a first audio of about a second to hold on unread replies in Tamil and in Hindi in the same round. The voice is
  kept in every voice (−0.009 to +0.013), including the one where one call loses it (−0.030).
- **The floor is not what holds.** Codes exact, StW331pkc − its twin StW331pk, paired per reply: Tamil +0.11
  [0.00, +0.33], −0.22 [−0.56, 0.00], +0.11 [0.00, +0.22]; Hindi −0.11 [−0.22, 0.00], 0.00, 0.00. The twin without
  the floor would hold in two voices of three in each language too (reported, not judged); the floor moves which
  Tamil voice fails. What carries over is one call per sentence with the carried phrase (StW331pk, the eleventh line).
- Reported: no message would stall if streamed (the tightest call +0.26 s, median about +2.5 s); the prompt's own
  words in 2 of 90 clips in one Tamil voice (A 4, HtW331 3), none elsewhere.

### The twelfth line's replication on `cases_ta_v16` and `cases_hi_v16` (declared 24 Nov 2026, before any audio of those replies)

StW331pkc held once in each language (`cases_*_v15`); every recommendation so far has been run twice. **Run**
`served_replicate_ta_v1`, `served_replicate_hi_v1`: the round's arms unchanged (A, the plan under the tightened
prompt, HtW331, StW331pk, StW331pkc) in the three held-out slow voices of each language, on the fourteenth fresh
replies `cases_*_v16` (16 fact, 6 control, eight two-sentence 15–25 s messages; three spelled codes each), three
seeds, calibration under both prompts first. **Criteria** the tenth line's for StW331pkc, per voice; holds in two
voices of three. Reported, as in the round: StW331pk's own verdicts and codes exact, StW331pkc − StW331pk.

### Outcome of the twelfth line's replication on `cases_*_v16` (24 Nov 2026; `prosody_ta_served_replicate_01`, 199472, `prosody_hi_served_replicate_01`, 199475; `prosody_spk_50`, 199635)

The fourteenth fresh replies, read here for the first time (pulled at the first try; every clip checked against
its job's hash, 1182/1182 in each; measured one run at a time). Facts single (of 81) / 15–25 s (of 81) / codes (of 18).

| Held-out slow voice | A | HtW331 | StW331pk (reported) | **StW331pkc** | similarity, StW331pkc (arm − A) | verdict |
|---|---|---|---|---|---|---|
| Hindi v3_bn_male_bn_hi | 81 / 80 / 18 | 81 / 81 / 18 | 81 / 80 / 15 (P1 fails) | 81 / 81 / 18 | +0.004 | **holds** |
| Hindi v3_gu_female_en_hi | 81 / 81 / 18 | 80 / 80 / 17 (voice −0.026, fails) | 81 / 80 / 17 (holds) | 81 / 81 / 18 | +0.001 | **holds** |
| Hindi v3_gu_male_en_hi | 79 / 80 / 17 | 81 / 80 / 17 | 79 / 81 / 18 (holds) | 79 / 81 / 18 | +0.005 | **holds** |
| Tamil v3_bn_male_bn_ta | 77 / 78 / 16 | 77 / 74 / 15 | 76 / 81 / 15 (P2 fails) | 79 / 81 / 18 | +0.015 | P2 fails (−0.455 [−0.970, +0.045]) |
| Tamil v3_gu_female_en_ta | 80 / 81 / 18 | 79 / 78 / 15 | 81 / 81 / 15 (P1 fails) | 80 / 81 / 14 | −0.010 | P1 fails (codes 14 against 18) |
| Tamil v3_gu_male_en_ta | 74 / 76 / 17 | 80 / 79 / 14 | 78 / 78 / 17 (S5 fails) | 78 / 78 / 17 | −0.001 | **holds** |

- **Hindi: StW331pkc holds again, in all three held-out slow voices** (two of three on `cases_hi_v15`). It is the first
  slow-prompt arrangement with a first audio of about a second to hold on two sets of unread replies. It keeps
  the voice in every voice (+0.001 to +0.005 against A), including the one where one call loses it (−0.026), and
  reads every code the current handoff reads. Here the floor counts: without it, StW331pk reads 15 codes of 18 in
  one voice (codes exact, StW331pkc − StW331pk, +0.167 [+0.056, +0.278]) and would hold in two voices of three.
- **Tamil: StW331pkc does not hold again** (one voice of three), so in Tamil it rests on one set of unread replies
  (`cases_ta_v15`). It fails on unmarked pauses in one voice and on codes in another (14 of 18, where A reads all).
- Reported: no message would stall if streamed (the tightest call +0.25 s).

## Not claimed

No official score is estimated. Silence statistics, ASR and pitch are measured acoustic effects; a naturalness or
fluency improvement needs native listeners, of whom there were none at handoff. One team speaker, the benchmark's
two reference clips and three studio artists of a public corpus (four prompts); the replies are authored, not sampled.
Speaker similarity is one embedding model's cosine, a diagnostic.

## Run

```
python -m eval.experiments.prosody_research.design diag_ta_v1                       # size and digests of a table
python -m frontend.experiments.retrieval_research.campaign --state outputs/prosody_research/campaign.json \
    submit prosody_ta_smoke_01 --queue debug --walltime 00:25:00 --phase smoke -- \
    {python} -m eval.experiments.prosody_research.job --design smoke_v1 --out {out}  # GPU: inside an allocation only
python -m eval.experiments.prosody_research.measure outputs/prosody_research/runs/<run>/out   # CPU: admission, gaps, contrasts
#   a run with no known-boundary clips of its own (the pilots) takes the variant its diagnosis admitted: --variant dual/edges/sum
python -m eval.experiments.prosody_research.summary outputs/prosody_research/runs/<run>/out   # the tables the findings note quotes
python -m eval.experiments.prosody_research.confirm --arm Pj --lang ta <run out> <run out>    # the confirmation's criteria, voice by voice
python -m eval.experiments.prosody_research.slow_pilot <run out> <run out>                    # the slow-prompt pilot's criteria and choice
python -m eval.experiments.prosody_research.prompt_pilot <run out> <run out>                  # the fourth pilot (the prompt itself): criteria and choice
python -m frontend.experiments.retrieval_research.campaign --state outputs/prosody_research/campaign.json \
    submit prosody_spk_01 --queue standard --walltime 00:20:00 --phase diagnostic -- <Part 2 python> \
    -m eval.experiments.prosody_research.speaker_check embed --runs <run> [<run> ...] --out {out}   # GPU: ECAPA, Part 2's environment
python -m eval.experiments.prosody_research.speaker_check table outputs/prosody_research/runs/<run>/out/speaker.jsonl
python -m eval.experiments.prosody_research.code_time outputs/prosody_research --write codes.csv   # every code in every clip: time given, heard or not
python -m eval.experiments.prosody_research.second_asr table outputs/prosody_research <whisper.jsonl>   # two recognisers, code by code (transcribe: GPU, Part 2's environment)
python -m eval.experiments.prosody_research.code_test <codes_ta out> <codes_hi out>            # the code test's written rules
python -m eval.experiments.prosody_research.code_sheet build outputs/prosody_research --name N --dest DIR   # a sheet for a person to write the code heard
python -m eval.experiments.prosody_research.grid_check <run out>                             # sixth stage: the grid path's mechanics (the loop, silence in tokens, where the holds fall)
python -m eval.experiments.prosody_research.grid_pilot <grid_ta out> <grid_hi out> [--candidates H3 H6]   # the grid pilot's criteria and choice
python -m eval.experiments.prosody_research.grid_shares outputs/prosody_research             # mining: where one call reaches each comma; class seconds
python -m eval.experiments.prosody_research.repair_plan <grid_ta out> <grid_hi out> --arms A H3 --write eval/experiments/prosody_research/repairs_v1.json
python -m eval.experiments.prosody_research.repair_report <repair out> --sources <grid_ta out> <grid_hi out>   # the repair step's rule
python -m eval.experiments.prosody_research.grid_slow <gridslow out> <gridslow out> [--held-out]   # a slow prompt, its pauses cut short, with held silences
python -m eval.experiments.prosody_research.grid_confirm <grid_confirm_ta out> <grid_confirm_hi out> [--arm H4]   # held silences against the current handoff, fresh replies
python -m eval.experiments.prosody_research.grid_pauses <grid out> <grid out> [--arm H3] [--control]   # mining: where a grid arm's unmarked pauses sit, and the room its grid gives the words
python -m eval.experiments.prosody_research.sampler_pilot <sampler_ta out> <sampler_hi out> [--speaker <speaker.jsonl>]   # seventh stage: the generator's settings in one call
python -m eval.experiments.prosody_research.layer_pilot <layer_fast out> <layer_slow out> --speaker <speaker.jsonl>   # eighth stage: layer-disentangled guidance and the architecture
python -m eval.experiments.prosody_research.pitch <run out> --arms A Pj --voice V             # pitch and level at the plan's cuts
python -m eval.experiments.prosody_research.pack build <run out> --name N --left A --right Pj --voice V --dest DIR
python -m eval.experiments.prosody_research.manifest outputs/prosody_research                # pin results (results_manifest.json)
pytest eval/experiments/prosody_research frontend/handoff/tests
```

| File | What |
|---|---|
| `cases_author.py`, `cases_*_v1.jsonl` … `cases_*_v6.jsonl` | the development replies, the held-out replies, the second held-out replies, the code replies and the third and fourth held-out replies, frozen with labels, facts and the expected handoff |
| `voices.json` | every voice prompt by SHA-256, with its transcript and provenance (audio is never committed) |
| `design.py`, `frozen_tables.json` | the request tables; a table that has been run must keep its effective digest (test) |
| `job.py` | the GPU job: bind (and build any edited prompt), generate (calibration clips first), compose known-boundary clips, align, transcribe, pitch; for a grid table also the check of the filling loop against the package and the finished grids (`tok/`) |
| `infill.py` | the sixth stage: the grid layout, the study's own filling loop (the package's, started from a partly filled grid), holds made of the codec's silence or of the model's own pause, and repair |
| `grid_check.py`, `grid_pilot.py`, `grid_slow.py`, `grid_confirm.py` | the grid path's mechanics from a pulled run, and the written rules of the grid pilot, of the slow-prompt step and of the held-out test against the current handoff |
| `grid_shares.py` | mining: where one call reaches each comma against ways of dividing a grid; the class seconds frozen in `design.CLASS_SECONDS` |
| `grid_pauses.py` | mining: where a grid arm's unmarked pauses sit among the plan's phrases, and the frames its grid gives the words against one call |
| `one_call_mining.py` | mining: where one call drops its words, how it shares its time, and which token layers move when the voice goes |
| `layer_pilot.py` | the eighth stage's written rules: one-call arms, the architecture, slow prompts, and the held-out round |
| `sampler_pilot.py` | the seventh stage: the written rule of the pilot of the generator's own settings (`design.SAMPLER`) in one call |
| `repair_plan.py`, `repairs_v1.json`, `repair_report.py` | the clips that lost a fact and the frames to empty (frozen), and the repair step's rule |
| `submit_on_host.py` | sends a job to one named node through the campaign tool (written after two stalls on one node) |
| `acoustics.py`, `measure.py`, `secondary.py`, `transcript.py`, `summary.py` | CPU measurements and tables; `acoustics.tighten` is the prompt edit of the fourth pilot |
| `confirm.py`, `slow_pilot.py`, `prompt_pilot.py` | the written criteria of the confirmation, of the slow-prompt pilot and of the prompt pilot, applied voice by voice |
| `speaker_check.py` | Part 2's speaker-similarity measure over finished clips (a job in Part 2's environment) and its table |
| `code_time.py`, `second_asr.py`, `code_test.py`, `code_sheet.py` | the fifth stage: every code against the time it got, a second recogniser, the code test's rules, and a sheet for a person |
| `pitch.py` | pitch and level before and after a comma, arm against arm (numpy tracker, checked against the job's pyin tracks) |
| `natural.py`, `pause_model.py` | native read speech: rates, pauses, and the pause predictor that was not kept |
| `pack.py` | the blinded listening pack and its scorer |
| `manifest.py`, `results_manifest.json` | per run: job, snapshot, table digests, the hash of every result table and of the clip list |
