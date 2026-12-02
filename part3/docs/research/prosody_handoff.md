# How the Part 2 voice speaks Part 3's text: pace, pauses and punctuation

Branch `research/part3-audio-prosody` (base `5ee1280`), 18–20 Nov 2026. Protocol and decision rules:
[`eval/experiments/prosody_research/README.md`](../../eval/experiments/prosody_research/README.md). Runs: `docs/LOGBOOK.md`.
Nothing here changes a default. **No listener has scored anything**: every number below is a measured silence, a
rate, or what a speech recogniser wrote down. None of it is an estimate of an official score.

## The answer in short

**Why it sounds wrong.** The voice model decides how long a reply will last before it says a word: it counts
characters and multiplies by the speed of the voice prompt. For this text that number is wrong, in a direction that
depends on the prompt.

- **The Part 2 speaker's prompt is a fast one: too few frames.** Tamil comes out at 6.5 and Hindi at 6.7 syllables a
  second, faster than nine in ten native read utterances. A comma is followed by a pause less than half the time in
  Tamil. Words inside long numbers are lost: a speech recogniser misses 6 of 63 facts in short Tamil replies and 10
  of 45 in messages of 15–25 s, and another seed does not bring them back.
- **The other development prompts are slower ones: up to twice the frames.** The slowest makes six unmarked
  pauses in a short Tamil reply and pauses at 68 of 163 places *inside* a number, with every fact still heard. That
  is the "gaps around numbers" complaint in its plainest form. These prompts are slow mostly because they pause (6
  to 17 pauses in a prompt of 20 to 28 s), and the more a prompt pauses, the more its replies pause where nothing is
  written.
- **Part 3's text adds three smaller defects**: a Tamil ending glued to an English word comes apart (`loan க்கு`), an
  opening bracket is dropped, a line break is lost. They change how the ending is heard, not the gaps.

**What was tried.** One opt-in plan: write the ending onto its stem, generate the reply phrase by phrase (cut only at
marks the source wrote, never inside a fact), fix the silence after each phrase, and optionally bound each phrase's
length by native speaking rates. For slow prompts, on top of that plan: ceilings on a phrase's length, and the prompt
itself with its own pauses cut short.

**What it did** (measured; held-out replies, three seeds).

- *Part 2 speaker's voice: every criterion written beforehand holds.* Tamil: facts heard 59 of 60 on short replies
  against 54, 37 of 39 at 15–25 s against 26, dropped phrases none against 14, marks followed by a pause 0.93 against
  0.48, no more unmarked pauses. Hindi: 114 of 114 facts on the longer messages against 101, dropped phrases 1
  against 18. The same extra seconds in one call do not do it.
- *The three slower voices: not fixed.* The phrase plan leaves their pauses (its criteria hold in one of the three).
  A ceiling at a native rate removes the pauses (6.0 to 0.8 per reply in the slowest) and works for the one voice
  that already speaks near that rate, but loses facts in the two that speak slower (120 of 156 against 154).
- *How tight a ceiling may be* was then piloted on development replies: no single setting passed in every voice. The
  pattern is one curve. A ceiling at or just under a voice's own rate removes most of its pauses and keeps its facts
  (3.4 to 1.2 pauses a reply, 61 of 63 facts against 62); half a syllable a second tighter, facts go.
- *The prompt itself* was tested last, as a matched experiment: the same slow prompt with its own pauses cut to
  0.1 s, same replies and seeds. On development replies the phrase plan under that prompt passed every criterion
  written beforehand (3.4 to 1.0 unmarked pauses a reply in Tamil, 1.1 to 0.5 in Hindi). On fresh replies in the
  three held-out slow voices it removed the pauses again (3.6 to 1.5 a reply in Tamil, 1.4 to 0.5 in Hindi; in the
  slowest voice 77 of 140 places inside a fact paused, then 24 of 151) and failed its rule on spelled codes and, in
  one voice, on facts: **not confirmed**. The two other ways of taking the time away did no better: a ceiling at 0.9
  of the voice's own rate removed fewer pauses and lost more in Tamil, and a single call of the same length lost
  facts on the longer messages. For slow prompts the cause is shown and the trade is measured; no remedy is confirmed.
- *Spelled codes* were then looked at on their own. Part of the lost codes was the study's own reading of the
  transcript, which missed letter names the recogniser writes together; corrected, the tightened prompt lost 3 of 72
  Tamil codes and 6 of 90 Hindi ones, not 8 and 6, and no "facts heard" figure changed. What is really fragile is a
  few codes with doubled symbols (`K A, zero five, M M, two two eight one`) when one is left in a short phrase of
  its own or squeezed for time. A rule that keeps a doubled code with its neighbours brought them back but failed
  its own test in Tamil and costs the Part 2 speaker half the comma pauses in those replies: nothing is carried.
- *The Part 2 speaker a second time.* That second set of fresh replies was also spoken in the Part 2 speaker's voice
  with and without the plan, and the first result repeats: facts on the longer messages 39 of 39 against 30 (Tamil)
  and 50 of 51 against 37 (Hindi), dropped phrases none against 10 and 14. By Part 2's own speaker-similarity
  measure the plan changes nothing (0.80 against 0.79 and 0.78 against 0.77 to the enrollment; no clip under 0.5).
- *The pauses given to the generator inside one call* (the sixth stage). The generator fills a grid of audio tokens
  and never overwrites a filled cell, so a few frames between two phrases can be filled with silence before it
  starts. That silence has to be a pause the model itself wrote; the codec's digital silence spreads and whole
  phrases go unspoken. Tested by rules written beforehand:
  - *In place of the phrase plan:* no. The pilot was negative (Tamil keeps fewer facts than under the plan).
  - *In place of the current handoff, Part 2 speaker, a third set of fresh replies:* it holds in Hindi and not in
    Tamil. Hindi: 60 of 60 and 39 of 39 facts against 58 and 32, a pause at every mark against 0.45 of them, no
    unmarked pause on single replies (three in the nine 15–25 s messages, against one), a 15–25 s message
    generated in 1.7 s against the plan's 6.9 s. Its pauses are longer than the plan's (0.62 s against 0.34 s).
    Tamil: more facts than the current handoff, and 0.56 unmarked pauses a reply against 0.21, most of them after
    the first word of a phrase. On a second look at the same replies, shorter held silences keep all of that in
    Hindi with pauses of 0.47 s and no unmarked pause on the long messages either; in Tamil they halve the extra
    pauses and still fail.
  - *For slow prompts, with the prompt's own pauses cut short:* it holds in Hindi (two of three held-out voices:
    unmarked pauses 2.46 to 0.58 and 0.42 to 0.10 a reply, every fact and code heard, in one call) and not in Tamil
    (one of three).
  - *Mending one phrase inside a finished reply:* not shown to be better than a new seed (given room, every fact
    heard in 11 of 26 tries against 8, +0.07 [−0.22, +0.36]; the phrase plan in 13 of 13 clips).

**What it costs.** One generator call per phrase: two to four times the generation time, though the first phrase is
ready in about 1.0 s against 1.5–1.7 s for a 15–25 s message.
Each phrase starts afresh: in Tamil the pitch before a comma falls 0.4 to 0.8 semitones lower than in the one-call
reply and the next phrase starts 1.0 to 1.4 semitones higher and about 1 dB louder; in Hindi about half of that. In
a slow Tamil voice the restarts are larger (about 2 semitones lower and 3 higher).

**What is not known.** Whether any of it sounds better. Nobody has listened under a protocol. Twenty-seven blinded
packs and two code sheets are ready for that, with nothing filled in.

## Words used here

- **Handoff**: the plain string Part 3 gives the voice system (`Frontend.speak`).
- **Fact**: an amount, date, time, code or number that Part 3 has written out in words. Its words are a *protected
  group*: no arm changes them.
- **Mark**: a punctuation mark between two spoken words. *Minor*: `, ; : —` and brackets. *Major*: `. ! ? ।` and a
  line break.
- **Glued ending**: a Tamil ending written onto an English word (`loan-க்கு`).
- **Frames**: the voice model's unit of time, 25 a second. It fixes how many a reply gets before it generates.
- **Pause**: at least 150 ms of silence between two words. **Unmarked pause**: one where the text has no mark.
- **Part 2 voice**: the prompt Part 2 serves for the team's development speaker (the speaker's enrollment, 0.3 s of
  silence, then native clips converted to that voice). **FLEURS control**: the reference clip the Part 3 benchmark clones, kept
  apart in every table.
- **Slow prompt, fast prompt**: by the seconds the prompt takes per unit of its text's weight (the Part 2 speaker's
  0.060; the slow ones 0.081 to 0.120). **Tightened prompt**: the same prompt audio with every pause inside it cut
  to 0.10 s, transcript unchanged. **Prompt as served**: the prompt as Part 2 builds it.
- **Heard (ASR)**: the benchmark's own fact judge applied to the transcript of Indic-Transcribe-core. A recogniser is
  not a listener: it can repair a word, and it spells some numbers in ways the judge does not match.
- **Speaker similarity**: the cosine Part 2's verify step uses (ECAPA), between a clip and a reference recording.

## The path of one reply, stage by stage

Reply `ta05` (development set), Part 2 voice, seed 0. Every stage is recorded by the job for every clip (`tts.jsonl`,
`cases.json`).

| Stage | What it holds | What changed |
|---|---|---|
| Source | `உங்கள் order-ல் மூன்று items உள்ளன: laptop ₹54,999, charger ₹1,200, மற்றும் bag ₹850.` | |
| Tagged text (`render`) | `<ta>உங்கள்</ta> <en>order</en><ta>ல் மூன்று</ta> <en>items</en> <ta>உள்ளன:</ta> <en>laptop</en> <ta>ஐம்பத்துநான்காயிரத்துத் தொள்ளாயிரத்துத் தொண்ணூற்றொன்பது ரூபாய்,</ta> …` | The hyphen is gone, but `order` and `ல்` still touch. Every mark of the source is still there |
| Handoff (`detag`) | `உங்கள் order ல் மூன்று items உள்ளன: laptop ஐம்பத்துநான்காயிரத்துத் … ரூபாய், charger ஆயிரத்து இருநூறு ரூபாய், மற்றும் bag எண்ணூற்று ஐம்பது ரூபாய்.` | **First loss.** Each tag becomes a space, so the ending `ல்` is now a word of its own |
| Text the voice model sees | the prompt's transcript, a space, the handoff (line breaks deleted) | nothing more here; a line break would go |
| Frames | 243 frames = 9.72 s for 56 syllables, fixed from a count of characters | **The pace is decided here**, before any audio: 5.8 syllables a second with the silence at both ends still to come out of it |
| Waveform | 9.72 s, of which 0.53 s is silence at the two ends | speech at 6.4 syllables a second |
| What came out | the recogniser hears `உங்கள் ஓடர் மூன்று நான்காயிரத்து தொள்ளாயிரத்து தொண்ணூற்றொன்பது ரூபாய் சார்ஜர் ஆயிரத்து இருநூறு ரூபாய் மற்றும் ஆயிரத்து இருநூறு ரூபாய் எண்ணூற்று ஐம்பது ரூபாய்` | `ல்`, `items உள்ளன: laptop ஐம்பத்து` and `bag` are missing, so ₹54,999 has become "four thousand nine hundred ninety-nine"; one amount is said twice |
| Gaps at the colon and the two commas | 0, 95 and 265 ms | one mark of three gets a pause |

The other two seeds of the same reply lose `நான்காயிரத்து` and garble `charger ஆயிரத்து` (seed 1), and read it
through (seed 2). With the FLEURS control the same text gets 279 frames (11.16 s) and all three seeds are heard in full.

So two stages change the reply. `detag` changes the text (and two more things on other replies: an opening bracket is
dropped while the closing one stays, and a line break becomes a space, which merges two sentences when the line had no
full stop; `docs/wrong_cases.md` WC-P1 to WC-P3). The voice model's length rule decides the pace. The second is the
larger effect by far.

## The voice system, as bound

Checked inside every GPU job before anything is generated (`bind.json`):

- OmniVoice 0.2.1, fp16, 32 steps, guidance 2.0, the generator's own defaults; torch 2.11.0+cu128, transformers 5.16.1,
  one A100. The Part 3 benchmark environment and the Part 2 environment import byte-identical OmniVoice code
  (`140211d3…`).
- The length rule and the chunker restated in `frontend/handoff/backend.py` give the package's own answer on every text
  of every run (1,102 texts in the Tamil diagnosis). The instrumented generation path returns the package's own
  samples, sample for sample, chunked or not, and repeats exactly for a seed.
- Voices by SHA-256 (`voices.json`). What the rule takes from a prompt is its speed, in seconds per unit of text weight:

| Voice | Prompt after the generator's own trimming | Seconds per unit of weight |
|---|---:|---:|
| Part 2 voice, Tamil prompt (`member_k_pvcmix_ta`) | 22.4 s | 0.0604 |
| Part 2 voice, Hindi prompt (`member_k_pvcmix_hi`) | 21.3 s | 0.0627 |
| The same speaker's enrollment alone, the Part 2 fallback tier (`member_k_zeroshot`) | 14.4 s | 0.0562 |
| FLEURS control, Tamil (`fleurs_ta`) | 6.1 s | 0.0693 |
| FLEURS control, Hindi (`fleurs_hi`) | 5.9 s | 0.0959 |
| Four more Part 2 development prompts, studio artists of a public corpus through the same cascade (`v3_*`), Tamil / Hindi prompt | 19.5–28.2 s | 0.081–0.120 / 0.086–0.115 |

**The rule.** Every character has a weight: a Latin letter 1.0, an Indic letter 1.8, a vowel sign or virama 0, a
punctuation mark 0.5, a space 0.2. The reply's weight times the prompt's seconds per unit of weight is its length.
Replies longer than 30 s by that estimate are cut into pieces of about 15 s at punctuation and joined with 0.1 s of
silence; shorter ones are one pass. After generation the model trims the silence at both ends to 0.1 s and adds 0.1 s
of padding.

Three things follow from the rule alone, before any audio:

1. A comma is worth half a letter: about 30 ms with the Part 2 prompt. A native reader's comma pause is about 320 ms.
2. Counting each word with its space, a spelled letter (`I D`, `U P I`) gets 0.43 (Tamil) / 0.55 (Hindi) of the time
   of an ordinary native syllable, and a Tamil number word 0.91. An English word inside a Hindi reply gets 1.49.
3. The prompt sets the speed of everything, and these prompts differ by a factor of two. The Part 2 speaker's is the
   fast one. The four other development prompts are slow ones: the same reply gets twice the frames.

## How it was measured

- **Replies.** 26 per language, written for this study (13 with facts, 8 punctuation-matched ones with none, 3 messages
  of 15–25 s, 2 of more than 30 s), a held-out set of 21 per language, a second held-out set of 19 written before
  the fourth pilot's audio existed, and 19 code replies written for the fifth stage. Written by a model, not
  reviewed by a native speaker. No benchmark, test or natural-holdout text. The reading of every fact is the deterministic one
  frozen with the case, and every arm speaks the same letters in the same order (tests).
- **Arms change one thing.** One seed per reply, voice and repeat is shared by all arms; three repeats. An arm whose
  text equals the current handoff for a reply is the same clip and is not counted as evidence.
- **Silence**: 20 ms frames at least 35 dB under the clip's speech level, for 30 ms or more.
- **Word times**: forced alignment with MMS-1b-all (Latin letters scored by its English adapter). A **gap** is all
  silent time between two aligned words.
- **The aligner was tested before use, and failed the test as first written.** The test: clips put together from
  separately generated pieces with a known cut and a known inserted silence. Edge error came out at 138–145 ms median
  against a 60 ms bar. The cause is in the audio: every generated piece opens with a quiet non-speech sound and a short
  silence before its first word, so the "known" cut was not where speech starts. Recorded as failed. Before any arm was
  compared, the measure was amended: the gap is all silent time (not the longest stretch), the test compares each cut
  with 150 or 400 ms inserted against the same cut with 0 ms, and boundaries next to a word aligned with confidence
  under 0.05 are left out. Amended test, reporting half: 1.00 / 1.00 / 1.00 in Tamil (77% of boundaries kept); Hindi
  1.00 counting the neighbours the analysis keeps and 0.89 counting all (bar 0.90), a reading chosen after seeing the
  Hindi number. A second, independent aligner is still the open check.
- **In long messages about half the boundaries are kept** (45–55%): the aligner cannot place words that were not
  spoken. Pause counts there are rough.
- **Native reference**: 1,373 Tamil and 1,550 Hindi utterances of IndicTTS read speech (one female and one male speaker each),
  through the same silence detector and aligner.
- **Statistics**: paired differences within a reply and voice, repeats averaged within a reply, 95% bootstrap interval
  over replies. Transcript counts are over all repeats.
- **Repeatability**: a clip asked for again in a later job (the same text, prompt, seed and length) came out sample
  for sample the same every time it was checked, on other nodes: 934 of 934 comparisons across nine pairs of jobs,
  clips under an edited prompt among them.
- **Speaker similarity**: Part 2's ECAPA cosine, run in Part 2's own environment over the finished clips; reported
  against the served prompt, against the enrollment alone for the Part 2 speaker, and against the tightened prompt.

## What the diagnosis showed

Tamil-English first, the Part 2 voice, then the control, then Hindi-English. "Single replies" are the 21 replies of
one or two sentences (5–10 s), three seeds each.

### 1. With the Part 2 prompt the reply gets too few frames, and it is spoken too fast

| Single replies, current handoff | Frames given, as syllables/s (fact replies) | Measured syllables/s, pauses out | Native read speech, measured the same way: median / 9 in 10 below |
|---|---:|---:|---:|
| Tamil, Part 2 voice | 5.99 | 6.47 | 5.31 / 6.29 |
| Tamil, enrollment alone | 6.44 | 6.78 | |
| Tamil, FLEURS control | 5.22 | 5.20 | |
| Hindi, Part 2 voice | 6.12 | 6.71 | 5.38 / 6.20 |
| Hindi, enrollment alone | 6.84 | 7.28 | |
| Hindi, FLEURS control | 4.00 | 4.85 | |

The Part 2 voice speaks faster than nine in ten native read utterances in both languages. With the Tamil prompt
0.35 s of each reply's frames is silence at the two ends, which the model then trims: the words get even less than
the rule gave. Inside facts the Tamil voice is faster still: 10.9 syllables per second of word time inside a fact
against 9.3 outside it (FLEURS control 9.0 against 7.4; in Hindi the two are about equal).

### 2. Words inside facts are lost, and more of them as the message gets longer

| Part 2 voice, current handoff | Tamil: facts heard (ASR) | Hindi: facts heard (ASR) |
|---|---:|---:|
| Single replies (5–10 s) | 57/63 = 0.90 | 60/63 = 0.95 |
| Messages of 15–25 s, one pass | 35/45 = 0.78 | 42/45 = 0.93 |
| Over 30 s, the generator's own chunking | 37/48 = 0.77 | 60/69 = 0.87 |
| Over 30 s, chunking switched off | 33/48 = 0.69 | 50/69 = 0.72 |
| FLEURS control, every length with chunking | 1.00 | 1.00 |

Read one by one, the nine misses in single replies are eight real losses and one spelling the judge does not match:
₹54,999 heard as "four thousand nine hundred ninety-nine" and as "fifty nine hundred ninety-nine", ₹3,450 as
"four hundred fifty" (twice), `साढ़े चार बजे` as `साढ़े बजे`, `चौवन हज़ार` as `चौवन`, `D L zero nine` as `डी एरो नाइन`.
Where the recogniser misses words, the aligner independently fails to find them (confidence median 0.00, against
0.96 for words it finds).

**The frame count decides it.** Same text, same seeds, 15% fewer or more frames:

| Part 2 voice, single replies | Tamil facts heard | Tamil spelled codes exact | Hindi facts heard | Hindi spelled codes exact |
|---|---:|---:|---:|---:|
| 15% fewer frames | 52/63 | 9/15 | 49/63 | 6/15 |
| The generator's own | 57/63 | 15/15 | 60/63 | 13/15 |
| 15% more frames | 62/63 | 15/15 | 63/63 | 15/15 |

**Generating again does not rescue a long message.** Of the five Tamil messages of 15 s and more, four lose a fact in
every one of three seeds; in Hindi two of five. Among single replies it is one of 13 in Tamil and none in Hindi.
Part 2's verify-and-reseed step keeps the frame count, so it cannot fix these.

An official test reply has at most 40 words. The single replies here have 6 to 18 words and the 15–25 s messages 25
to 47, so a real reply lies between the first two rows.

### 3. A comma gets no time

| Single replies, current handoff | Commas and the like followed by a pause | Median gap at a comma | Sentence marks followed by a pause |
|---|---:|---:|---:|
| Tamil, Part 2 voice | 22/47 = 0.47 | 110 ms | 7/12 |
| Tamil, native read speech | 0.75 | 260 ms | |
| Tamil, FLEURS control | 11/49 = 0.22 | 0 ms | 0/12 |
| Hindi, Part 2 voice | 22/37 = 0.59 | 165 ms | 4/12 |
| Hindi, native read speech | 0.88 | 310 ms | |
| Hindi, FLEURS control | 36/44 = 0.82 | 445 ms | 12/12 |

The model does read the marks, weakly: with every mark removed from the text, the share of those places that get a
pause falls by 0.20 [0.08, 0.33] for the Tamil Part 2 voice and by 0.26 [0.09, 0.45] for the Hindi one. For the Tamil
FLEURS control the fall is 0.08 [0.00, 0.17], so the rule written before the audio ("in both voices") is not met in
Tamil. A mark becomes a pause only when frames are spare: with 15% fewer frames the Tamil Part 2 voice pauses at 0.22
of marks, with 15% more at 0.56.

### 4. Gaps at facts appear wherever there is spare time and nothing says where it should go

In single replies with the Part 2 voice there are few pauses where the text has no mark: 0.14 per reply in Tamil, none
in Hindi. They appear in three situations.

- **Longer messages.** Tamil Part 2 voice: 0.89 unmarked pauses per message at 15–25 s (3 of 8 at the edge of a fact)
  and 2.17 over 30 s (7 of 13 at the edge of a fact).
- **More frames for the whole reply.** 15% more frames add 0.35 [0.11, 0.62] unmarked pauses per reply for the Tamil
  Part 2 voice, 0.26 [0.08, 0.46] of them at the edge of a fact, and the marks gain nothing (+0.05 [−0.08, +0.17]).
  Four of the seven commas the reader writes *inside* a spaced number then get a pause: the time goes into the phone
  number. In Hindi the same 15% goes towards the marks (+0.18 [−0.02, +0.38]) and one unmarked pause appears in 63 clips.
- **A slow prompt.** The FLEURS Hindi clip gives 4.0 syllables a second. The control pauses at 0.24 unmarked places per
  reply, 9 of 15 at the edge of a fact; with 15% more frames 0.51 per reply.

So the same mechanism gives both complaints. Too few frames: fast speech, no pause at a comma, words lost in long
numbers. Too many, or more in the wrong place: pauses beside facts.

### 5. What the handoff text does

Writing the source's hyphen back (`loan-க்கு`), or the ending straight onto the stem (`loanக்கு`), changes no measured
gap (all intervals include 0). It changes how the ending is heard:

| Tamil, single replies, 63 glued endings | On its stem | Apart | Not found |
|---|---:|---:|---:|
| Part 2 voice, current handoff (`loan க்கு`) | 35 | 14 | 14 |
| Part 2 voice, hyphen (`loan-க்கு`) | 48 | 9 | 6 |
| Part 2 voice, written on (`loanக்கு`) | 59 | 3 | 1 |
| FLEURS control, current / hyphen / written on | 44 / 51 / 59 | 12 / 3 / 0 | 7 / 9 / 4 |

One split ending was heard as part of the next word (`… one க்கு road tax` as `ஒன் க்ரோர் டேக்ஸ்`), in the reply that
then lost ₹3,450. Hindi writes its postpositions as words and has no such case.

### 6. Smaller things

- **The chunker cuts inside a number.** The reader writes a comma between the two halves of a spaced phone number
  (`nine eight four zero one, two three four five six`). For the model's chunker that is a clause comma: in one
  over-length message it ended a piece there. A text with no marks at all cannot be cut and is garbled.
- **Every clip opens with a quiet non-speech sound**: the first word starts 0.38 s (Tamil) and 0.46 s (Hindi) into the
  returned clip for the Part 2 voice.
- **Questions end higher than statements**: +0.8 semitones in Tamil (9 of 9 pairs), +1.4 in Hindi (8 of 9). Not
  followed up.
- **A learned pause predictor was tried and dropped.** A logistic model on what is known before any audio (the mark,
  words and syllables since the last one, position, length), fitted on the native read speech. In Hindi "pause at the
  comma" already scores 0.95 accuracy and F1 0.84–0.88 on the held-out speaker, and the model adds nothing. The Tamil
  male speaker's transcripts have no commas, so nothing transfers between the two Tamil speakers. The data has no sentence
  boundary inside an utterance and no change of language. Kept from it: the length of a native comma pause (0.32 s)
  and the native rates.

## The remedy that was tested

**The plan** (`frontend/handoff/delivery.py`, opt-in). It changes three things and no spoken word:

1. **Text**: a glued ending is written onto its stem (`loanக்கு`), an opening bracket and a line break come back.
2. **Structure**: the reply is generated phrase by phrase. A phrase ends only at a mark the source wrote, never inside
   a fact or a name, never at a glued ending, and a comma never leaves a phrase of one word. Each phrase gets the
   generator's own frames. The silence after a phrase is fixed: 0.30 s after a comma-class mark (the median native
   comma pause), 0.50 s after a sentence. Each later phrase loses the generator's quiet opening sound.
3. **Time** (optional): no phrase gets fewer seconds than its syllables take at a fast native rate (*floor*: Tamil
   5.97, Hindi 5.93 syllables a second, the rate three in four native read utterances stay under) and, for slow
   prompts, no more than they take at a slow one (*ceiling*: 5.00 / 5.09, another fixed rate, or the voice's own
   rate). In between the generator decides.

For `ta05` above the plan is four calls: `உங்கள் orderல் மூன்று items உள்ளன:` · `laptop ஐம்பத்துநான்காயிரத்துத் தொள்ளாயிரத்துத்
தொண்ணூற்றொன்பது ரூபாய்,` · `charger ஆயிரத்து இருநூறு ரூபாய்,` · `மற்றும் bag எண்ணூற்று ஐம்பது ரூபாய்.`

Each step was added to the one before, against a control of the same strength: the same text in **one call given
exactly the seconds the plan takes**. The pilots ran on the development replies, three seeds, with rules written
before the audio (README).

### Pilots, Part 2 voice

| Tamil-English, development replies | Marks with a pause (single replies) | Unmarked pauses per reply | Facts heard: single | 15–25 s | Over 30 s | Dropped phrases, all lengths | Endings on the stem |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current handoff, one call | 29/59 = 0.49 | 0.14 | 57/63 | 35/45 | 37/48 | 15 | 35/63 |
| + text, one call | 35/57 = 0.61 | 0.17 | 56/63 | 32/45 | 39/48 | 20 | 59/63 |
| **+ phrase by phrase** (carried) | 59/62 = 0.95 | 0.05 | 61/63 | 45/45 | 45/48 | 1 | 60/63 |
| + floor (fast native rate) | 60/63 = 0.95 | 0.21 | 59/63 | 43/45 | 44/48 | 2 | 60/63 |
| + floor (median native rate) | 57/60 = 0.95 | 0.29 | 61/63 | 44/45 | 47/48 | 1 | 57/63 |
| Same seconds as the floor arm, one call | 45/62 = 0.73 | 0.51 | 61/63 | 36/45 | 45/48 | 8 | 55/63 |

| Hindi-English, development replies | Marks with a pause (single replies) | Unmarked pauses per reply | Facts heard: single | 15–25 s | Over 30 s | Dropped phrases, all lengths | Spelled codes exact, all lengths |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current handoff, one call | 26/49 = 0.53 | 0.00 | 60/63 | 42/45 | 60/69 | 17 | 44/51 |
| + phrase by phrase | 54/57 = 0.95 | 0.02 | 60/63 | 44/45 | 66/69 | 0 | 46/51 |
| **+ floor (fast native rate)** (carried) | 55/58 = 0.95 | 0.03 | 62/63 | 45/45 | 69/69 | 0 | 51/51 |
| + floor (median native rate) | 56/59 = 0.95 | 0.13 | 63/63 | 44/45 | 69/69 | 0 | 50/51 |
| Same seconds as the floor arm, one call | 51/60 = 0.85 | 0.14 | 63/63 | 41/45 | 69/69 | 3 | 49/51 |

What the pilots say:

- **Structure does the work.** Phrase by phrase, the Tamil 15–25 s messages go from 35 to 45 of 45 facts heard and
  from 6 dropped phrases to none, and marks followed by a pause from 0.49 to 0.95 (+0.46 [+0.28, +0.63] against the
  current handoff). Unmarked pauses do not rise (−0.10 [−0.22, +0.03]); pauses inside a fact stay at zero.
- **The same time without structure does not.** One call with the floor arm's seconds hears 36 of 45 facts on those
  messages and puts the time in unmarked places: 0.51 unmarked pauses per single reply, 13 of 32 at the edge of a
  fact (floor arm against it: −0.30 [−0.62, −0.02]).
- **Every reply is heard in full in at least one seed.** With the current handoff four of the five Tamil messages of
  15 s and more lose a fact in all three seeds; phrase by phrase, one does (four are heard in full in all three).
- **The floor helps in Hindi and not in Tamil.** Hindi: spelled codes 51 of 51 against 46, single-reply facts 62
  against 60, no rise in unmarked pauses (+0.02 [0.00, +0.05]), speech at 6.07 syllables a second instead of 6.46.
  Its gain is in replies with no mark inside, which the phrase plan leaves as one call. Tamil: the floor brings
  unmarked pauses back (+0.16 [+0.03, +0.30] against phrases alone, 4 of 13 at the edge of a fact) and hears no more
  facts. By the rule written beforehand the arm carried to the held-out test is **phrases alone for Tamil and phrases
  with the floor for Hindi**.
- **The pace between pauses is not fixed in Tamil.** Phrase by phrase the Tamil Part 2 voice still speaks at 6.7
  syllables a second between its pauses (the reply takes the same 5.7 s; the time moved from the words to the commas).
  The floor arms slow it to 6.4 and 6.1 at the price above. Whether a Tamil listener prefers the slower version with
  its few extra pauses is a listening question; a native Tamil reader pauses at about one unmarked boundary in five.
- **The first pilot** (source text with the hyphen kept, sentence-only cuts, 15% more frames in every phrase) agrees:
  phrases at every mark hold all its criteria; cutting only at sentences leaves commas at 0.49; 15% more frames inside
  phrases adds 0.25 [0.10, 0.43] unmarked pauses per reply.
- **What it costs in intonation.** Each phrase is generated as an utterance of its own, and that shows. Before a
  comma the pitch falls 0.4 semitones lower than in the one-call reply (−0.42 [−0.68, −0.16] for the Tamil Part 2
  voice, −0.38 [−0.83, −0.05] for the Tamil control), most of the way to where a reply ends. The next phrase then
  starts afresh: a semitone higher (+1.00 [+0.54, +1.47]) and louder (+1.2 dB [+0.8, +1.6] for the Part 2 voice,
  +2.7 dB [+1.6, +3.8] for the control) than the same words in the one-call reply. The Hindi Part 2 voice shows the
  same (−0.40 [−0.72, −0.11] before a comma, +0.6 dB after); the slow Hindi control shows no difference. A listener
  may hear a row of short sentences where a speaker would carry on. Looked at after the pilots, with a plain pitch
  tracker (90–93% of frames within a semitone of the job's pyin tracks); it was not among the rules written beforehand.
- **Cost in time.** One call per phrase: 2.0 s of generation for a single reply against 1.1 s, 5.3 s against 1.7 s
  for a 15–25 s message (one A100, calls in sequence). The first phrase can play while the rest is generated.
- **How firm the choices are.** The Tamil rejection of the floor rests on the silence threshold: at a stricter one
  (40 dB under the speech level instead of 35) the floor adds +0.05 [0.00, +0.10] unmarked pauses and would pass. The
  phrase plan's own effects in Tamil, and the Hindi choice, hold at 30, 35 and 40 dB and with every boundary kept.

**FLEURS control (kept apart).** Tamil: marks with a pause 0.96 against 0.18, no unmarked pauses, 63 of 63 facts
either way, endings on the stem 57 against 44 of 63. On its longer messages the phrase plan is weaker on spelled
codes: 22 of 27 exact against 27 of 27, a repeated zero lost in `zero zero four five one two`; with the median floor
26 of 27. A phrase that is mostly a spelled code is where the plan is weakest. Hindi (a slow prompt): the floor never
applies, so the three phrase arms are one audio; the comma pause shrinks from 530 to 335 ms as planned, and the
unmarked pauses beside facts stay (0.19 per reply against 0.24, 8 of 12 at the edge of a fact). That is what the
ceiling is for.

## On replies and voices it was not built on

The held-out table: 21 replies per language that nothing had been tuned on (12 with facts, 4 without, 3 messages of
15–25 s, 2 over 30 s), three seeds, every arm of the second pilot plus a ceiling arm, in the Part 2 speaker's voice
and in three more Part 2 development voices. The arm judged was fixed beforehand (phrases alone for Tamil, phrases
with the floor for Hindi), and so were the criteria (README).

### The Part 2 speaker: every criterion holds

| Held-out replies, Part 2 voice | Tamil: current handoff | Tamil: phrase plan | Hindi: current handoff | Hindi: phrase plan with floor |
|---|---:|---:|---:|---:|
| Marks with a pause (single replies) | 21/44 = 0.48 | 42/45 = 0.93 | 16/45 = 0.36 | 44/44 = 1.00 |
| Unmarked pauses per reply | 0.06 | 0.06 | 0.02 | 0.04 |
| Facts heard: single replies | 54/60 | 59/60 | 60/60 | 59/60 |
| Facts heard: 15–25 s | 26/39 | 37/39 | 38/48 | 48/48 |
| Facts heard: over 30 s | 50/57 | 56/57 | 63/66 | 66/66 |
| Dropped phrases, all lengths | 14 | 0 | 18 | 1 |
| Spelled codes exact, all lengths | 35/39 | 38/39 | 42/45 | 44/45 |
| Endings on the stem | 17/36 | 33/36 | | |
| Syllables a second between pauses | 6.60 | 6.82 | 6.52 | 6.14 |
| 15–25 s message: generation / first audio ready | 1.7 s / 1.7 s | 5.4 s / 1.1 s | 1.5 s / 1.5 s | 6.0 s / 1.0 s |

Paired, single replies: marks with a pause +0.45 [+0.27, +0.64] (Tamil) and +0.65 [+0.49, +0.81] (Hindi); unmarked
pauses 0.00 [−0.10, +0.10] and +0.02 [−0.04, +0.08]; pauses inside a fact unchanged at zero. The plan hears more facts
than the current handoff in all five longer messages of each language. Against one call with the floor arm's seconds
the plan still has more marks with a pause (+0.26 [+0.10, +0.44]; +0.23 [+0.05, +0.44]), and that one call hears
30 of 39 and 47 of 48 facts on the 15–25 s messages.

The Tamil floor behaves as in the pilot: it adds unmarked pauses (+0.13 [0.00, +0.27] against phrases alone) and
hears no more facts.

The cost in intonation is there too. Tamil: the pitch before a comma is 0.83 semitones lower than in the one-call
reply [0.45, 1.20], the next phrase starts 1.44 semitones higher [0.95, 1.93] and 1.1 dB louder [0.6, 1.5]. Hindi:
0.19 lower [−0.05, 0.43], 0.88 higher [0.50, 1.32], 0.8 dB louder [0.6, 1.0].

### The other three voices: a different failure, and the plan does not reach it

The three other development voices have slower prompts than the Part 2 speaker's. Left alone, they speak at 5.6, 4.3
and 4.0 syllables a second in Tamil (5.2, 4.3 and 3.7 in Hindi) against the Part 2 speaker's 6.6.

| Held-out replies; voice (its own rate) | Unmarked pauses per short reply: current handoff → carried plan → plan with ceiling | Places inside a fact with a pause: current → ceiling | Facts heard, all lengths: current → carried plan → ceiling |
|---|---|---|---|
| Tamil, `v3_bn_male_bn` (5.6) | 2.06 → 1.94 → 1.21 | 20/176 → 12/160 | 150 → 152 → 153 of 156 |
| Tamil, `v3_gu_female_en` (4.3) | 6.04 → 5.98 → 0.79 | 68/163 → 7/131 | 154 → 153 → 120 of 156 |
| Tamil, `v3_gu_male_en` (4.0) | 2.35 → 1.65 → 0.56 | 17/112 → 1/91 | 144 → 152 → 132 of 156 |
| Hindi, `v3_bn_male_bn` (5.2) | 0.54 → 0.58 → 0.27 | 4/95 → 1/112 | 169 → 171 → 172 of 174 |
| Hindi, `v3_gu_female_en` (4.3) | 2.31 → 2.21 → 0.08 | 13/96 → 2/110 | 174 → 170 → 164 of 174 |
| Hindi, `v3_gu_male_en` (3.7) | 0.73 → 0.56 → 0.06 | 5/57 → 0/68 | 173 → 172 → 165 of 174 |

With a slow prompt the current handoff has the opposite fault. It pauses at every mark and loses almost nothing, and it
is full of pauses nobody asked for: up to six per short Tamil reply (87 of 290 at the edge of a fact), and a pause at
68 of 163 places **inside** a fact. A short reply in that voice takes 4.3 s longer than it would at a native rate.
This is the "gaps around numbers" complaint in its plainest form.

- **The phrase plan does not fix that, and does little harm.** Each phrase still gets the generator's long estimate,
  so the pauses stay. It does hear more facts in two of the three Tamil voices (152 against 150 and against 144 of
  156), and the endings come out on their stems in all three (27 to 29 of 36 against 8 to 10). Its written criteria
  hold in one of the three other voices in each language (`v3_gu_male_en`). In the others the pause criteria fail,
  mostly on width: a voice that pauses two to six times a reply in both arms gives intervals such as −0.06 [−0.52,
  +0.38], and in `v3_gu_female_en` it hears a few facts fewer (153 against 154 of 156 in Tamil, 170 against 174 of
  174 in Hindi). Over the three voices facts go from 448 to 457 of 468 in Tamil and from 516 to 513 of 522 in Hindi.
  What it does lose in a slow voice, a few doubled codes left in a phrase of their own, was found later (the fifth
  stage, below).
- **A ceiling at a native rate removes the pauses, and loses the words of any voice slower than itself.** Unmarked
  pauses fall in every voice (by 5.25 [4.46, 6.06] per reply for the Tamil voice above; by 0.27 to 2.23 elsewhere)
  and pauses inside facts nearly vanish. For the voice whose own rate is near the ceiling (`v3_bn_male_bn`) nothing
  is lost: pauses halve and facts stay (153 against 150 of 156; 172 against 169 of 174). For the two slower voices
  facts go: 120 against 154 and 132 against 144 of 156 in Tamil, 164 and 165 against 174 and 173 in Hindi. The
  ceiling asked them for 5.0 syllables a second and they speak at 4.3, 4.0 and 3.7.

By the rules written beforehand: the plan is **confirmed for the Part 2 speaker and not as a remedy for every voice**
(criteria 1–3 hold in one of three other voices where two were needed, in both languages), and the ceiling at a
native rate is **not supported** (it holds in one of three slow voices in each language).

### What the slow voices need: a third pilot, negative by its rule

A slow voice keeps its own rate on every kind of reply when the generator is left alone (`v3_gu_female_en`: 4.25 to
4.36 syllables a second on short replies with and without facts and on 15–25 s messages, in both languages), and
its replies run at 3.1 to 3.7 once its pauses are counted. The length rule hands it the prompt's pauses as speaking
time. A ceiling has to take that surplus away without asking the voice to speak faster than it does: the held-out
table shows the ceiling working exactly where it sat near the voice's own rate.

So a third pilot asked how tight a ceiling may be (README, "Third pilot"; declared before its audio). Development
replies of 5 to 25 s, three seeds, in slow prompts the held-out test had not used; the phrase plan with ceilings at
4.0, 4.5 and 5.0 syllables a second and one at the voice's own rate, measured from eight calibration clips by their
silences alone.

| Voice (its own rate) and arm | Unmarked pauses per short reply | Places inside a fact with a pause | Facts heard (63 short + 45 at 15–25 s) | Spelled codes exact, of 27 |
|---|---:|---:|---:|---:|
| Tamil `v3_gu_female_gu` (4.1): current handoff | 3.38 | 37/132 | 62 + 40 | 24 |
| ceiling 4.0 | 1.17 | 19/129 | 61 + 45 | 25 |
| ceiling 4.5 | 0.65 | 7/106 | 58 + 44 | 20 |
| ceiling 5.0 | 0.38 | 3/114 | 52 + 37 | 14 |
| ceiling at the measured voice rate (3.8) | 1.41 | 24/121 | 61 + 41 | 23 |
| Hindi `v3_gu_female_gu` (4.5): current handoff | 1.14 | 8/80 | 63 + 42 | 26 |
| ceiling 4.0 | 0.60 | 4/96 | 61 + 41 | 25 |
| ceiling 4.5 | 0.33 | 3/93 | 58 + 43 | 25 |
| ceiling 5.1 | 0.22 | 1/103 | 56 + 40 | 22 |
| ceiling at the measured voice rate (4.5) | 0.35 | 3/93 | 58 + 44 | 24 |
| Hindi FLEURS control (4.85): current handoff | 0.24 | 1/76 | 63 + 45 | 27 |
| ceiling 4.0 / 4.5 / 5.1 / voice rate (5.0) | 0.19 / 0.14 / 0.06 / 0.03 | 1/78 / 0/75 / 0/86 / 0/81 | 63 + 45 in all four | 27 in all four |

- **No ceiling met all three written criteria in all three voices, so none is carried and the pilot is negative.**
  Each arm held them in at most one voice: 4.0 in the Tamil voice, 5.1 and the voice-rate ceiling in the control.
- **What the table does show is one curve.** Every step tighter removes pauses and, once the ceiling passes the
  voice's own rate, removes words. At or just under the voice's own rate the trade is good: 4.0 for the Tamil voice
  that speaks at 4.1 takes unmarked pauses from 3.38 to 1.17 a reply (−2.21 [−2.86, −1.59]) and pauses inside facts
  from 37 to 19, with one fact fewer in 63 and five more in the longer messages; 5.1 for the control that speaks at
  4.85 loses nothing. Half a syllable a second above the voice's rate, facts go.
- **The voice-rate ceiling was the right idea with a poor ruler.** The rate measured from silences alone ranged from
  3.2 to 5.1 across the eight clips of one voice, and came out at 3.8, 4.5 and 5.0 where the aligner says 4.1, 4.5
  and 4.85. It behaved like the fixed ceiling nearest to it.
- **For slow prompts the seconds matter more than the phrases.** One call with the voice-rate arm's seconds heard
  60 + 45 facts and 26 codes in the Hindi voice, against 58 + 44 and 24 for the phrase plan with the same seconds.

What follows for a slow prompt, as a hypothesis for the next test and not a result: a ceiling at about nine tenths of
the voice's own rate, with that rate measured by alignment on a few calibration replies.

### What is in a slow prompt

A slow prompt is slow mostly because it pauses. The generator shortens a quiet pause in a prompt to 0.4 s and leaves
the rest. What it then hears (pauses of 150 ms or more, `bind.json` of run `prosody_smoke_08`), next to how the same
voice speaks under the current handoff:

| Prompt | Pauses left in the prompt | Per second of prompt | Unmarked pauses per short reply, Tamil / Hindi | Places inside a fact with a pause, Tamil / Hindi |
|---|---|---:|---:|---:|
| `v3_gu_female_en` | 17 (5.4 s of 20 s) / 17 (5.2 s of 22 s) | 0.84 / 0.77 | 6.04 / 2.31 | 68/163 / 13/96 |
| `v3_gu_female_gu` | 12 (4.3 s of 20 s) / 12 (4.2 s of 21 s) | 0.61 / 0.56 | 3.38 / 1.14 | 37/132 / 8/80 |
| `v3_bn_male_bn` | 11 (3.6 s of 24 s) / 10 (3.6 s of 22 s) | 0.47 / 0.45 | 2.06 / 0.54 | 20/176 / 4/95 |
| `v3_gu_male_en` | 10 (2.2 s of 28 s) / 6 (1.3 s of 26 s) | 0.36 / 0.23 | 2.35 / 0.73 | 17/112 / 5/57 |
| FLEURS control | none / none | 0 / 0 | 0.05 / 0.24 | 0/174 / 1/76 |
| Part 2 speaker (a fast prompt) | 6 (1.8 s of 22 s) / 7 (2.2 s of 21 s) | 0.27 / 0.33 | 0.10 / 0.00 | 0/139 / 0/171 |

Among the slow prompts, the more a prompt pauses, the more its replies pause where nothing is written (rank
correlation 0.9 in each language over the first five rows). That is five prompts and not always the same replies, so
it is an observation. Two rows show what else matters. `v3_gu_male_en` is the other kind of slow voice: few pauses,
slow articulation (3.7 to 4.0 syllables a second). And the Part 2 speaker's prompt pauses as often as that one, yet
its replies have no spare time to pause in: the pauses of a prompt come out in the reply only when its seconds allow.

### The prompt itself: a fourth pilot

The matched experiment that observation asks for (README, "Fourth pilot"; declared before its audio): the same
prompt audio and transcript with every pause inside it cut to 0.10 s, on the same replies and seeds. Nothing else
changes; the speech samples are untouched. For the two `v3_gu_female_gu` prompts the cut shortens what the generator
hears by 3.2 and 3.0 s (19.5 to 16.4 s; 21.3 to 18.2 s) and brings the prompt's seconds per unit of weight to 0.84 and
0.86 of what they were. The FLEURS clips have nothing to cut, so for them the edit is no change at all.

Six arms, development replies of 5 to 25 s, three seeds:

| Slow voice, arm | Unmarked pauses per short reply | Places inside a fact with a pause | Marks with a pause | Facts heard (63 short + 45 longer) | Spelled codes exact, of 27 |
|---|---:|---:|---:|---:|---:|
| **Tamil** `v3_gu_female_gu`: current handoff | 3.38 | 37/132 | 0.96 | 62 + 40 | 24 |
| one call, tightened prompt | 1.38 | 15/157 | 0.50 | 56 + 39 | 18 |
| one call, prompt as served, the same seconds | 1.54 | 20/135 | 0.95 | 61 + 42 | 23 |
| phrase plan, prompt as served | 2.94 | 29/138 | 0.98 | 62 + 43 | 27 |
| phrase plan, tightened prompt | 0.97 | 13/170 | 1.00 | 61 + 44 | 24 |
| phrase plan, ceiling at 0.9 of the voice's own rate | 1.73 | 21/114 | 0.96 | 62 + 45 | 25 |
| **Hindi** `v3_gu_female_gu`: current handoff | 1.14 | 8/80 | 0.98 | 63 + 42 | 26 |
| one call, tightened prompt | 0.37 | 1/80 | 0.47 | 61 + 42 | 25 |
| one call, prompt as served, the same seconds | 0.63 | 2/81 | 0.90 | 63 + 43 | 25 |
| phrase plan with the floor, prompt as served | 0.90 | 4/103 | 0.98 | 63 + 44 | 26 |
| phrase plan with the floor, tightened prompt | 0.51 | 1/119 | 0.98 | 62 + 43 | 25 |
| phrase plan, ceiling at 0.9 of the voice's own rate | 0.65 | 5/100 | 1.00 | 62 + 43 | 26 |

- **Both written candidates pass.** The plan under the tightened prompt: unmarked pauses per reply −2.41 [−3.03,
  −1.81] in Tamil and −0.63 [−0.87, −0.38] in Hindi against the current handoff, fewer pauses inside facts, facts and
  codes within the margins set beforehand. The ceiling at 0.9 of the voice's own rate: −1.65 [−2.16, −1.14] and
  −0.49 [−0.78, −0.21], and it passes too, which the third pilot's fixed ceilings did not. Neither does harm in the
  controls. The tightened prompt has the larger fall and went on to the held-out test.
- **The tightened prompt needs the phrase plan.** In one call it stops pausing at commas (marks with a pause 0.50
  against 0.96 in Tamil, 0.47 against 0.98 in Hindi) and in Tamil it loses facts (56 of 63 against 62; 18 of 27 codes
  against 24). The prompt's pauses are also where the voice learns to pause at a comma.
- **Most of the fall is the seconds, not the prompt's sound.** Give the served prompt the tightened prompt's seconds
  in one call and the unmarked pauses fall from 3.38 to 1.54 and from 1.14 to 0.63, with the comma pauses and the
  facts kept. Against that, the tightened prompt itself removes 0.16 [−0.06, 0.40] and 0.27 [0.11, 0.43] more. That
  same-seconds call was a control here, not a candidate. On these replies it was the simplest thing that worked; on
  fresh ones it loses facts (below).
- **Inside the plan the edit does more**: against the same plan under the served prompt, −1.97 [−2.52, −1.46] and
  −0.40 [−0.65, −0.16] unmarked pauses per reply. In Tamil it costs three spelled codes (24 against 27 of 27), which
  leaves it level with the current handoff.
- **The plan's restarts are larger in this voice.** Tamil, against the one-call reply: the pitch before a comma is
  1.8 semitones lower [0.6, 3.2] and the next phrase starts 3.1 higher [1.5, 4.8] and 1.1 dB louder; the same under
  either prompt (within 0.4 semitones of each other).

### Fresh replies, held-out voices: the pauses go, and by the written rule it is not confirmed

The held-out test of the tightened prompt (README, `confirm_*_v3`; declared before its audio): a second set of fresh
replies (12 with facts, 4 without, 3 messages of 15–25 s per language, committed before the pilot's jobs were
submitted), three seeds, the three held-out slow voices. Judged: the plan under the tightened prompt against the
current handoff. Beside it, with no rule attached: the same plan under the served prompt, the ceiling at 0.9 of each
voice's own rate, and the pilot's same-seconds call (in a table of its own on the same replies and seeds; its
current-handoff clips repeat the main table's sample for sample).

Each cell: current handoff / phrase plan / **phrase plan, tightened prompt** / ceiling at 0.9 / same seconds in one call.

| Held-out voice | Unmarked pauses per short reply | Places inside a fact with a pause | Facts heard, short + longer | Spelled codes exact |
|---|---|---|---|---|
| Tamil `v3_gu_female_en` | 6.23 / 5.90 / **1.98** / 3.96 / 3.44 | 77/140 / 62/135 / **24/151** / 53/144 / 42/151 | 63+39 / 62+39 / **62+39** / 57+37 / 63+32 | 21 / 20 / **20** / 15 / 15 of 24 |
| Tamil `v3_bn_male_bn` | 2.02 / 2.19 / **1.02** / 1.65 / 0.96 | 20/164 / 29/157 / **14/137** / 22/148 / 7/145 | 62+36 / 63+38 / **60+39** / 59+36 / 59+38 | 16 / 19 / **17** / 13 / 14 |
| Tamil `v3_gu_male_en` | 2.56 / 1.75 / **1.42** / 1.69 / 1.90 | 20/91 / 11/79 / **11/84** / 16/78 / 13/90 | 55+38 / 58+39 / **60+37** / 55+39 / 59+38 | 20 / 18 / **17** / 15 / 18 |
| Hindi `v3_gu_female_en` | 2.60 / 2.29 / **0.73** / 1.52 / 0.98 | 22/119 / 19/120 / **7/97** / 11/123 / 5/100 | 63+51 / 63+51 / **63+51** / 62+50 / 60+42 | 30 / 30 / **30** / 29 / 23 of 30 |
| Hindi `v3_bn_male_bn` | 0.58 / 0.62 / **0.21** / 0.50 / 0.21 | 1/103 / 0/113 / **0/118** / 3/116 / 1/109 | 63+50 / 63+49 / **59+46** / 63+49 / 63+47 | 27 / 27 / **23** / 27 / 24 |
| Hindi `v3_gu_male_en` | 0.88 / 0.73 / **0.58** / 0.67 / 1.02 | 5/66 / 1/71 / **3/73** / 2/75 / 6/76 | 63+51 / 63+50 / **63+50** / 63+50 / 62+51 | 30 / 29 / **28** / 29 / 30 |

Facts are out of 63 short and 39 (Tamil) or 51 (Hindi) longer.

- **By the written rule the tightened prompt is not confirmed.** Its three criteria hold together in one of three
  voices in each language, where two were needed.
- **The pause criteria hold.** Unmarked pauses fall in five of the six voices: by 4.25 [3.19, 5.40], 1.00 [0.54,
  1.48] and 1.15 [0.60, 1.69] a reply in Tamil, by 1.88 [1.31, 2.44] and 0.38 [0.15, 0.63] in Hindi. The sixth is the
  slow-articulation voice in Hindi, where there was little to cut (0.29 [−0.04, 0.63]). No voice has a larger share
  of its in-fact places paused. Averaged over the three voices, unmarked pauses go from 3.6 to 1.5 a reply in Tamil
  and from 1.4 to 0.5 in Hindi; the plan alone leaves them at 3.3 and 1.2.
- **What fails is the first criterion.** As the rule was written: spelled codes in three voices, facts and codes in
  one. Part of that was the reading of the transcript and not the voice. The rule's reading missed letter names the
  recogniser writes together, more often in arms that speak with fewer gaps (the fifth stage, below). With those
  counted, the plan under the tightened prompt spells 54 of 72 Tamil codes against 57 under the current handoff (the
  rule saw 47 against 55) and 81 of 90 Hindi codes against 87. Tamil would then pass in two of three voices; Hindi
  still passes in one, so the verdict stands. What is really lost is narrow: a vehicle number with a doubled digit,
  `T N, two two, C K, four zero seven one` (exact in 11 of 12 clips under the current handoff over the four voices
  of the table, in 4 under the plan with either prompt), and in one Hindi voice some facts as well (`v3_bn_male_bn`:
  59 + 46 against 63 + 50). The code counts in the table above are the corrected ones.
- **The other two ways of taking the time away do no better.** The ceiling at 0.9 of the voice's own rate removes
  fewer pauses (to 2.4 and 0.9 on average) and loses facts and codes in Tamil (283 of 306 facts against 297 under
  the tightened prompt; 43 of 72 codes against 54). In Hindi it keeps more than the tightened prompt does (337 of 342
  facts against 332; 85 of 90 codes against 81) and removes about a third of the pauses where the tightened prompt
  removes about two thirds. It passed in the pilot and holds in one voice of six here. The same seconds in one call
  loses facts on the longer messages (32 of 39 and 42 of 51 in the two `v3_gu_female_en` voices); it also looked best
  in the pilot.
- **Speaker similarity does not move.** Part 2's own measure (ECAPA) puts every clip of every arm far above its 0.5
  bar. Against the served prompt the tightened-prompt arm is 0.013 lower in one voice and level or higher in the
  other five; against a reference without pauses it is higher in four (that voice: 0.832 against 0.808) and level in
  the two `v3_gu_male_en` voices. The difference follows the pauses in the reference, not the speaker.
- **A fast prompt gains nothing from the edit.** The Part 2 speaker's prompt has six or seven pauses too. Cutting
  them changes little either way: in Hindi 62 + 50 facts both ways and 28 against 26 codes, in Tamil 60 + 38 against
  58 + 39 facts and 19 against 19 codes. That voice had no unmarked pauses to lose.

So for a slow prompt the cause is now shown by a matched experiment, and the trade is measured, on replies and voices
nothing was tuned on. A ceiling on the length, or a shorter single call, takes the pauses away and loses facts and
codes. The plan under the tightened prompt removes the most pauses and loses the least: one kind of code. Why that
code, and whether it can be kept, is what the fifth stage looked at.

**The Part 2 speaker on the same fresh replies.** The table carried the current handoff and the plan for that voice
as well, so the first held-out result can be read a second time on replies it had not seen. Tamil: facts on the three
longer messages 39 of 39 against 30, dropped phrases 0 against 10, marks with a pause 0.95 against 0.63 (+0.29
[+0.17, +0.41]), codes 19 against 16 of 24, unmarked pauses unchanged (−0.02 [−0.12, +0.07]). Hindi: 50 of 51
against 37, dropped phrases 0 against 14, marks 1.00 against 0.54 (+0.46 [+0.26, +0.65]), codes 26 against 20 of
30. Speaker similarity to the enrollment alone, Part 2's own reference: 0.80 against 0.79 in Tamil and 0.78
against 0.77 in Hindi, the same as on the first held-out replies (0.80 / 0.79; 0.77 / 0.77).

## The listening pack

`eval/experiments/prosody_research/pack.py` builds a page per comparison: each reply twice, in a random order with
random sides, under a name that says nothing about what is compared. The listener writes the fact heard for each
version, then says which is more fluent and which pauses in better places, whether each stays one speaker, and
whether the item could be rated; the text appears only after that. The key that maps codes to arms is in a
`private/` folder beside the page. **No pack has a rating in it.** One seed per reply (repeat 0), nothing chosen by
ear. The audio is cloned voice (a team member's; for the slow-prompt packs a public-corpus studio artist's through the
Part 2 cascade) and stays out of git: `outputs/prosody_research/packs/`. Twenty-seven packs, and two sheets of another
kind: `codes_01` and `codes_02` (66 clips each), on which a person writes down the letters and digits of the code
heard, with nothing shown. They check the recogniser on spelled codes and need no native listener; they have no
entries either.

| Pack | Replies | Voice | Compares (private) | Items |
|---|---|---|---|---:|
| `ta_01` | held-out, Tamil-English | Part 2 speaker | current handoff against the phrase plan | 19 |
| `hi_01` | held-out, Hindi-English | Part 2 speaker | current handoff against the phrase plan with the floor | 18 |
| `ta_02` | held-out, Tamil-English | Part 2 speaker | phrase plan against phrase plan with the floor (the pace question) | 18 |
| `dev_ta_01`, `dev_hi_01`, `dev_ta_02` | development | Part 2 speaker | the same three comparisons | 24, 24, 23 |
| `dev_ta_03`, `dev_hi_03` | development, Tamil-English and Hindi-English | a slow development prompt | current handoff against the plan with the 4.0 ceiling (fewer pauses against a possible lost word) | 24, 23 |
| `ta_04`, `hi_04` | second held-out | Part 2 speaker | current handoff against the phrase plan (Tamil) and the phrase plan with the floor (Hindi): the first comparison again on fresh replies | 17, 18 |
| `ta_03`, `hi_03` | second held-out | a held-out slow prompt (`v3_gu_female_en`) | current handoff against the plan under the prompt with its pauses cut short (fewer gaps against a less exact code) | 19, 19 |
| `dev_ta_04`, `dev_hi_04` | development | a slow development prompt | the same comparison on the replies the fourth pilot used | 24, 24 |
| `ta_05`, `hi_05` | third held-out | Part 2 speaker | current handoff against one call with held silences | 19, 19 |
| `ta_06`, `hi_06` | third held-out | Part 2 speaker | the phrase plan against one call with held silences (in Hindi: the choice the sixth stage leaves) | 19, 19 |
| `ta_07`, `hi_07` | third held-out | a held-out slow prompt (`v3_gu_female_en`) | current handoff against the prompt with its pauses cut short and held silences, one call | 16, 16 |
| `hi_08` | third held-out, second look | Part 2 speaker | the phrase plan against one call with short held silences (the Hindi choice with the shorter pauses) | 19 |
| `hi_09`, `ta_08` | third held-out, second look | Part 2 speaker | one call with full holds against one call with short holds (how long a pause should be) | 19, 19 |
| `hi_10` | fourth held-out, unread | Part 2 speaker | the phrase plan against one call with short held silences (the Hindi choice on unread replies) | 26 |
| `dev_ta_05`, `dev_ta_06` | development | Part 2 speaker | one call with the push towards the text at 4.0 and towards the prompt at 1.0, against the current handoff and against the plan | 24, 24 |
| `dev_ta_07` | development | a slow development prompt | one call with no push towards the prompt against the current handoff | 21 |

`python -m eval.experiments.prosody_research.pack score <pack dir> answers1.json …` gives paired preferences per
question with an interval over replies.

## What this means for the two parts

Nothing below is switched on. These are the changes the measurements point to, in the order of their measured effect.

**Part 2 (the voice system).**

1. Speak a reply phrase by phrase at the source's marks, never cutting a fact, with the silence after each phrase
   fixed. `frontend.handoff.delivery.plan(h)` gives the phrases and `delivery.speak(...)` joins what the generator
   returns; the caller keeps its own model, prompt and settings.
2. Know which kind of prompt a voice has before choosing anything else. It takes no model: the prompt's seconds per
   unit of text weight (0.060 for the Part 2 speaker, 0.081 to 0.120 for the slow ones) and the pauses inside it
   (`acoustics.pause_stats`; 6 to 17 in these prompts). The team's own development prompts speak the same kind of
   text at 3.7 to 7.3 syllables a second, and at 3.1 once the slow ones' pauses are counted.
   - *A fast prompt*: the plan of point 1 as it is; a floor is safe (`plan(h, floor="p75")`: it only ever gives
     time). Cutting the prompt's pauses gains nothing there, and the keep rule for codes costs comma pauses for one
     code in 24.
   - *A slow prompt*: the plan of point 1 does not remove the gaps; facts move by a few either way, and a few
     doubled codes are lost when they are left in a phrase of their own. Nothing that removes the gaps is
     confirmed. What is measured on fresh replies in three held-out voices: the plan with the prompt's own pauses
     cut to 0.1 s (`acoustics.tighten`, experiment code) removes about three unwritten pauses in five and most of
     the pauses inside numbers, keeps the facts in five voices of six, and costs about one spelled code in sixteen,
     nearly all of it codes with a doubled pair. Keeping such a code in one call with its neighbours
     (`plan(h, keep_codes=True)`) brings it back and gives up the comma pause beside it; that combination is the best
     measured and is not confirmed. A ceiling on the length at a native rate, and a single call of the shorter
     length, cost more. A ceiling at 0.9 of the voice's own rate costs more in Tamil; in Hindi it keeps more facts
     and codes and removes only about a third of the pauses. Only use the tightened prompt together with the plan:
     in one call it stops pausing at commas and loses facts.
3. A reply that lost a fact is not rescued by another seed: the frame count is the same. If the verify step fires,
   change the plan (phrases, or more time), not only the seed. Counted in the sixth stage on 13 such clips, two
   tries each: a new seed heard every fact in 8 of 26 (the 16 missed facts came back in 20 of 32 chances and 19
   others were lost); generating only the phrase again inside the finished reply in 4 of 26 in the same frames and
   11 of 26 with room; the phrase plan in 13 of 13.
4. The generator itself warns about these prompts ("Reference audio is 23.6 s long (>20 s) … may cause … degraded
   voice cloning quality. We recommend trimming it to 3–10 s"). Not tested here. Its own prompt preprocessing already
   shortens a quiet pause to 0.4 s; what is left is what the replies copy.
5. For messages over 30 s the generator's own chunker cuts at any comma, including the one the reader writes inside a
   spaced number. The phrase plan never cuts there.
6. One call with held silences (sixth stage) is an option for a Hindi prompt like the Part 2 speaker's, not a
   default and not for Tamil. It gives a pause at every mark and at least the plan's facts in one call, with longer
   pauses (0.47 s with the short holds, 0.62 s with the full ones, against the plan's 0.34 s) and a later first
   audio on long messages. It is experiment code that runs the package's sampling loop itself
   (`eval/experiments/prosody_research/infill.py`); a hold must be made of a pause the model wrote under that prompt
   (eight short calibration clips), never of digital silence; and a new voice has to be checked first, because the
   FLEURS Hindi clip failed the criterion on unmarked pauses under it (+0.15 a reply [0.00, 0.31]). For a slow Hindi
   prompt the same holds under the tightened prompt cut the unmarked pauses by about three quarters in two of three
   held-out voices (2.46 to 0.58 and 0.42 to 0.10 a reply) with every fact and code heard, in one call; the plan
   under that prompt cut as many on those replies, heard one fact fewer in one of the two voices, and took two and
   a half times the generation time.

**Part 3 (the text).**

1. Write a glued ending onto its stem instead of leaving it as a word (`loanக்கு`, not `loan க்கு`): heard on the stem
   in 59 of 63 cases against 35 with the Part 2 voice. `Handoff.text("joined")` does it today, opt-in (WC-P1).
2. Keep an opening bracket when the closing one is kept, and give a line that ends without a full stop a sentence mark
   (WC-P2, WC-P3).
3. `9:00 மணிக்குள்` is read `ஒன்பது மணி மணிக்குள்` (WC-P4). A reading miss, outside this study's scope.

## What is not shown

- **No listening.** Not one figure here says a reply sounds more natural. Pauses at the marks, fewer pauses beside
  facts and more facts written down by a recogniser are what a better delivery would also show; they are not proof of
  it. The pack below exists so that listeners can decide.
- **The recogniser is not the official listener.** It repairs some words and misses some spellings; where it mattered
  the misses were read one by one. For spelled codes that reading found a fault in the study's own matcher late (the
  fifth stage); a second recogniser agrees with the corrected reading on 0.88 to 0.98 of codes, and nobody has yet
  filled in the sheets on which a person writes down the code heard.
- **Authored replies**, written by a model and not checked by a native speaker; 26 development, 21 held-out, 19
  second held-out and 19 code replies per language. Real agent replies may be shaped differently, and the code
  replies were built around one failure on purpose: they say nothing about how often it happens.
- **Few voices**: one team speaker (no consent form was seen by this study, so that audio stays private and
  development-only), the Part 3 benchmark's two reference clips, and three studio artists of a public corpus through
  the Part 2 prompt cascade (four prompts). Every statement about slow prompts rests on those three artists. No
  official test voice and none of the 600 sealed test spans were used.
- **The prompt edit was tried at one setting** (pauses cut to 0.10 s). A milder cut, or one that leaves the prompt's
  comma pauses, was not tried.
- **Speaker similarity is one embedding model's cosine** (Part 2's ECAPA). It moved by less than its own sensitivity
  to the pauses in the reference clip; it cannot say that a listener hears the same person.
- **One aligner.** Its admission test failed as first written and was amended before any arm was compared; a second,
  independent aligner has not been run. In long messages about half the boundaries could be placed.
- **One generator version** (OmniVoice 0.2.1). The length rule is the package's; another release may differ. Its
  settings were varied in one pilot only (the seventh stage: 16 to 64 steps, guidance 1 to 4, one other schedule and
  one other order of writing, one at a time and one pair); every other clip has the defaults.
- **No learned component.** The one tried (a pause predictor on native read speech) did not beat "pause at the comma"
  and is not used. The plan is rules over the sidecar plus four numbers measured on native speech, and should be
  described that way.
- **Held silences in one call passed for one prompt.** The Part 2 speaker's Hindi prompt, on development replies
  and on one set of fresh ones. In the FLEURS Hindi clip the same arm failed on unmarked pauses, and in Tamil it failed
  in both voices. For slow prompts it was tried together with the tightened prompt only, in three studio voices a
  language. It is not a property of the method that it works; it has to be checked for a voice.
- **Held silences reach into the generator.** The plan only calls the package; this path runs the package's
  sampling loop from a grid the study fills first (`infill.py`, experiment code, checked token for token against
  the package in every job). Another release of the package may not allow it, and replies over 30 s, which the
  package cuts into pieces, were not tried.
- **Longer pauses are a listening question.** One call with held silences pauses longer at a mark than the plan
  does and makes a reply longer. Whether that reads as careful or as slow nobody has heard.
- **The short holds were not tested on unread replies.** They were fixed in the pilot and passed there in Hindi,
  but their run on the fresh replies came after those replies had been read once with the full holds. It is a
  second look, and is reported as one.

## The fifth stage: where spelled codes are lost

After the held-out test, spelled codes looked like the one thread through every failure that was left: the Part 2
voice's remaining misses, the slow prompts' failed rule, the plan's known weak spot. This stage checked that before
building on it (README, "Fifth stage"). It found three things.

### 1. Part of the lost codes was the reading, not the voice

The study's own spelled-code reading (not the benchmark judge) wanted each letter or digit name as a word of its own.
In Tamil the recogniser often writes letter names together, `டிஎன்` for *T N*, and those letters were counted as
missing: 295 of 3,737 Tamil codes over all runs, 6 of 3,494 Hindi ones, more often in arms that speak with fewer gaps.
The reading now takes a token that is nothing but names as those names. **Every "facts heard" figure is the benchmark
judge's, which reads the digits, and none of them changed.** Code counts in this note are the corrected ones; the
figures as first computed are in the logbook.

| Rule that counted codes | As it was written | With names written together counted |
|---|---|---|
| Third pilot, ceilings | none chosen | none chosen |
| Fourth pilot | both candidates qualify | the same |
| Held-out test of the tightened prompt | Tamil 1 of 3, Hindi 1 of 3 voices: not confirmed | Tamil 2 of 3, Hindi 1 of 3: not confirmed |
| Tightening the Part 2 speaker's prompt | harm in Tamil (17 against 19 codes) | no harm (19 against 19) |

A second recogniser, Whisper large-v3 as Part 2 runs it, read 1,290 codes of eight runs as well. The two agree on
0.98 of the Hindi codes and 0.88 of the Tamil ones (0.94 without one code: its letter H is written "eight" by
Indic-Transcribe in 50 of 63 clips and heard as H by Whisper in 57). Two recognisers agreeing is still not a person
hearing it: two sheets for a person to write down the code heard are built, with no entries (`codes_01`, `codes_02`).

### 2. Where codes are really lost

From the 7,231 codes in the clips already made (`code_time.py`; no new audio; exploratory):

- **Time matters when it is taken away.** Within one kind of voice, a code to which the length rule gives more
  seconds per symbol is exact more often: for the slow prompts 0.79 under 0.25 s a symbol and 0.99 from 0.50 s in
  Hindi, 0.80 and 0.99 in Tamil. That is why the ceilings and the shorter single call lost codes.
- **For the Part 2 speaker the plan already helps codes**: 0.96 exact against 0.89 in one call in Tamil, 0.97 against
  0.86 in Hindi, over all runs. More time inside a plan phrase adds nothing that can be measured.
- **One shape of code is lost in a phrase of its own.** The vehicle number of the second held-out set in the three
  slow Tamil voices: exact in 23 of 27 clips in one call and in 4 of 27 as a plan phrase, at the same seconds per
  symbol and under either prompt. The second recogniser says the same (21 and 1). What goes is the doubled digit:
  `T N, C K, four zero seven one`.

### 3. The code test

So the test (README, "Step 3"; rules written before its audio) was of a cut rule first and of time second, on 19
code replies per language written for it: eight where a code with a doubled symbol would stand in a phrase of its
own, four twins with one digit changed so that nothing is doubled, four with the doubled code inside a long phrase,
three messages of 15–25 s. Five voices, three seeds. **The keep rule**: no cut that would leave a doubled code in a
phrase that is mostly that code (`plan(h, keep_codes=True)`, off by default). **The time floor**, under the tightened
slow prompt: a phrase that holds a code gets no fewer seconds than the served prompt would give it.

| Codes that would stand alone, exact | Tamil | Hindi |
|---|---:|---:|
| Five voices: current handoff / phrase plan / plan with the keep rule | 105 / 95 / 107 of 120 | 117 / 115 / 118 of 120 |
| Part 2 speaker alone | 17 / 17 / 18 of 24 | 22 / 22 / 23 of 24 |
| Slow voices, tightened prompt: plan / keep rule / time floor (current handoff 64 and 71) | 55 / 65 / 66 of 72 | 65 / 70 / 66 of 72 |

- **By its written rule the keep rule is not carried.** In Tamil its gain over the plan is +0.10 of those codes a
  reply [−0.03, +0.26], an interval that reaches below zero, and one voice hears fewer facts on the longer messages.
  In Hindi it passes, on three codes in 120.
- **The loss is narrower than the mining suggested.** It sits in two of the eight codes
  (`K A, zero five, M M, two two eight one`; `Z X, one one eight eight, zero four`): in Tamil 10 of 30 exact under
  the plan, 21 under the current handoff, 23 with the keep rule. The other six are exact in 85 of 90 under the plan.
  A doubled digit alone is not the problem, and what marks the fragile ones is not pinned down: both have two
  doubled pairs, but so has a third code that is kept (`C R, seven seven zero zero, three one`).
- **For the Part 2 speaker the keep rule is a bad trade.** One more code in 24, and where it joins two phrases the
  comma pause is gone: marks followed by a pause fall from 1.00 to 0.62 in Tamil and from 1.00 to 0.50 in Hindi.
- **Under the tightened slow prompt both fixes bring the codes back.** The tightened plan loses them (−0.13 of those
  codes a reply [−0.22, −0.04] in Tamil, −0.08 [−0.14, −0.04] in Hindi, against the current handoff). The keep rule
  restores them in both languages (+0.14 [+0.07, +0.22]; +0.07 [0.00, +0.13]), keeps the fall in unmarked pauses,
  and loses the comma pause where it joins. The time floor restores them in Tamil (+0.15 [+0.08, +0.22]) and not in
  Hindi (+0.01), keeps the comma pauses, and gives back about half of the unmarked pauses in the voices that had
  them to lose.
- **Neither holds for slow prompts by the rule** (two of three voices in each language): the keep rule holds in one
  Tamil voice and two Hindi ones, the time floor in one of each. The keep rule misses a second Tamil voice by one
  pause inside a fact (2 of 195 places against 1 of 209), and no arm can pass in the slow-articulation voice, which
  had no pauses to lose.

### What it comes to

- **The Part 2 speaker's plan should stay as it is.** Under it codes are exact in 0.96 to 0.97 of clips over all
  runs; on these code replies in 57 of 75 (Tamil) and 69 of 75 (Hindi), against 52 and 63 in one call.
- **A few codes are fragile, not codes in general.** Three of the ten or so doubled codes seen lose a repeat when
  they are left alone in a short phrase or squeezed for time, each of them letters and digits in several groups
  (`T N, two two, C K, …`). The rest survive every arm. A reading that avoids the repeat (`double two`) would take
  the case away; that is a Part 3 reading choice, outside this study's remit.
- **For slow prompts the best measured combination is the tightened prompt with the keep rule**: unmarked pauses down
  as under the tightened prompt, codes level with the current handoff. It is not confirmed.

## The sixth stage: timing written into the generator's own grid

Everything up to here steers the generator from outside: through the text, one length for the call, or the prompt.
The findings say the fault is in how one call divides its length, and that what the phrase plan costs comes from its
separate calls. This stage asked whether the phrases and their silences can be given to the generator *inside one
call* (README, "Sixth stage"; every rule written before its audio).

### 1. What the generator allows, and what a held silence must be made of

OmniVoice fills a grid of audio tokens, eight to a frame and 25 frames a second, in 32 steps. At each step it writes
the cells it is surest of, and it never writes a cell that already holds a token. The package always starts from an
empty grid. The study's loop (`infill.fill`) is the package's own for one reply with two changes: the grid may
start partly filled, and the cells written at each step are counted over those still empty. With nothing filled it
returns the package's tokens exactly; every job checks that before it generates.

So a reply can be laid out before it is generated: each phrase's frames in order, and between two phrases a few
frames that already hold silence. Call that a **held silence**. Three uses of the one loop were tried:

| Name | Calls | The grid at the start |
|---|---|---|
| Held silences | one, with the whole reply's text | each phrase's frames, empty; between two phrases 8 frames (after a comma-class mark) or 13 (after a sentence mark), already silent |
| Left context | one per phrase | everything generated so far, filled; the new phrase's frames, empty |
| Repair | one | a finished reply's grid with one phrase's frames emptied |

Two mechanics runs came first (48 and 96 clips), and they settled what a held silence has to be:

- **Digital silence does not work.** The codec writes digital silence as four near-identical frames, and the model
  never writes those itself (none of the 238 silent frames in the current handoff's clips). Put into the grid, they
  spread: the model goes on writing silence around them, 147 silent frames a clip in Tamil against 22, and whole
  phrases are not spoken (4 of 10 in Tamil, 1 of 5 facts heard). Barring that silence code everywhere else cuts
  the spread (71 silent frames a clip) and does not end it: a phrase is still left unspoken in each language.
- **A pause the model itself wrote does.** A few frames from the inside of a pause in a clip the same prompt has
  just generated (six or seven for the Part 2 speaker's prompts; for one tightened slow prompt, whose clips have no
  pause inside them, the silence at a clip's end), repeated to the length wanted. Under such holds the model writes
  12 (Tamil) and 20 (Hindi) silent frames a clip of its own, against 34 and 16 in the same grid left empty. With
  each phrase given the frames the length rule gives it, no arm with such holds left a phrase unspoken in any clip
  of the pilots or of the held-out tests. Every result below uses these.
- **The grid does not decide where the words go.** The model may finish a phrase before its frames run out and go
  straight on; the held silence then stands a few words late. For the Part 2 speaker in Hindi that did not happen
  (252 of 252 held silences on their mark over the pilot and the held-out test); in Tamil about one in twenty is off
  its mark (12 of 233).

By Part 2's speaker-similarity measure the holds change nothing for the Part 2 speaker. Against the enrollment, with
them and without: 0.793 and 0.795 in Tamil and 0.773 and 0.774 in Hindi on the pilot's clips; 0.800 and 0.801, and
0.768 and 0.768, on the fresh replies. No clip is under 0.5.

### 2. One call with held silences, Part 2 speaker

**Pilot, development replies, three seeds: negative by its rule.** The rule asked for an arm that keeps what the
plan gains in both languages and does no harm in both controls. None did, and nothing was carried as a replacement
for the plan.

| Part 2 speaker, development replies | Tamil: current handoff | held silences | plan | Hindi: current handoff | held silences | plan |
|---|---:|---:|---:|---:|---:|---:|
| Facts heard, single replies (of 63) | 57 | 57 | 61 | 60 | 63 | 62 |
| Facts heard, 15–25 s messages (of 45) | 35 | 41 | 45 | 42 | 45 | 45 |
| Codes exact (of 27) | 25 | 24 | 27 | 24 | 27 | 27 |
| Marks followed by a pause | 0.49 | 0.98 | 0.95 | 0.53 | 1.00 | 0.95 |
| Seconds to generate a 15–25 s message | 1.73 | 1.77 | 5.26 | 1.38 | 1.49 | 5.13 |

Three things the pilot showed beside its rule:

- **The holds do something the frames alone do not.** The same grid with nothing held hears exactly what the current
  handoff hears in Tamil (57 and 35) and pauses at 0.67 of the marks. With the holds: 0.98 of the marks and six of
  the plan's ten facts back on the longer messages.
- **One call restarts less than the plan.** The rise in pitch after a comma is 0.65 semitones smaller than under the
  plan in Tamil [0.16, 1.12] and 0.23 smaller in Hindi [0.01, 0.45].
- **A hold does not take other pauses away.** In the FLEURS control, which has frames to spare, one call with holds
  pauses at the marks and keeps the pauses it makes elsewhere.

**A different question, on fresh replies.** Held silences cost what the current handoff costs. So the held-out test
asked whether they are worth having in place of *that*, by six criteria written before the audio: four the plan
itself had to pass against the current handoff, more marks with a pause, and every phrase spoken. 19 fresh replies,
three seeds.

| Part 2 speaker, fresh replies | Tamil: current handoff | held silences | plan | Hindi: current handoff | held silences | plan |
|---|---:|---:|---:|---:|---:|---:|
| Facts heard, single replies (of 60) | 53 | 56 | 58 | 58 | 60 | 56 |
| Facts heard, 15–25 s messages (of 33 and 39) | 24 | 30 | 31 | 32 | 39 | 39 |
| Codes exact (of 9) | 7 | 8 | 6 | 8 | 9 | 9 |
| Marks followed by a pause | 0.49 | 0.99 | 1.00 | 0.45 | 1.00 | 1.00 |
| Unmarked pauses per single reply | 0.21 | 0.56 | 0.21 | 0.00 | 0.00 | 0.04 |
| Places inside a fact with a pause, single replies | 0/61 | 3/75 | 1/86 | 0/85 | 0/69 | 0/75 |
| Unmarked pauses in the nine 15–25 s messages | 7 | 12 | 3 | 1 | 3 | 1 |
| Silence at a mark, median, single replies (s) | 0.14 | 0.40 | 0.31 | 0.12 | 0.62 | 0.34 |
| Seconds of a single reply, against the current handoff | | +1.0 | −0.1 | | +1.6 | +0.8 |
| Seconds to generate a single reply / a 15–25 s message | 1.15 / 1.70 | 1.18 / 1.81 | 2.67 / 6.00 | 1.01 / 1.48 | 1.06 / 1.66 | 2.72 / 6.93 |
| Seconds to the first audio, 15–25 s message | 1.70 | 1.81 | 1.01 | 1.48 | 1.66 | 0.93 |

- **Hindi: all six criteria hold.** Every fact and code heard, a pause at every mark (+0.56 of the marks [0.43,
  0.70] against the current handoff), no unmarked pause on the single replies the criteria are written on, and all
  147 held silences on their mark. On the nine 15–25 s messages it has three unmarked pauses, one of them inside a
  fact, where the current handoff and the plan have one each. Against the plan
  it hears at least as much (on these single replies the plan hears 56 of 60, two fewer than the current handoff),
  restarts no more in pitch (−0.21 st [−0.44, +0.04]) and generates a 15–25 s message in a quarter of the time.
- **Tamil: it does not hold.** It hears more facts than the current handoff, and adds unmarked pauses (+0.35 a
  reply [0.15, 0.58]) and three pauses inside a fact (+0.11 [0.04, 0.22]). The plan still hears more.
- **What it costs in both languages.** The pauses are longer than what was held and than the plan's, and a reply is
  1.0 s (Tamil) and 1.6 s (Hindi) longer than in the current handoff. And one call is ready only when all of it is:
  for a 15–25 s message the plan's first phrase can play after 0.9 to 1.0 s, the one call after 1.7 to 1.8 s.
- **It is one prompt.** In the FLEURS control the same arm fails the criterion on unmarked pauses in both languages
  (+0.19 a reply [0.04, 0.38] in Tamil, +0.15 [0.00, 0.31] in Hindi) with every fact heard.

**Where the extra Tamil pauses are** (`grid_pauses.py`; looked at after the test, exploratory). Of the 27 unmarked
pauses in the 48 Tamil clips, 15 come directly after the first word of a phrase that follows a held silence, most of
them where the language changes after that word: `seat | ஜன்னல்` five times, `validity | நீண்ட` three. The current
handoff has 2 there and the plan 1. The FLEURS Tamil voice does the same (8 of its 9, and none without the holds);
neither Hindi voice does. The holds themselves are in place (127 of 130 on their mark), and room alone does not
explain it: the Hindi grid gives its phrases 18% more frames than one call takes and adds no pause, the Tamil grid
5%. On the development replies it was rare (2 of 12), which is why the pilot did not show it.

**A second look at the same replies.** This is not a held-out test: the replies had been read once. Its two arms
were fixed in the pilot. The test left two things open: how long a held silence has to be, and whether the Tamil
pauses come with the holds or with the grid's frames. So the same replies and seeds were generated again with
*short holds* (3 frames after a comma-class mark and 8 after a sentence mark, the shortest the path allows) and with
*nothing held* (the same frames, all empty). The three arms of the first reading came out as the same clips.

| Part 2 speaker, fresh replies | Tamil: nothing held | full holds | short holds | Hindi: nothing held | full holds | short holds |
|---|---:|---:|---:|---:|---:|---:|
| Facts heard, single replies (of 60) | 55 | 56 | 53 | 60 | 60 | 60 |
| Facts heard, 15–25 s messages (of 33 and 39) | 27 | 30 | 32 | 38 | 39 | 39 |
| Codes exact (of 9) | 9 | 8 | 7 | 9 | 9 | 9 |
| Marks followed by a pause | 0.62 | 0.99 | 1.00 | 0.83 | 1.00 | 1.00 |
| Unmarked pauses per single reply | 0.54 | 0.56 | 0.29 | 0.12 | 0.00 | 0.00 |
| Unmarked pauses in the nine 15–25 s messages | 6 | 12 | 6 | 11 | 3 | 0 |
| Silence at a mark, median, single replies (s) | 0.19 | 0.40 | 0.38 | 0.35 | 0.62 | 0.47 |
| Seconds of a single reply, against the current handoff | +0.8 | +1.0 | +0.6 | +1.5 | +1.6 | +1.3 |

- **Hindi: the short holds pass the same six criteria.** They have the facts, codes and marks of the full holds,
  pauses 0.16 s shorter [0.12, 0.20], no unmarked pause on the long messages either, and a rise in pitch after a
  comma 0.36 semitones smaller than under the plan [0.01, 0.70]. Against the plan the pause at a mark is still
  0.13 s longer [0.11, 0.15] and a reply half a second longer.
- **Tamil: the short holds halve the extra pauses and still fail.** Unmarked pauses are +0.08 a reply against the
  current handoff [−0.06, +0.25], where the full holds had +0.35; the criterion asks for an upper end of +0.15.
  They hear the current handoff's 53 facts on single replies and 32 of 33 on the longer messages.
- **Where the Tamil pauses come from.** With nothing held, the grid's frames alone bring as many unmarked pauses as
  with the full holds (26 against 27 in 48 clips; the current handoff 10). The holds change where they are: 15 of
  27 stand after the first word of the phrase that follows, against 7 of 26 with nothing held. In the FLEURS Tamil
  voice it is the other way round: almost none with nothing held (1) and 9 with the full holds. Two Tamil voices
  give two answers.
- **In Hindi the frames bring pauses and the holds take them away**: 0.12 unmarked pauses a single reply and 11 on
  the nine long messages with nothing held; with holds none, and 3 (full) or 0 (short) on the messages.

### 3. Three refinements that did not hold

- **Dividing the grid by what the words are.** The length rule gives a spelled symbol less than half the time of a
  Tamil syllable, though it takes half again as long (0.215 s against 0.137 s, fitted on 135 clips already made).
  Dividing a reply's frames by such class seconds took held silences out of facts (5 to 1 in Tamil) and starved
  what the fit never weighed: a one-word greeting got 14 or 15 frames where the rule gives 31 or 32 and was left
  silent in four clips. Not carried.
- **Left context**: one call per phrase, with everything said so far held in the grid. With no hold of its own it
  hears nearly what the plan hears (Tamil 60 and 43 against 61 and 45; Hindi 63 and 44 against 62 and 45) and, in
  Tamil, restarts 0.57 semitones less after a comma [0.09, 1.09]. It costs more than the plan (7.3 s against 5.3 s
  to generate a 15–25 s message) and failed its rule: two facts short on the longer Tamil messages, a phrase left
  silent in one Hindi clip of 54, no gain in pitch in Hindi. With short holds the gain in pitch is not shown in
  Tamil either. Not carried.
- **Repair**: when a finished one-call reply has lost a fact, empty the frames of that phrase and generate them
  again, everything else held. With an oracle to say which clip needs it (13 clips of 6 replies, two tries each),
  every fact was heard in 4 of 26 tries in the same frames, 11 of 26 with room (the reply then gets longer), and 8
  of 26 for a new seed of the whole reply. Repair with room against the new seed: +0.07 [−0.22, +0.36] over the six
  replies, so the rule does not hold. The plan's clip of the same reply and seed heard every fact in all 13. The
  count behind an earlier statement: with a new seed the 16 missed facts came back in 20 of 32 chances, and 19 facts
  that had been heard were lost.

### 4. Slow prompts: the tightened prompt gets its comma pauses back

The fourth pilot left slow prompts with a trade. The prompt with its own pauses cut short removes the unmarked
pauses, but in one call it also stops pausing at commas and loses facts, so it had to be used with the phrase plan,
and the plan loses a few doubled codes. Held silences give one call its comma pauses back without the plan.

**Pilot, slow development prompt, 21 single replies:** all five criteria written beforehand hold in both languages.
Unmarked pauses 3.38 to 1.40 a reply in Tamil and 1.14 to 0.46 in Hindi, every fact and all 15 codes heard, marks
with a pause 0.95 and 1.00 where the tightened prompt alone had 0.50 and 0.47. With the prompt as served the holds
leave the unmarked pauses, the facts and the codes as they were and make a reply 0.4 to 0.5 s longer: it is the
prompt that takes the pauses away and the holds that keep the commas.

**Held-out test, 16 fresh single replies, three held-out slow voices per language** (the bar of the earlier tests:
the criteria in two of three voices):

| Held-out voice | Unmarked pauses per reply, current handoff → tightened prompt with held silences | Facts and codes, against the current handoff | All five criteria |
|---|---|---|---|
| Hindi `v3_gu_female_en` | 2.46 → 0.58 | 60 against 60 of 60; 6 against 6 | hold |
| Hindi `v3_bn_male_bn` | 0.42 → 0.10 | 60 against 59; 6 against 6 | hold |
| Hindi `v3_gu_male_en` | 0.77 → 0.75 | 60 against 60; 6 against 6 | no: no fewer pauses |
| Tamil `v3_gu_female_en` | 6.83 → 3.12 | 60 against 59; 6 against 5 | hold |
| Tamil `v3_bn_male_bn` | 1.98 → 1.71 | 57 against 58; 5 against 6 | no: the fall is inside its interval |
| Tamil `v3_gu_male_en` | 2.52 → 1.60 | 56 against 59; 6 against 5 | no: three facts fewer, and no more comma pauses than the tightened prompt alone |

- **Hindi: holds, two voices of three.** The third is the slow-articulation voice, with little pause in its prompt
  to cut: its unmarked pauses stay.
- **Tamil: does not hold, one voice of three.** It works in the voice that pauses most.
- **Against the plan under the same prompt** (the best measured before): the same voices would pass. The one call
  takes 1.0 to 1.5 s to generate a reply against 2.7 to 3.2 s and keeps a code the plan loses in all three seeds in
  the Tamil slow-articulation voice (`R F, six zero, two one four five`: 6 of 6 codes exact against 3 of 6). It
  hears three facts fewer in one Tamil voice (57 against 60) and leaves more unmarked pauses in two of the six
  voices (intervals clear of zero). A reply is 0.5 to 0.8 s longer in all six; the silence at a mark is 0.2 to
  0.3 s longer in the four voices that pause and no longer in the two slow-articulation ones.
- **Speaker similarity moves a little where it holds.** By Part 2's measure the two Hindi voices in which the
  criteria hold sit 0.03 lower against their served prompt than in the current handoff (0.856 against 0.886 and
  0.812 against 0.839, intervals clear of zero); the plan under the same prompt does not move. No clip is under
  Part 2's 0.5.

### What it comes to

- **The generator can be given its pauses inside one call.** A silence the model wrote itself, put into the grid
  before it generates, is kept, and the model speaks around it. It costs one call and changes nothing in the model.
- **It replaces nothing by itself.** As a replacement for the phrase plan it failed its pilot. Where it passed a
  test written beforehand it passed one voice at a time: the Part 2 speaker's Hindi prompt against the current
  handoff, and two of three slow Hindi voices together with the tightened prompt.
- **Tamil stays with the phrase plan.** In one call Tamil loses facts the plan keeps, and with held silences it
  pauses where nothing is written. Shorter holds halve that and still fail; dividing the grid differently, left
  context and repair did not close it.
- **For the Part 2 speaker in Hindi there is now a choice**, and it is a listening choice. Of the two one-call
  arms the short holds are no worse on any row and nearer the plan on the pauses; they were read on replies that
  had been read once.

  | Fresh replies, Hindi, Part 2 speaker | Phrase plan | One call, full holds | One call, short holds (second look) |
  |---|---|---|---|
  | Facts heard, single replies / 15–25 s messages | 56 of 60 / 39 of 39 | 60 of 60 / 39 of 39 | 60 of 60 / 39 of 39 |
  | Marks followed by a pause | 1.00 | 1.00 | 1.00 |
  | Unmarked pauses per reply, single replies / 15–25 s messages | 0.04 / 0.11 | 0.00 / 0.33 | 0.00 / 0.00 |
  | Silence at a mark, median, single replies / 15–25 s messages | 0.34 s / 0.36 s | 0.62 s / 0.76 s | 0.47 s / 0.56 s |
  | Seconds of a single reply | 7.0 | 7.9 | 7.5 |
  | Generation of a 15–25 s message; until its first audio (second-look run) | 6.4 s; 0.9 s | 1.7 s; 1.7 s | 1.6 s; 1.6 s |
  | Rise in pitch after a comma, against the plan | | 0.21 st smaller [−0.04, 0.44] | 0.36 st smaller [0.01, 0.70] |
  | What it needs | calls to the package | the package's sampling loop, started from a prepared grid | the same |

- **A lost fact is not mended in place.** Generating one phrase again inside a finished reply is not shown to be
  better than a new seed by the rule written for it; the phrase plan heard every fact in all 13 such clips.

## The seventh stage: the generator's own settings, and the short held silences on unread replies

Every clip up to here was generated with the generator's defaults. This stage checked what had only been assumed,
that the losses are not the sampler's, and then put the sixth stage's best one-call arm to a test on replies nobody
had read (README, "Seventh stage"; every rule written before its audio).

### 1. The sampler is not where the losses are

What can be set (read in the package's code):

- **Steps and schedule.** 32 steps, and a schedule that writes little early: 9% of the audio tokens after half the
  steps, 23% after three quarters. Half of all tokens are written in the last three steps and a quarter in the last
  one, where no later step can look at them.
- **Guidance**, 2.0. It compares what the model predicts with the text and the prompt against what it predicts with
  neither, and pushes towards the former. So it pushes towards the text and towards the prompt at once.
- **Order of writing.** Which cells a step writes is their confidence plus a good deal of random noise.

**Pilot, development replies, three seeds, the current handoff text in one call.** Eight settings in the Part 2
speaker's voice against the defaults and the phrase plan; three in the slow development prompt. The rule asked a
setting to hear what the plan hears without new pauses and without moving Part 2's speaker measure; for the slow
prompt, to pause less where nothing is written. **No setting passed, in either language or kind of voice.**

| Part 2 speaker, development replies | Tamil: facts, single replies (of 63) | 15–25 s messages (of 45) | Hindi: single replies (of 63) | 15–25 s messages (of 45) |
|---|---:|---:|---:|---:|
| Defaults (32 steps, guidance 2.0) | 57 | 35 | 60 | 42 |
| Phrase plan | 61 | 45 | 62 | 45 |
| Guidance 1.0 / 3.0 / 4.0 | 55 / 60 / 58 | 35 / 35 / 35 | 59 / 63 / 62 | 40 / 41 / 42 |
| 16 steps / 64 steps | 56 / 59 | 30 / 32 | 59 / 63 | 38 / 41 |
| A less back-loaded schedule (shift 0.3) | 55 | 32 | 56 | 36 |
| A less random order of writing | 58 | 36 | 59 | 39 |
| Guidance 3.0 with 64 steps | 57 | 36 | 62 | 42 |

- **Nothing moves the longer messages.** Tamil hears 35 of 45 facts at every guidance from 1 to 4, where the plan
  hears 45.
- **Single replies go up a little with guidance**, inside the noise: the paired gain at guidance 3.0 is +0.02 of a
  reply's facts [−0.02, +0.07] in Tamil and +0.03 [−0.01, +0.09] in Hindi.
- **Writing the tokens earlier loses, and more steps do not help.** The less back-loaded schedule drops 15 phrases
  in Tamil and hears 56 and 36 in Hindi; 16 steps hear 30 and 38 on the longer messages; 64 steps hear what 32 do.
  That half the tokens are written in the last three steps is not what loses the facts.
- **The commas stay as they are** under every setting (a pause after 0.36 to 0.55 of the marks, against 0.49 and
  0.53).
- **A slow prompt's pauses do not answer to guidance.** Unmarked pauses a reply at guidance 1, 2 and 3: 3.37, 3.38
  and 3.41 in Tamil, 1.27, 1.14 and 1.14 in Hindi.
- **Part 2's speaker measure holds** under every setting; 16 steps move it most (0.02).

So the defaults are as good as any setting tried, and both losses this study is about lie somewhere the sampler's
settings do not reach.

### 2. Set apart, the push towards the text and the push towards the prompt act in opposite directions

The package's guidance is one number for two pushes. The study's loop can set them apart: one more pass of the model
at each step sees the reply's text without the prompt, and the score becomes the package's own when both pushes are
2.0. Two mechanics checks came first. On the Tamil reply the path is the package's generation cell for cell. On the
Hindi reply it is not quite: a batch of three passes rounds differently from a batch of two in half precision, and
this sampler turns a rounding into another clip, as a new seed would. So every comparison below has a control:
both pushes at 2.0 through the same path. It changes nothing that can be measured (57 and 33 facts against 57 and
35; 3.37 unmarked pauses against 3.38).

**Tamil, development replies, three seeds (step 2):**

| One call, the current handoff text | Part 2 speaker: facts, single (of 63) | 15–25 s (of 45) | Dropped phrases | Similarity to the enrollment (clips under 0.5) | Slow prompt: unmarked pauses per reply | Similarity to the served prompt |
|---|---:|---:|---:|---|---:|---:|
| Package's guidance (both pushes 2.0) | 57 | 35 | 7 | 0.795 (0 of 72) | 3.38 | 0.813 |
| Text 4.0, prompt 2.0 | 61 | 44 | 0 | 0.786 (0) | | |
| Text 4.0, prompt 1.0 | 62 | 44 | 0 | **0.533 (41)** | 2.98 | 0.686 |
| Text 2.0, prompt 4.0 | 50 | 27 | 15 | 0.774 (0) | | |
| Text 2.0, prompt 0 | | | | | 2.46 | **0.638** |
| The phrase plan (several calls) | 61 | 45 | 0 | 0.798 (0) | | |

- **A stronger push towards the text gives one call the plan's facts** for the Part 2 speaker: 61 of 63 and 44 of
  45, where the package's own call hears 57 and 35, with no phrase dropped, and the voice unchanged when the push
  towards the prompt stays at 2.0 (0.786 against 0.795). That setting passes every criterion written for it and goes
  to the held-out round.
- **A weaker push towards the prompt loses the speaker.** At 1.0 the clips sound like the speaker in name only by
  Part 2's measure: 0.53, with 41 of 72 clips under the 0.5 its verify step uses. With no push towards the prompt a
  slow prompt pauses less where nothing is written (3.38 to 2.46 a reply), but by losing the voice (0.81 to 0.64).
  Facts, pauses and transcripts did not show this; only the speaker measure did.
- **A stronger push towards the prompt takes the facts away** (50 and 27, 15 dropped phrases). Under the package's
  one number the two pull against each other, which is why guidance looked flat.
- **It does not give the commas**: one call still pauses after about half the marks.
- **It costs a third pass**: a single reply takes 1.50 s to generate against 1.09 s, under the plan's 2.06 s.
- The eighth stage tests whether the push towards the text can be raised and the push towards the prompt lowered on
  the codebook layers that carry timing alone, keeping the voice on the others.

### 3. Short held silences on replies nobody had read: Hindi holds

The sixth stage's best one-call arm for Hindi, held silences of 3 and 8 frames, was tested on a fourth set of fresh
replies, written while the sampler pilot ran and read here for the first time. **All six criteria written for it
hold.**

| Hindi, Part 2 speaker, unread replies | Current handoff | Phrase plan | One call, short held silences |
|---|---:|---:|---:|
| Facts heard, single replies (of 84) | 79 | 83 | 84 |
| Facts heard, 15–25 s messages (of 48) | 40 | 48 | 46 |
| Codes exact (of 12) | 11 | 12 | 12 |
| Marks followed by a pause | 0.39 | 1.00 | 1.00 |
| Unmarked pauses per reply | 0.00 | 0.02 | 0.03 |
| Silence at a mark, median | 0.09 s | 0.35 s | 0.47 s |
| Generating a 15–25 s message | 1.4 s | 6.6 s | 1.6 s |

Against the plan it misses by one fact the second reading declared beside the rule ("hears what the plan hears"):
46 of 48 on the long messages where 47 was asked, the same opening amount in two seeds. Its pause at a mark is
0.12 s longer than the plan's, its pitch restarts 0.35 semitones less after a comma. In the FLEURS clip it fails the
criterion on unmarked pauses by the upper end of its interval (+0.05 a reply [−0.08, +0.17]), with every fact heard.

## The eighth stage: plan-structured, layer-disentangled decoding

*Opened on 20 Nov 2026 with the GPU limit lifted. Results are added as the jobs finish; until then this section
describes what is being tested and why.*

**What the data said before this stage** (mined from the clips already made):

- *Lost words answer to the push towards the text more than to time.* For the Part 2 speaker in Tamil, one call
  given the plan's length (16% more time) misses 11 facts of 108 where the current handoff misses 16; the push
  towards the text at 4.0 at the same time misses 2 or 3.
- *The prompt's length is not the cause*: the team speaker's 14-second enrollment alone loses as many words as the
  22-second Part 2 prompt.
- *Timing lives in the first codebook layer*: whether a frame is silent can be read from layer 0 alone in 92% of
  frames (balanced), from the later layers in 70% to 81%.
- *The voice lives in the push towards the prompt*: below 2.0 it goes (above, section 2).

**The architecture.** Everything at inference, inside the study's own copy of the package's sampling loop; no
weights change.

| Part | What it does |
|---|---|
| The plan's structure in the grid | each phrase gets the frames its own call would get; between two phrases a short silence made of the voice's own pause is written into the grid before generation |
| Three passes a step | the model is run with text and prompt, with the text alone, and with neither |
| Layer-disentangled guidance | each codebook layer gets its own pair of pushes: on the first layers, where content and timing are written, a strong push towards the text; on the later layers the package's balance, which keeps the voice |

**Tested on development replies, three seeds, both languages** (the rules are in the README):

- *One call, Part 2 speaker*: the text push raised on every layer, on layers 0–1 only, on layer 0 only, and layers
  0–1 with a stronger prompt push on the rest. Kept: what hears the plan's facts with no new pauses and keeps the
  voice, and of those, the one nearest the voice.
- *The architecture*: the plan's short holds with those pushes, against the plan itself.
- *Slow prompts*: the prompt push lowered on layers 0–1 only, to see whether the copied pauses go without the voice.
- *A control on every comparison*: the same three passes with the package's own pushes.

What passes goes to a held-out round on a fifth set of fresh replies, written before any of this audio.

### Results so far (development replies; Part 2's speaker measure not yet read for most arms)

**Where one call loses its words** (mined from every clip already made). On 15–25 s messages, one call drops a word
inside a fact at 11% in the first third of the reply and 1% in the last, and gives the first third of its words only
30% of the time; it rushes the start and makes the time back at the end. Every arm that hears the facts spreads the
time evenly (the plan, the stronger text push, the held silences with it).

**The architecture passes the plan-replacement criteria in both languages, before the voice is read.**

| Part 2 speaker, development replies | Tamil: facts single / long | commas paused | unmarked pauses vs current handoff | Hindi: facts single / long | commas paused |
|---|---|---:|---|---|---:|
| Current handoff (one call) | 57 / 35 | 0.49 | | 60 / 42 | 0.53 |
| Phrase plan (several calls) | 61 / 45 | 0.95 | | 62 / 45 | 0.95 |
| Short held silences alone, one call | 57 / 38 | 0.97 | +0.02 | 63 / 45 | 0.98 |
| Held silences + text push on layers 0–1 | 60 / 45 | 0.94 | −0.06 | 63 / 45 | 0.98 |
| Held silences + text 4, prompt 2 on every layer | 61 / 43 | 0.92 | −0.03 (fails by +0.16 upper end) | 63 / 45 | 1.00 |

In Tamil held silences alone had failed in every test; the push towards the text in the same grid closes that gap.
A 15–25 s message is generated in 2.6 s against the plan's 5.4 s.

**Slow prompts: the copied pauses go when the push towards the prompt is taken off the first two layers only.**
Unmarked pauses a reply, current handoff → layers 0–1 without the prompt push: Tamil 3.38 → 2.51, Hindi 1.14 → 0.60,
every fact and code heard; nearly as much as taking it off every layer (2.46 and 0.70), which lost the voice.

**What the tokens suggest about the voice** (not a measure of it): the layered arms change the first two codebook
layers and leave the later six close to the current handoff's, where the settings that lost the voice moved all
eight. The speaker measure decides.

**A cost found on the way**: where the push towards the prompt is lowered on the first layers, pitch at the commas
varies much more and the architecture's advantage over the plan in pitch continuity goes in Hindi; with the push
towards the prompt kept at 2.0 one call still restarts less than the plan in both languages.


### With the speaker measure, and the held-out round (21 Nov 2026)

**The voice decides most of it.** Part 2's own speaker measure (ECAPA similarity to the team speaker's enrollment)
was read for every arm before anything was carried:

| Part 2 speaker | Similarity to the enrollment (current handoff) | Clips under 0.5 | Kept |
|---|---|---:|---|
| Tamil: text 4, prompt 2 on every layer, one call (X42) | 0.786 (0.795) | 0 | yes |
| Tamil: held silences + text push on layers 0–1 (H4Lc41) | 0.780 | 0 | yes |
| Tamil: held silences + text 4, prompt 1 on every layer | 0.728 | 2 | no |
| Tamil: text 6, prompt 2, one call (X62) | 0.558 | 40 of 72 | no |
| Hindi: held silences + text 4, prompt 2 (H4X42) | 0.766 (0.774) | 0 | yes |
| Hindi: text 6, prompt 2, one call (X62) | 0.613 | 30 | no |

For the slow prompts the layer split loses the voice (similarity to the served prompt down by 0.05 to 0.08, clips
under 0.5 in both languages): unlike the team speaker's prompt, their voice is carried on the first layers too.

**Unread Tamil replies (the fifth fresh set): one call with the two pushes set apart holds; the architecture does
not.** By rules written before the replies were read:

| Part 2 speaker, `cases_ta_v7` | Facts single (of 81) | 15–25 s (of 51) | Codes (of 18) | Unmarked pauses vs current handoff | Similarity vs current handoff |
|---|---:|---:|---:|---|---|
| Current handoff | 77 | 44 | 15 | | |
| Phrase plan | 78 | 47 | 17 | | |
| **One call, text 4, prompt 2 (X42)** | **80** | **50** | **18** | −0.15 [−0.29, −0.02] | −0.018 [−0.028, −0.008] |
| Architecture (H4Lc41) | **81** | **51** | **18** | −0.03 [−0.23, **+0.18**] | −0.014 [−0.023, −0.005] |

X42 is the first change of the generator's guidance confirmed on unread replies: as many facts as the phrase plan
or more, in one call (generation 2.65 s for a 15–25 s message against the plan's 7.7 s), and the team speaker's
voice within Part 2's bound. It keeps the current handoff's comma behaviour (a pause at 0.61 of the marks, against
the plan's 1.00), so it is a remedy for lost words, not for pauses. The architecture heard every fact and code and
kept the voice, but its unmarked pauses could not be shown to stay within the bound (upper end +0.18 against +0.15);
by the rule it is not a replacement for the plan. The Hindi round (H4X42 and X42) is queued.

**The push towards the text costs the voice, and that sets the limit of this design.** Wherever it was raised above
the push towards the prompt the similarity fell: X62 against X42 by 0.23 and 0.16 for the team speaker, X42 by 0.06
in the FLEURS control on unread replies and by 0.03–0.04 in the slow prompt. For the slow prompts the best
combination (the tightened prompt, the plan's held silences and X42) passes every pause and fact criterion and fails
the speaker bound by a hair (−0.042 and −0.032 at the lower end, against −0.03). Written as a sum of the three passes,
the reason is visible: a push towards the text above the push towards the prompt *adds* the pass that sees the
text without the prompt, a generic voice.

## The ninth stage: the voice-anchored order of the two pushes

*Opened on 21 Nov 2026; rules and runs in the README, declared before any audio.*

The third pass is changed to see the prompt *without* the reply's text, and the two pushes are taken in the other
order: what the reply's text adds is measured with the voice on both sides (`c + x (c − q) + p (q − u)`), so a
stronger push towards the text subtracts the same voice saying nothing instead of adding no voice. Equal pushes are
still the package's guidance, so nothing changes unless asked for. It is the order two-condition guidance uses in
image editing (InstructPix2Pix). Whether the model has ever seen a prompt with nothing to say is unknown; the
mechanics smoke records what that pass writes before any pilot clip is read.

Tested on development replies in both languages: the team speaker (one call at text 4, 6, 8 and the held silences
with text 4 and 6), the FLEURS control, and the slow prompt (one call; the tightened prompt with held silences). The
question is the same each time and is asked of each voice separately: at the same pushes, does the voice-anchored
order keep more of the voice than the eighth stage's, and does a stronger push towards the text then hear more
without losing it? Anything that passes goes to a sixth fresh set of replies (`cases_*_v8`), written before any of
its audio.


### Results so far (21 Nov 2026, evening)

**The architecture holds on unread Hindi replies.** In the Hindi held-out round (`cases_hi_v7`) one call with the
plan's short held silences and the two pushes set apart (H4X42) heard every fact and code the phrase plan heard
(81 / 54 / 15; the current handoff 77 / 39 / 10), paused at every mark, added no unmarked pause beyond the bound and
kept the team speaker's voice (−0.005), generating a 15–25 s message in 2.4 s against the plan's 8.1 s. One call
with the push alone (X42), which held in Tamil, did not hold in Hindi.

**Three refinements, each from a measured cause, each passing its rules on development replies:**

| Refinement | What it fixes | Development result | Next |
|---|---|---|---|
| **One call per sentence, first call capped and under the package's own guidance (S4X42p)** | the architecture's late first audio; Tamil's extra pauses | both languages: every criterion (Tamil facts 61 / 44 / 26 against the current handoff's 57 / 35 / 25; unmarked pauses not above A's; voice unchanged, −0.000 and +0.002; first audio 1.04 s and 0.93 s, as early as the plan) | held-out round on `cases_*_v8`, running |
| **The one call's room for the grid's speech (H4Lc41r)** | Tamil's pauses after a phrase's first word, which sit in the short phrases the length rule gives extra time | Tamil: unmarked pauses below A's over the whole interval (−0.11 [−0.19, −0.04]); first-word pauses 12 → 2; facts above the plan's; voice kept. Hindi: the extra time is needed (words lost without it) | Tamil held-out supplement, queued |
| **The voice-anchored order of the pushes (V42, H4V42, HtV42)** | the voice lost under a strong push towards the text | wherever the earlier order lost the voice, the anchored one keeps more of it (FLEURS control +0.04 and +0.13; slow prompts +0.01 to +0.17; the team speaker at text 6 +0.21 and +0.16); but it does not bring the team speaker's dropped words back | Hindi H4V42 in the held-out round; a four-pass version (words from the voiceless pass, voice from the prompt-only pass) running |

**Slow prompts remain open.** The tightened prompt with held silences and the anchored push (HtV42) passed every rule
on the development prompt in Hindi but held in only one of the three unread slow voices (`cases_hi_v8`): in the
voice with the most copied pauses it removed four in five of them and lost a little more voice than allowed
(−0.035 against −0.03); in the voice with the fewest the fall was not sure.

**The sentence line in brief.** Calling the generator once per sentence keeps the plan's structure, cuts the Tamil
extra pauses and keeps the voice best of all arrangements, but each call has a fixed cost (every step reads the
whole 22-second prompt): capping the first call's length alone did not bring the first audio under 1.3 s; running
that short first call with the package's two passes instead of three did.

### What is confirmed on unread replies (21 Nov 2026, night)

Every row passed every criterion written before its replies were read; all numbers are measured acoustic effects or
transcripts, for the team speaker's Part 2 prompt (`pvc_mix`) unless said otherwise. No listener has rated anything.

| Language | Arrangement | Replies | Facts single / 15–25 s / codes (the current handoff; the phrase plan) | Pauses | Voice (arm − current) | Speed |
|---|---|---|---|---|---|---|
| Tamil | **X42**: one call, push towards the text 4, towards the prompt 2 | `cases_ta_v7` | 80 / 50 / 18 (77 / 44 / 15; 78 / 47 / 17) | fewer unmarked than the current handoff; commas as it | −0.018 | one call |
| Tamil | **H4Lc41r**: one call, the plan's short held silences, the pushes split by codebook layer, the one call's own length for the speech | `cases_ta_v8` | 79 / 45 / 18 (68 / 34 / 10; 79 / 44 / 16) | a pause at every mark; unmarked 0.08 a reply (current 0.45, plan 0.17) | −0.020 | one call, 2.6 s for a 15–25 s message (plan 6.5 s) |
| Tamil | **S4X42pr**: one call per sentence with the plan's short holds, pushes 4 / 2, each sentence's speech at its own one-call length, the first call ≤ 5 s under the package's guidance | `cases_ta_v9` | 80 / 44 / 14 (78 / 40 / 15; 78 / 44 / 13) | a pause at every mark; unmarked 0.18 a reply (current 0.56) | −0.005 | first audio 1.02 s |
| Hindi | **H4X42**: one call, the plan's short held silences, pushes 4 / 2 | `cases_hi_v7` | 81 / 54 / 15 (77 / 39 / 10; 81 / 54 / 15) | a pause at every mark | −0.005 | 2.4 s (plan 8.1 s) |
| Hindi | **S4X42p**: one call per sentence with the plan's short holds inside, pushes 4 / 2, the first call ≤ 5 s under the package's guidance | `cases_hi_v8` | 81 / 39 / 15 (73 / 30 / 12; 80 / 39 / 15) | a pause at every mark; unmarked as the current | +0.008 | first audio 0.88 s, as early as the plan |
| Hindi | **Y4205**: one call, pushes 4 / 2 and a push towards the voice alone (the prompt without the reply's text) at 0.5 | `cases_hi_v9` | 80 / 40 / 14 (76 / 34 / 11; 78 / 41 / 13) | as the current handoff (commas included) | −0.001 | one call |

**Not confirmed**: one call with the push alone in Hindi (X42 on `cases_hi_v7`); the architecture without the room
fix in Tamil (H4Lc41 on `cases_ta_v7`, extra pauses); S4X42p in Tamil (pauses inside a fact, by the width of the
interval); slow prompts in Tamil, and every ninth-stage slow arm in Hindi (HtV42: one held-out slow voice of three;
HtY421: none; the sixth stage's Ht, without the push towards the text, is the one slow-prompt arrangement that has
held, in Hindi, in two held-out voices of three). **For other voices** the push
towards the text costs the voice (FLEURS control, unread replies: −0.15 to −0.25 with the arrangements above), and
the voice-anchored order or a push towards the voice alone gives it back (−0.016 with H4V42 on `cases_hi_v8`; the
anchored sentence architecture S4V42p +0.031 on `cases_hi_v9`, where S4X42p loses 0.085), but in the team speaker's
voice the anchored order cost spelled codes on `cases_hi_v9` (10 of 15), so it is not confirmed for that voice.
Slow prompts: the ninth stage's Hindi arms with the push towards the text (HtV42, HtY421) held in at most one held-out
voice of three. A softer cut of a slow prompt's pauses (Hs, 0.25 s) kept the voice in Tamil but took no copied pause out in any
held-out voice (`cases_ta_v9`). **Slow prompts, Hindi, confirmed on `cases_hi_v10`: HtW421** (the tightened prompt,
the plan's held silences, pushes 4 / 2, and a push towards the voice alone at 1.0 from the prompt as served) holds
in two held-out slow voices of three: copied pauses cut (3.98 → 0.94 a reply in the voice that pauses most), every
fact and code, the voice within the bound (−0.017, −0.001; the third voice −0.040). In Tamil the same arm holds in
one voice of three (two miss the voice bound, one by 0.001). **Slow prompts, Tamil, confirmed on `cases_ta_v11`:
HtW331** (the same with both pushes at 3.0) holds in all three held-out slow voices: copied pauses cut (9.6 → 4.7 a
reply in the voice that pauses most), facts and codes kept, the voice within the bound everywhere (+0.014, −0.006,
+0.003). **And in Hindi on `cases_hi_v11`**: HtW331 holds in all three held-out Hindi slow voices too (copied
pauses 4.2 → 1.1 a reply in the voice that pauses most; similarity −0.004, −0.020, +0.006): one slow-prompt
arrangement, confirmed in all six held-out slow voices of the two languages.

### The replication round (22 Nov 2026): what repeats on a second set of unread replies

Each recommendation was run once more, unchanged, on a tenth set of fresh replies (`cases_*_v12`):

| Arrangement | Holds again? |
|---|---|
| Hindi, one call per sentence with held silences (S4X42p) | **yes** (every fact and code, a pause at the marks, voice +0.006, first audio 1.0 s) |
| Slow prompts, Tamil (HtW331) | **yes, in all three held-out voices** |
| Slow prompts, Hindi (HtW331) | **yes, two of three** (the third misses the voice bound by 0.001) |
| Tamil, sentences with the room fix (S4X42pr) | **no, by one phrase left silent in one clip of 78**; everything else holds |
| One call with the pushes set apart (Tamil X42, Hindi Y4205) | **no**: more facts than the current handoff, fewer than the plan on these replies |

What can be recommended with two confirmations: the sentence architecture for Hindi and the slow-prompt arrangement
for both languages. For Tamil the sentence architecture with the room fix and H4Lc41r each held once and are the
next to test. The one-call remedies help on average and are not reliable enough to replace the plan.

### Slow prompts one call per sentence, the middle room and the carried phrase (22–23 Nov 2026)

Three further lines (README, the ninth stage's ninth to eleventh), each declared before its audio.

- **Slow prompts, one call per sentence (StW331pm), Hindi: confirmed on `cases_hi_v13`** in two held-out slow
  voices of three, **and not replicated on `cases_hi_v14`** (one voice of three). There it read a spelled code wrong
  more often than the current handoff in two voices; the one-call HtW331 lost more on the same replies. The slow arrangement (tightened prompt, held silences, pushes 3 / 3 / 1) is generated one
  sentence at a time. The first call is capped at 5 s and runs under the package's own guidance only when another
  call follows it. Each phrase gets the middle room. It starts speaking a 15–25 s message about 1 s after the
  request, against 3.3–4.2 s for the same arrangement in one call. It hears at least what one call hears and leaves
  fewer unmarked pauses on the messages; in two voices it keeps more of the voice than one call. The third voice
  misses by one pause inside a fact.
- **Tamil, the same arrangement loses words** on the development replies. A call that opens on a long code (an ID,
  an eleven-digit number) sometimes says something not in the text first and runs out of frames before the code
  ends. **The carried phrase** fixes this on the development replies: StW331pk gets every fact and code back, with the
  first audio unchanged. Each call after the first starts with the last phrase of the call before it, written into
  its grid and cut off its audio. On unread replies (`cases_ta_v14`) it holds in one held-out voice of three. On
  those replies the confirmed one-call arrangement (HtW331) fails the same comparison with the current handoff in
  all three voices, and StW331pk hears at least what HtW331 hears in each. One message's code is lost under the
  tightened prompt itself.
- **The carried phrase for the Part 2 speaker in Tamil** lowers the restart at the joins of one call per sentence
  (−0.42 st against the same arm without it; what is left at sentence ends against one call is within ±0.5 st). It
  hears two more facts on the messages, at 0.6 s more generation per message after the first audio. Its round on
  `cases_ta_v13` is running.
- **The middle room** (S4X42pm, each phrase between its own call's length and its share of one call's) left no
  Tamil phrase silent on the read replies, where the one call's room left two-word time phrases silent. On
  `cases_ta_v13` it misses only on pauses inside a fact: 3 places of 134 against 1 of 114 for the current handoff,
  two of them where the phrase plan pauses too. H4Lc41r's second run, on the same replies, does not hold, nor does
  the carried phrase (S4X42prk, the same criterion), though it took 1.05 st off the rise at the joins there. In
  Tamil the sentence architecture has held on one set of unread replies out of five.
- **Slow prompts, one call per sentence with the carried phrase, both languages: confirmed on `cases_ta_v15` and
  `cases_hi_v15`** (StW331pkc, two held-out slow voices of three in each language). It starts a 15–25 s message in
  about a second and keeps the voice in every voice, including the one where one call loses it. It hears at least
  about what one call hears. The arm also floors the length of phrases holding a spelled code; that floor shows
  no gain against the same arm without it (StW331pk), which would hold too. What carries over is one call per
  sentence with the carried phrase. Packs `ta_15` and `hi_17` (zero ratings). **Replicated in Hindi** on
  `cases_hi_v16`, in all three held-out slow voices. There the floor counts: without it one voice reads a code wrong
  more often. **Not replicated in Tamil** (one voice of three: unmarked pauses in one, codes in another).
- **Streaming** (measured timing, one A100, one request at a time): if playback starts when the first call is
  done, none of the 225 messages checked would stall. Every later sentence was ready before playback reached it,
  in both languages and every sentence arm, with at least 0.46 s to spare and about 3 s at the median.

### How to use what was confirmed (opt-in; nothing is a default)

Every arrangement runs through the study's copy of the generator's sampling loop (`eval/experiments/prosody_research/infill.py`):
the same model, weights and sampler, started from a grid in which the plan's short silences are already written,
with the guidance pushes set apart. A request is the current handoff's text, the phrase plan the language carries
(`design.carried_plan`) and a grid dictionary; `job.stage_tts` shows the whole call sequence (calibration clips
first, to find the voice's own pause, `infill.own_pause`).

| Use | Language | Grid request (`design.GRID` / `design.split_of`) | Call |
|---|---|---|---|
| Lost words, one call | Tamil | `{"mode": "whole", "split": [4.0, 2.0]}` (X42) | `infill.whole` |
| Lost words, one call | Hindi | `{"mode": "whole", "split": {"text": 4.0, "prompt": 2.0, "voice": 0.5}}` (Y4205) | `infill.whole` |
| The plan's pauses, one call | Tamil | H4Lc41r: `{"mode": "hold", "hold": "short", "source": "own", "split": {"text": [4,4,2,2,2,2,2,2], "prompt": [1,1,2,2,2,2,2,2]}, "room": "call"}` | `infill.synth` |
| The plan's pauses, one call | Hindi | H4X42: `{"mode": "hold", "hold": "short", "source": "own", "split": [4.0, 2.0]}` | `infill.synth` |
| The plan's pauses, audio in ~1 s | Tamil | S4X42pr: `{"mode": "sentences", "hold": "short", "source": "own", "split": [4.0, 2.0], "first_cap_s": 5.0, "first_plain": true, "room": "call"}` | `infill.by_sentence` |
| The plan's pauses, audio in ~1 s | Hindi | S4X42p: the same without `"room"` | `infill.by_sentence` |
| A slow prompt, audio in ~1 s (**Hindi: held twice**, `cases_hi_v15` and `_v16`; Tamil once, `cases_ta_v15`, not on `_v16`) | both | StW331pkc: HtW331's prompt edit, holds and pushes with `{"mode": "sentences", "first_cap_s": 5.0, "first_plain": "several", "carry": 1}` (c: `served_floor` on phrases holding a spelled code, `design.served_codes`) | `infill.by_sentence` |
| A slow prompt, audio in ~1 s (held on `cases_hi_v13`; **not** on `cases_hi_v14`: spelled codes) | Hindi | StW331pm: HtW331's prompt edit, holds and pushes with `{"mode": "sentences", "first_cap_s": 5.0, "first_plain": "several", "room": "mid"}` | `infill.by_sentence` |
| A slow prompt | both | HtW331: the prompt's own pauses cut to 0.10 s (`acoustics.tighten`, `prompt_edit="tight"`), the plan's held silences (`{"mode": "hold", "hold": "full", "source": "own"}`), `"split": {"text": 3.0, "prompt": 3.0, "voice": 1.0, "voice_from": "served"}` (`infill.SERVED_PROMPT` set to the prompt as served) | `infill.synth` |

The costs, measured: one call with three passes a step takes about a third more than the current handoff's one call
(X42 1.58 s against 1.16 s for a single reply), with four passes (a push towards the voice alone) about three quarters
more (Y4205 1.88 s against 1.08 s); the sentence arrangements generate a 15–25 s message in 4–5 s against the
plan's 5.5–8 s and start in about a second; held silences need the voice's calibration clips once. For a voice
other than the Part 2 speaker's, the push towards the text costs the voice unless it is anchored or pulled back
(the anchored order, or a push towards the voice alone); this is measured in the FLEURS control only, never confirmed
for a production voice.

## Next actions

1. **Listen.** Give each pack to at least five native listeners per language with the page's questions (the fact
   heard, more fluent, better pauses, same speaker). `pack score` reports paired preferences with intervals. The two
   code sheets (`codes_01`, `codes_02`) need no native listener: a person writes down the letters and digits heard,
   and `code_sheet score` sets that against both readings of the recogniser. For the sixth stage: `hi_08` is the
   Hindi choice (the plan against one call with short held silences); `hi_05`, `hi_06` and `hi_09` are the same
   with the full holds and the two hold lengths against each other; `ta_05`, `ta_06` and `ta_08` let a listener
   hear the Tamil pauses after a first word; `ta_07` and `hi_07` are a slow voice with and without the tightened
   prompt and held silences.
2. **Slow prompts.** The tightened prompt with held silences and the pushes 3 / 3 / 1 (HtW331) is confirmed on two
   sets of unread single replies (Tamil three held-out voices of three twice; Hindi three of three, then two of
   three). Still open: what listeners make of fewer gaps against the prompt's own pace (packs `ta_14`, `hi_15`; `hi_13` for HtW421), more
   slow voices than three studio artists, and the 15–25 s messages, on which the arrangement has never been measured
   (the ninth stage's tenth line, one call per sentence for a slow prompt, is running).
3. **The few fragile codes.** What marks them is not pinned down (letters and digits in several groups with a
   repeat inside). More code replies of that kind would say; then a keep rule for them alone would cost fewer comma
   pauses than the rule tested. In the reading, `double two` would avoid the repeat altogether; that is a Part 3
   reading choice.
4. **Tamil pace.** The phrase plan fixes pauses and lost facts but not the speed between pauses. Listeners should
   compare phrases alone with phrases and a floor (pack `dev_ta_02`) before either is chosen.
5. **Fewer restarts.** Each phrase starts afresh in pitch and level. Cutting only where a phrase would otherwise run
   long, or where it holds a fact, would trade commas for continuity; it needs listeners too. The sixth stage tried
   the other way, one call: in Hindi it restarts no more than the plan and keeps the facts; in Tamil it restarts
   0.8 semitones less and adds pauses.
6. **A second aligner**, and real replies in place of authored ones.
7. If a learned part is wanted: a per-phrase duration model needs native code-mixed speech with numbers and spelled
   codes in it. The public read-speech corpus used here has neither.
8. **The Tamil sentence architecture.** S4X42pr held once and missed its replication by one two-word time phrase left
   silent; the middle room between a phrase's own call and its share of one call (S4X42pm, the ninth line) is on
   the development replies, with fresh replies (`cases_ta_v13`) written for its round. H4Lc41r (one call) held once
   and has not been run again.
9. **One call with held silences, before it is used for any voice** other than those measured: eight calibration
   clips give its pause, and about twenty replies with three seeds give the criteria (`grid_confirm.py`).

## Where everything is

| What | Where |
|---|---|
| Branch, base | `research/part3-audio-prosody` from `5ee1280`, worktree `/path/to/part3-audio-prosody` |
| Opt-in code | `frontend/handoff/` (`sidecar`, `plan`, `delivery`, `audio`, `backend`); tests `frontend/handoff/tests` |
| Experiment | `eval/experiments/prosody_research/` (README first); tests in the same folder |
| Results, immutable | `outputs/prosody_research/runs/<run>/out/` (JSONL and CSV, `wav/` returned clips); every table hashed in `eval/experiments/prosody_research/results_manifest.json` (151 runs, re-pinned 22 Nov 2026), which also checks all 57,262 clips against the hashes the jobs recorded. The clips before the generator's own trimming (`raw/`, lossless) are kept on the cluster for every run and mirrored locally in the same layout |
| On the cluster | `/path/to/workdir/member_a/member_c_part3_prosody/` (own folder; nothing else written) |
| Ledger | `outputs/prosody_research/campaign.json` (own; the primary ledger, jobs and checkpoints were not touched); 26.68 GPU hours accounted |
| Written rules applied | `confirm.py` (first held-out test), `slow_pilot.py` (ceilings), `prompt_pilot.py` (the prompt itself and its held-out test), `code_test.py` (the code test); their printed outputs are beside the runs (`prompt_pilot.md`, `held_out_tight.md`, `describe_arms.md`, `describe_Am.md`, `code_test.md`) |
| Spelled codes | every code in every clip: `outputs/prosody_research/code_time.csv` and `code_time.md` (`code_time.py`); the second recogniser: `outputs/prosody_research/runs/prosody_asr2_01/` (`whisper.jsonl`, `two_recognisers.md`) |
| Speaker similarity | `outputs/prosody_research/runs/prosody_spk_02/out/speaker.jsonl` and `speaker_table.md` beside it (job 191356, Part 2's environment); for the sixth stage `prosody_spk_03` (191909, the pilot's clips) and `prosody_spk_04` (192069, the fresh replies and the held-out slow voices) |
| Listening packs | `outputs/prosody_research/packs/` (forty-six, and two code sheets, with `README.md`); nothing filled in. `ta_09` (current handoff against X42), `ta_10` (the plan against the architecture) and `hi_11` (the plan against H4X42) are from unread replies of the eighth stage; `dev_ta_08` / `dev_hi_05` (the plan against S4X42p), `dev_ta_09` (the room) and `dev_hi_06` (the two orders in the FLEURS voice) from the ninth |
| Sixth stage | `infill.py` (the grid path), `grid_check.py` (mechanics; `measures/grid_check.md` in every grid run), and the written rules with their outputs beside the Tamil run of each pair: `grid_pilot.md` (`prosody_ta_grid_01`, `_02`), `repair_report.md` (`prosody_repair_01`), `grid_slow.md` (`prosody_ta_gridslow_01`), `grid_slow_held_out.md` (`prosody_ta_gridslow_confirm_01`), `grid_confirm.md` and `grid_pauses.md` (`prosody_ta_grid_confirm_01`), `grid_confirm_H4.md` and `grid_pauses_<arm>.md` (`prosody_ta_grid_confirm_02`, the second look); the finished token grids are in each run's `tok/` |
| Runs and jobs | `docs/LOGBOOK.md`, entries headed "audio delivery" |
