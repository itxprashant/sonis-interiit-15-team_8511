# Written form learned from how the voice says it (§2 of the new-directions doc)

Branch `research/part3-voice-written-form`; protocol, rules and run tables: `eval/experiments/written_form/README.md`;
runs in `outputs/written_form/` (ledger `campaign.json`, the cluster folder `workdir/member_a/member_c_part3_written_form/`).
Every number below is an automatic proxy. No listener has rated anything yet; blinded A/B packs exist
(`outputs/written_form/packs/e1_{hi-en,ta-en}`, keys kept apart).

## Question

Once the frontend writes the right words, does the *written form* of a word change how the frozen Part 2 voice
(OmniVoice under a `pvc_mix` prompt) says it? The PS and Appendix B accept several written forms for the same spoken
item (an English word in Latin or native script; a code read with English or native digit words, with or without
"double"; a name spelled several ways). If the voice says some forms better, a small model trained on the voice's own
renderings can choose, per item, before synthesis, without choosing among generations at inference.

## How it is measured

- Labels come from recognisers of a different family than the project's judge: **Whisper-large-v3** (transcript,
  script-agnostic sound-key match), **MMS-1b-all CTC** (goodness of pronunciation of the native spelling over the word's
  aligned frames) and, for codes, **IndicConformer-600m CTC**. Indic-Transcribe is used only to report.
- Each comparison shares text, seed and voice except for the form; 5 Part 2 voices (the team speaker's `pvc_mix` prompt
  and four IndicTTS development speakers) plus the benchmark's FLEURS voice; `validation` replies only, `test` once for
  confirmation.
- Rules were committed before the audio they judge.

## Findings

**1. English words in Tamil–English: native script wins, safely (E1, 80 replies x 5 voices x 2 seeds).**
Writing English plain words in Tamil script instead of Latin raises Whisper's recovery of the word by +0.025
[0.006, 0.045] and its native GOP by +0.112 [0.093, 0.132]; the rest of the reply also improves (+0.020) and the voice
is unchanged (ECAPA -0.003). IndicXlit's top spelling, which the frontend already runs, does at least as well as an LLM's
(W +0.038 vs Latin). Mechanism: OmniVoice's text tokenizer reads a Latin English word as one whole-word token with an
English-dominant prior; the native spelling is read as 6-9 byte tokens. A duration-matched control shows the GOP gain is
the script, not the extra 0.57 s the native spelling buys; the gain on the other words is the time.

**2. English words in Hindi–English: no uniform winner, and the voice decides the sign.** Pooled, N - L is -0.003 on
recovery. Per voice it is +0.028 [0.010, 0.048] for FLEURS, +0.01..+0.02 for the development speakers, and -0.063 for the
team speaker's fast prompt, which under native spelling also loses 0.23 GOP on the reply's other words. Latin stays in
Hindi. The best written form is voice-relative.

**3. Per-word choice (E1-c, E2): preferences exist and transfer across speakers, but are not predicted for new words.**
E2 spoke 918 more replies with every English word native in one version and Latin in the other, in 6 voices
(11,016 clips), so each occurrence has both outcomes. A logistic-regression chooser on frozen MuRIL vectors and the
voice's tokenizer counts, trained on 4 voices, does **not** beat the uniform native form on held-out words in a held-out
voice (hi +0.011 [-0.042, 0.063], ta -0.001 [-0.045, 0.043]): the pre-declared rule fails. On words seen in training,
the preferences learned on four voices do carry to the unseen voice (ta +0.063 [0.035, 0.089], hi +0.027 [0.005, 0.050]
over uniform), and per-type effects correlate across voices (0.23-0.44). So the written form a voice says best is a
per-word property mostly of the backbone, learnable as a voice-derived lexicon (which covers 72-73% of English tokens in
unseen replies), but not, with these features and about 1,000 training types, from text alone. Word level and reply
level also differ: replacing *some* English words by native spellings helps every Hindi voice, while switching a whole
reply hurts the team speaker's fast prompt.

**4. Fact readings (F1, 150 codes x 7 readings x 3 voices).** No alternative reading beats today's English digit words
under both label recognisers in any class. The recognisers disagree in sign on the reading *language*: native digit
words are heard better by IndicConformer and worse by Whisper (ta-en digits +0.17 vs -0.19). Recognisers prefer readings
in their own dominant language, so no ASR can label which language a code should be read in; this needs listeners.
"double"/"triple" is not shown to help in either language.

**5. Names (N1, N2: 720 Aksharantar names, gold + IndicXlit n-best, 3 voices).** IndicXlit's top spelling equals the gold
spelling for 52-60% of names but is *spoken* like the gold spelling for 83-84%: spelling accuracy understates spoken
accuracy by about 25-30 points, so a name measure must be acoustic. About 10-13% of Hindi names would be said right by
IndicXlit's second or third spelling, but a chooser trained on 480 names' renderings with text features gains nothing on
120 unseen names (0.000 [-0.033, 0.033]).

## What this changes

- Tamil–English: writing English plain words in Tamil script with IndicXlit's top choice is safe and makes them sound
  more Indian; on the unseen `test` split (C1) three of four recognisers hear them better (MMS GOP +0.121, IndicConformer
  +0.039, the project's judge +0.026, all CIs above 0) but Whisper does not (+0.009 [-0.016, 0.032]), so the
  pre-declared confirmation failed. It is in the frontend as the opt-in `english_script` policy (default off) for the
  listener check. Hindi–English: keep Latin (neutral on every recogniser).
- Keep today's English digit-by-digit code reading; do not use any ASR to choose a reading's language.
- Report name quality acoustically, not by spelling match.

## The headline, stated plainly

The hypothesis had four parts. (a) The written form changes how this voice says correct text: **yes** (English words in
Tamil, all five instances measurable, voice-relative in Hindi). (b) The best form varies by item: **yes**, per-type
preferences are stable across speakers (correlation 0.23-0.44) and carry to an unseen voice for seen words. (c) It
depends mostly on the backbone, not the speaker: **mostly** (seen-type preferences transfer; the Hindi uniform sign does
not). (d) A small model can choose it from text alone for unseen items: **no**, for English words (E2, E2b) and for names
(N2). The learned part that works is a voice-derived lexicon (covers 72-73% of English tokens in unseen replies), and
the uniform Tamil policy.

## Open

- Listener check (blinded A/B packs ready: `e1_*` LLM spelling and `c1_*` IndicXlit spelling vs Latin, team speaker,
  25 replies per pair; and F1's reading-language question, which no recogniser can settle).
- More training word types (E2 had about 1,000 per pair) or acoustic-phonetic features might make (d) work; a fresh-word
  round would be needed to claim it.
