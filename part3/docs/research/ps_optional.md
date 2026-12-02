# Part 3, the PS's optional directions: sound control, fixing one word, written to spoken

Branch `research/part3-optional-directions`; study package `eval/experiments/ps_optional/` (its README holds every
rule, written before the audio it judges, and every result). Runs on the cluster under the ledger `outputs/ps_optional/`.
Source: §4 of `reports/Part 3 improvement and novelty directions.md` (outer repo). These directions count under
novelty and depth, not results points (`ps.md` §4.6, "Room to go further"); nothing here enters the frozen system by
default.

All measures are automatic: phone and word recognisers of other families than the project's judge (the Hindi IPA phone
recogniser `xlsr-ipa-phonemes`, MMS-1b-all CTC, Whisper large-v3), the Part 2 speaker models (ECAPA, WavLM-SV), and
signal measures. Listening packs are built for the claims a listener must make (the PS asks for blind listeners in
"fix one word"); unrated packs carry no claim.

## Summary (27 Nov 2026)

| Direction (PS §4.6) | What was built | What the measures say |
|---|---|---|
| Phoneme-level control | a shared sound inventory (12 vowels, 44 consonants, CLS-like), parsers and six written forms; a map of which form makes the voice say which sound (S1, 4,890 clips, judges validated on natural speech); `correct.py`, the renderer driven by the map (also a frontend name hook, `sound_lexicon`, and a CLI from a spelling to its sounds) | the voice follows native script; it never separates ர/ற; the nukta sounds cannot be judged (no recogniser hears them even in studio speech, V1b); in a Tamil reply an inline Devanagari name carries voicing (S2: 0.99 vs 0.50 in Tamil script) and partly aspiration; in a Hindi reply only Latin `zh` carries ழ (0.89 vs 0.31); superscript digits do nothing. **Correcting a name by its sounds inside a finished reply holds in both directions** (W5: voicing in Tamil replies 0.43 -> 0.97; W5b: ழ in Hindi replies 0.37 -> 0.99 / 0.00 -> 0.81), as right as regenerating the whole reply |
| Fix one word | training-free word infill in OmniVoice's own token grid + a splice that keeps every other sample, for our replies and for real recordings encoded by OmniVoice's codec; a learned hole length (W3b); the tool `fix_word.py` (one recording in, the word fixed by spelling or by sounds) | names: fixed in 0.87 (Hindi) / 0.84 (Tamil) of broken replies with the rest, the seams and the voice kept (W1d); real studio recordings: holds in both for names (W2b, new name heard 0.86 / 0.69, as a TTS re-recording); for brand terms it holds in Hindi (W2c, heard 0.70 vs 0.65) and not in Tamil (0.54 vs 0.68, though Whisper's forced choice prefers the new sentence in 1.00); a trained detector finds a TTS word pasted into a real recording almost always (0.99) and the infill's edits at 0.60, about what the codec alone leaves (0.56; D4); undoing the codec's colour does not change that (W2d, negative); **brand terms** (W7): the voice says a Latin brand unlike its respelling in 42% / 33% of replies; the fix holds in Hindi (0.95) and missed in Tamil with the learned hole (0.75: too short for English clusters); a Tamil length guard, max(learned, rate), confirmed on 128 fresh Tamil names and brands (W8: 0.86, +0.05 over the learned hole), is now the tool's default; the shipped tool reproduces the measured method (T1: 0.88 / 0.86 vs the job's 0.87 / 0.84). Against cutting the name out of a regenerated reply and pasting it (W6, W6b), the infill's joins are clean where a splice leaves level steps (+1.8 dB Hindi, +4.4 dB Tamil, pre-registered, CIs above 0), and it fixes the name more often than a plain splice in Hindi; a splice with room ties on the name. A detector trained on splices (WavLM features) finds unseen splices (AUC 0.83 / 0.82) and scores the edits at 0.54 / 0.53, as two untouched renderings (D3, pre-registered); one informed Hindi listener did not find them (real recordings 0/24, catching 6/8 crude splices) |
| Written to spoken | a register meter (AUC 0.996), Sarvam-M back-translation data, Gemma-4-E4B LoRA rewriters (R3, R3b, R3c) against prompted Sarvam-M and a rules-only control, an open-LLM meaning judge validated on controls (R6), and the PS's comparison of speech from the two texts (R4a, R4b, R4c) | trained on transcribed speech the rewriter learns fillers (R3, R3b fail); trained as a student of a fact-keeping teacher it **passes** (R3c: every fact kept verbatim vs the teacher's 0.34, as spoken, no fillers, closest to real speech; the rules-only control barely moves register); **both rewriters keep the meaning and the values of names and numbers** (R6: 0.99 / 1.00; the teacher's lost facts are format changes, not values); and **a spoken rewrite does not change how the voice delivers** (R4a: -0.001; R4b: -0.017): the prompt sets the delivery (+0.19) |

Claims for novelty (with their limits):
- a measured controllability map of written forms for Indic sounds in a grapheme-input zero-shot TTS (S1; it holds voice
  by voice), and correction of a name by its sounds through it, at generation time (S2; `correct.sound_lexicon`) and
  inside a finished reply in both directions (W5, W5b); its limits are measured too (ர/ற never, nukta unjudgeable);
- word editing inside a masked-generative TTS's own token grid with a learned slot length and a per-language guard
  (W3b, W8), checked on fresh names, brand terms and real studio recordings (W1d, W7, W8, W2b), against the naive
  alternative of splicing a regenerated word (W6, W6b: same or better on the word, clean joins where a splice leaves level
  steps), and shipped as a tool that reproduces the measured method (T1);
- a learned written-to-spoken rewriter that keeps facts verbatim where the prompted LLM rewrites their form, keeps meaning
  and values as well as it (R3c, R6), and a clean negative on the PS's comparison: spoken-register text does not change
  how the voice delivers; the prompt does (R4a-c).
What is automatic and what is not: every claim rests on automatic measures with pre-registered rules (recognisers of
other families than the project's judge, speaker models, signal measures, an open-LLM judge validated on controls, and
two edit detectors, D1 / D2). The PS's blind listener test has one informed Hindi listener's first reading (no edit
found in real recordings while 6/8 crude splices were caught; L1); three more packs with rules fixed first are ready
(`slot2_hi`, `sounds_ta`, `rewrite_ta`) and the PS's panel (>= 5 independent native listeners) is not yet run.
GPU: see the ledger (`outputs/ps_optional/campaign.json`).

## 1. A shared sound inventory, and what a written form makes the voice say (§4.3)

**Inventory** (`inventory.py`): one ASCII symbol per sound for Hindi and Tamil names (12 vowels, 44 consonants, CLS-like
names, features per symbol), parsers from Devanagari (Hindi schwa deletion) and Tamil script (Tamil stop allophony),
and renderers into six written forms (Devanagari with the Dravidian letters, Tamil with and without Grantha, Tamil with
the Sanskrit superscript digits, a common romanisation, ISO 15919).

**Judges first (V1).** On 1,320 words of natural IndicTTS speech, each changed by one property, the three judges pick
the real word over its twin in 0.92-1.00 of cases for every class, in both directions, except the nukta class: there
the real words were almost all the plain form, and on the ten real nukta words two judges prefer the plain stop (found
after S1; the nukta row of S1 is therefore unjudged).

**S1: the map.** 114 minimal-pair names in 9 classes x 10 (carrier, form) cells x 3 Part 2 voices x 2 seeds (4,890
clips). The voice follows native script for aspiration, voicing, retroflex and vowel length (Hindi) and for retroflex,
length, short/long e/o and ல/ழ (Tamil), but **never separates ர and ற, even in Tamil script** (0.50-0.54). Across scripts:
- in a Tamil reply, voicing of a North Indian name is controlled by writing the name inline in Devanagari (0.97/0.89)
  or Latin (1.00/0.97); aspiration only partly (inline Devanagari 0.82/0.71); the superscript digits do nothing;
- in a Hindi reply, ழ is controlled only by the Latin `zh` (0.96/0.83); Devanagari's ऴ, ळ, ऎ / ऒ are ignored;
- an inline other-script name costs nothing in speaker similarity (ECAPA within 0.02).

**S2: correcting real names by their sounds works through the map.** 53 Hindi names in Tamil replies: written in Tamil
script their voicing is chance (0.50 / 0.49 under the two judges: the voice picks k or g at random); written inline in
Devanagari, as the map says, 0.99 / 0.88 (+0.46 / +0.40, CIs above 0). 24 Tamil names with ழ in Hindi replies: the usual
Hindi spelling (ल) gives ழ in 0.31 / 0.00; the Latin `zh` the map picks, 0.89 / 0.84. No speaker cost.

**W5: fix a name by its sounds inside an existing reply** (the two optional directions composed): a Tamil reply says a
Hindi name in Tamil script (voicing at chance: 0.43 / 0.44); the user gives its sounds, `correct.py` renders them in
inline Devanagari, and only the name's frames are regenerated in the reply (learned slot hole): voicing 0.97 / 0.86, as
a full regeneration (0.98 / 0.88), with the rest of the reply, the seams and the voice kept. Passes every rule.

**The renderer** (`correct.py`): a user writes the name's sounds (`bh a r a t`); for the reply's language it lists the
properties the reply's own script cannot carry for this name, writes the name in the form that carries most of them by
the S1 map, and reports the properties no form carries (the voice's limits). Example: `bh a r a t` in a Tamil reply ->
inline `भरत` (voicing carried; voiced aspiration a limit); `t a m i zh s e l v a nn` in a Hindi reply -> `Tamizhselvan`
(ழ carried; short e and dental t not).

## 2. Fix one word (§4.1)

**Method** (`edit.py`). The recording is OmniVoice's grid of codec tokens (8 codebooks x 25 frames a second): our own
TTS output, or a real recording encoded by OmniVoice's own codec. MMS alignment gives the word's frames; those frames
and a margin are emptied in every codebook, the hole gets the new word's length, and the package's own sampler fills only
the empty cells under the corrected sentence (no training). The new region is spliced back into the original waveform:
every sample outside the hole is the original's own, checked per clip.

**W2, real studio recordings** (IndicTTS; a word replaced by an Indian-origin name; 95 sentences, 570 edits):
- *Hindi: holds by every automatic rule.* Whisper prefers the new sentence in 0.98 of edits; the new name is heard in
  0.75 (a TTS re-recording of the whole sentence: 0.82); the other words are recovered as often as in the original
  (0.881 vs 0.884); the pitch at the two cuts moves no more than the original's at the same places (median -0.02
  semitones); the edited region keeps the speaker as well as a codec-only pass (WavLM-SV 0.941 vs 0.952), and the whole
  clip stays closer to the original (0.993) than a codec pass (0.991) or a TTS re-recording (0.971).
- *Tamil: does not hold.* Whisper prefers the new sentence in 0.92, but hears the new name in 0.49 against the TTS
  re-recording's 0.64, and the other words drop by 0.025 (the rule allows 0.02); seams and voice pass.
- A blind spectral detector cannot find the edits (its strongest change point falls in the edited region no more often
  than in the same region of the untouched original). Listener packs with untouched, codec-only and cut-and-paste
  controls are built (`outputs/ps_optional/packs/real_{hi,ta}`, and `realslot_{hi,ta}` for W2b). One informed Hindi
  listener rated `realslot_hi`: our edits 0/24 called changed (untouched 0/8, codec-only 0/8) while 6/8 cut-and-paste
  splices were caught, so by the L1 rule the listener could not find our edits (one listener, not the PS's panel).
- The learned hole length (W3) hears the new name slightly more often (Hindi 0.77, Tamil 0.54), within the CIs.
- An edit costs about as much GPU time as generating the whole reply (~1 s): the sampler runs its 32 passes over the
  whole grid however small the hole. The gain is that the rest of the recording is untouched, not speed.

**W1, our own replies with names said wrong** (200 Aksharantar names, three Part 2 voices; a unit is "broken" when the
source is not spoken like the gold spelling: 118 Hindi, 60 Tamil). The pre-registered arm (the hole as long as the wrong
word's aligned span) makes the name like gold in 0.69 (Hindi) / 0.72 (Tamil): under the 0.80 rule. Everything else holds
(the rest of the reply kept sample for sample, seams as natural as the source's own joins, the voice as a regenerated
reply's). The hole's length decides it: 0.85x the span (W3's learned span) 0.57 / 0.45; 1.0x 0.69-0.74; OmniVoice's
per-character rule at the reply's own rate, about 1.37x, 0.82 / 0.82 (+0.13 / +0.10 over the primary, CIs above 0). A
CTC span is the word's core, not the room it takes. W3b retargets the learned length to the word's slot (passes: -27%
error on an unseen voice). **W1c, 160 fresh names, the rate hole as primary:** Tamil holds by every rule (0.84 like
gold; the rest of the reply, the seams and the voice kept); Hindi misses by 0.02 (0.78). The learned slot length is the
best arm in both (0.85 / 0.87). **W1d, another 160 fresh names with the learned slot as primary: fixing one word holds in
both languages** (the name like gold in 0.87 Hindi / 0.84 Tamil of the broken replies; Whisper prefers the corrected
reply as often as a full regeneration; the other words, the seams and the voice as the source's or the regeneration's). Listener
packs for our own edits: `outputs/ps_optional/packs/edit_{hi,ta}` and `slot_{hi,ta}` (W1d). The same listener rated
`slot_hi`: 1/24 of our edits called changed (wrong word), untouched 0/8; the rule says inconclusive because the
cut-and-paste control (the name cut from a same-seed regeneration, near-identical audio) was itself unheard (0/8). Read
across the packs (after the rule) the listener heard crude splices elsewhere and nothing here; the pack cannot show that
our edit beats that naive same-seed splice.

**W3, the hole's length is learned.** A gradient-boosted model of a word's duration from its text and its neighbours'
measured durations (658k words of the Part 2 voices) cuts the median error on a voice it never saw from 58 ms (OmniVoice's
own per-character rule at the reply's rate) to 42 ms (-27% [-25%, -29%]; rule: >= 20%).

## 3. Written to spoken (§4.2)

**R2, a spokenness meter that measures register.** MuRIL + logistic regression on 12,000 real Tamil transcripts
(IndicVoices: extempore and conversation vs read prompts): AUC 0.996 on held-out speakers, and it scores a speaker's own
spoken sentence above Sarvam-M's formal rewrite of the same sentence in 95.2% of 599 held-out pairs.

**R3, a learned formal -> spoken rewriter (Gemma-4-E4B LoRA, trained on real speakers' words) against prompted
Sarvam-M: fails its rule, informatively.** It is the closest to real speech (chrF to the speaker's own words 51.3 vs
the formal input 43.9 and prompted Sarvam-M 30.4), never impolite, and nearly as spoken as Sarvam-M by the meter (0.56 vs
0.63). But it learned the transcripts' fillers ("ஆ ஓகே மேம் ..." opens 91% of its rewrites), and it keeps every fact
in only 0.92 of messages (counting digit and Latin runs; 0.97 keep the same digits). Prompted Sarvam-M keeps the facts of
only 0.17 of messages: it rewrites dates and times ("12th October 2026") and switches to Tanglish. R3b retrains on
monologues with the fillers removed: fillers fall to 0.10 and facts rise to 0.94, but the meter's P(spoken) falls to 0.30
(from 0.56): much of what read as spoken was the fillers. **R3c, a student of a fact-keeping teacher, passes:** Sarvam-M,
told to use spoken endings, no fillers and to copy every fact, keeps all facts in only 590 of 2,000 agent messages; a
LoRA trained on those 590 plus the filler-free monologues keeps every fact in all 200 test messages (teacher 0.34) at the
teacher's register (0.52 vs 0.52), with no fillers, and is the closest to real spoken Tamil (chrF +19 over the teacher).
The learned rewriter does what the prompted LLM does not.

**R4a, does text register change delivery? No.** 120 content-matched pairs (a real speaker's spoken sentence and its
formal rewrite), each said in seven voices: the team speaker and three IndicVoices speakers each prompted with a read
and with an extempore clip of their own. A probe on delivery features alone (rate, pauses, pitch movement; AUC 0.86 on
real read vs extempore speech) does not move with the text's register (-0.001 [-0.020, 0.018]) but moves strongly with
the prompt's style (+0.19, and +1.1 syllables per second). For OmniVoice, written-to-spoken rewriting changes the words,
not how they are delivered; a conversational delivery has to come from the prompt. (A self-supervised probe does move
with spoken text, +0.26, because it hears the colloquial words themselves.)

**R4b, the rewriter's own outputs through our frontend and the voice: the same answer.** 200 formal agent messages and
their LoRA rewrites, three Part 2 voices: the rewrites are not delivered more spontaneously (-0.017 [-0.024, -0.009];
-0.028 on the 118 actually rewritten, about 0.16 syllables per second slower), and their words are recovered somewhat
less. Written-to-spoken rewriting is a change of words, not of delivery, for this voice. **R4c** repeats it with R3c's
fact-keeping rewrites: not more spontaneous (-0.017 once the Latin loanwords' syllables are counted; the pre-registered
syllable count, Tamil script only, made it look -0.16), and no loss of intelligibility.
