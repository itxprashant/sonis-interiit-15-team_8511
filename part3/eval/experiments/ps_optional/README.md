# ps_optional: the PS's optional directions for Part 3 (§4 of the directions doc)

Section 4 of `reports/Part 3 improvement and novelty directions.md` (outer repo). Branch
`research/part3-optional-directions` (base `e884002`, the written-form study's head, for its job tools and voices);
R03's grid tools (`eval/experiments/prosody_research/{infill,acoustics,pitch,cut_pitch,measure}.py`,
`frontend/handoff/`) are copied unmodified from `research/part3-audio-prosody` at `2a0063f` and imported, never edited.
Own ledger `outputs/ps_optional/campaign.json` (budget 40 GPU-h, self-set), own cluster folder
`workdir/member_a/member_c_part3_optional/` (voices copied from the written-form study's assets, digests checked).

The PS (`docs/ps.md` §4.6, "Room to go further"): these count under novelty and depth, not under results points, and
"measure what you claim for them with a listening check or an automatic measure". Three directions:

1. **Phoneme-level pronunciation control** (§4.3): a shared sound inventory for Indian languages, so that a user can
   correct a mispronounced name by its sounds.
2. **Fix one word** (§4.1): repair a mispronounced name or brand term in an existing clean recording; regenerate only
   that word so that it fits the voice and recording around it; measure if the word is now correct and if blind
   listeners can find the edit.
3. **Written to spoken** (§4.2): change formal written language into natural spoken language (literary Tamil into
   spoken Tamil), keeping meaning, names, numbers and politeness; compare speech from the changed text with speech from
   the original text, in the same voice.

**Rules kept throughout.** Rules are written here before the audio they judge; a pilot may change the *next* stage's
rule, never its own. Indic-Transcribe (the project's judge) is never a label source or selector. The 57 name reference
recordings, the 50 listening-test replies and the eval set's `test` split are not used. Nothing here enters the frozen
system by default; anything carried is an opt-in with its ablation. No choosing among generations at inference
(`ps.md` §6.3): where several generations exist, they are measurements, not a selection.

**Status (27 Nov 2026).** Results so far, each by the rule written before its audio (details below):

| Stage | Question | Outcome |
|---|---|---|
| V1 | Can the judges hear each contrast in natural speech? | yes for 8 classes (0.92-1.00); nukta: no judge hears it, even balanced (V1b) |
| S1 | Which written form makes the voice say which sound? | a map: native script works; ர/ற never; cross-script voicing yes, aspiration partly; ழ in Hindi only via Latin `zh` |
| S2 | Correcting real names by their sounds through the map | passes both sides (voicing in Tamil replies +0.46/+0.40; ழ in Hindi replies +0.57/+0.84) |
| W3 | Can the hole's length be learned? | yes: -27% median error vs OmniVoice's rule on an unseen voice |
| W1 | Fix a name said wrong in our own reply | primary arm misses W1-a (0.69 / 0.72 like gold); W1-b/c/d pass; the `rate` hole length reaches 0.82 in both (lead) |
| W1c | The same on 160 fresh names, `rate` hole primary | Tamil holds (0.84); Hindi misses W1c-a by 0.02 (0.78); W3b's learned slot best in both (0.85 / 0.87) |
| W1d | Another 160 fresh names, the **learned slot** hole primary | **holds in both pairs** (like gold 0.87 / 0.84; rest, seams, voice kept) |
| W2 | Fix one word in a real studio recording | Hindi holds; Tamil fails (name heard 0.49 vs 0.64; other words -0.025) |
| W2b | The same, fresh sentences, learned slot hole primary | **holds in both** (name heard 0.86 / 0.69 = the TTS re-recording's; rest, seams, voice kept) |
| L1 | Can a listener find the edit? (Hindi, one team listener) | real recordings: **no** (0/24 edits called, cut-paste controls 6/8 caught); our replies: inconclusive by the rule (1/24 called, wrong word; the TTS cut-paste control was too subtle: 0/8); read across the packs (after the rule), the same listener catches crude splices, so no edit was found |
| W6 | Does the infill beat cutting the name out of a regenerated reply? | **Hindi: yes** (name fixed 0.87 vs 0.65 / 0.73); Tamil: as good by the rule (a widened splice 0.91 vs 0.84), but splices leave level steps at their cuts (+4.8 dB vs +0.3) |
| L1b, L2, R5 | Listener packs with rules fixed first: own-reply edits with an other-voice splice control; which-name by ear for S2; native review of the rewrites | built (`slot2_hi`, `sounds_ta`, `rewrite_ta`), unrated |
| W6b | W6 again on fresh names, the level step pre-registered | **level steps confirmed** (splice - infill +1.75 dB hi, +4.37 dB ta); on the name the infill beats a plain splice in Hindi and ties a splice with room |
| W7 | Brand terms (48 Latin brands -> native respelling) | the voice misreads a Latin brand in 42% (hi) / 33% (ta) of replies; **holds in Hindi** (0.95); Tamil 0.75 fails W7-a (the learned hole too short for English clusters) |
| W8 | A Tamil length guard max(slot, rate), on 128 fresh items | **passes** (0.86, +0.05 over the slot); adopted as `fix_word.py`'s default (Tamil guard, Hindi slot) |
| W5b | Fix a name by its sounds in a Hindi reply (ழ via Latin zh) | **holds** (0.37 -> 0.99 J2t, 0.00 -> 0.81 J3): fixing by sounds holds in both directions |
| R6 | Do the rewrites keep meaning and values? (open-LLM judge with controls) | **yes**: meaning 0.99 (teacher 1.00), a value changed 0.01 (0.02); the judge cannot rate politeness (unused) |
| T1 | Does the shipped tool reproduce the measured method? | **yes, both pairs** (0.88 / 0.86 vs the job's 0.87 / 0.84; every word aligned, every sample kept) |
| D1 | Can a detector trained on splices find the infill's edits? | inconclusive by the rule (splice AUC 0.76 / 0.69 < 0.80); the edits score at chance (0.50 / 0.50) |
| D2 | The same with level / spectral steps, on fresh brands | inconclusive by the rule (splices 0.68 / 0.74); edits 0.50 / 0.55 |
| D3 | A detector on WavLM features, on fresh brands | **passes: the edits escape it** (splices 0.83 / 0.82; edits 0.54 / 0.53, as two untouched renderings 0.52) |
| D4 | The WavLM detector on real studio recordings | **passes narrowly** (splices 0.985 / 0.99; edits 0.596 / 0.595 <= 0.60, about what the codec alone leaves: 0.56) |
| W2c | Brand terms in real studio recordings (length policy v2) | **Hindi holds** (heard 0.70 vs TTS re-recording 0.65); Tamil fails W2c-a (heard 0.54 vs 0.68; fc3 1.00; the rest kept) |
| W2d | Undo the codec's colour in a real recording's edited region | fails W2d-1 (nothing changes: 0.595 / 0.598); the codec's trace is not its colour; not adopted |
| W5 | Fix a name **by its sounds** inside an existing reply | **holds** (voicing 0.43 -> 0.97 / 0.44 -> 0.86, as a full regeneration; rest, seams, voice kept) |
| R2 | A spokenness meter that measures register, not topic | yes: AUC 0.996, content-matched pairs 0.952 |
| R3 | A learned formal -> spoken rewriter vs prompted Sarvam-M | fails (facts 0.59; register 0.562 vs 0.625); closer to real speech than either (+7.5 / +21 chrF); fillers in 0.91 |
| R3b | Monologue targets without fillers | fails (facts 0.94; register 0.30): fillers 0.91 -> 0.10, but much of the "spokenness" left with them |
| R3c | A student of a fact-keeping prompted teacher | **passes**: facts 1.00 (teacher 0.34), as spoken as the teacher (0.52), no fillers, closest to real speech |
| R4c | Speech from R3c's text vs the original | R4c-1 fails (not more spontaneous: -0.017 with Latin syllables counted), R4c-2 passes (words recovered as well) |
| R4a | Does spoken-register text change delivery in the same voice? | no (null, by its rule): the prompt sets delivery (+0.19), the text register does not (-0.001 [-0.020, 0.018]) |
| R4b | Speech from the rewriter's text vs the original | fails both rules: no more spontaneous (-0.017; -0.028 on rewritten messages), words recovered less |

Listening packs (`realslot_hi` and `slot_hi` rated by one team listener, see L1; `slot2_hi` (L1b), `sounds_ta` (L2) and the text pack `rewrite_ta` (R5) built 27 Nov; the rest unrated): `outputs/ps_optional/packs/real_{hi,ta}` (find the edit in real recordings), `edit_{hi,ta}` (W1 `rate` edits of our own replies), `slot_{hi,ta}` (W1d learned-slot edits, the method carried forward), `realslot_{hi,ta}` (W2b learned-slot edits of real recordings, 48 clips each); keys `key_*.json` kept apart.


**Using it (the deliverables as tools; each is what the runs above measured, nothing is a default):**
- *Fix one word in a recording* (§4.1): `python -m eval.experiments.ps_optional.fix_word --audio reply.wav --text "<its
  words>" --word 2 --new "<corrected word>" --lang hi --out fixed.wav` (GPU; `--tts`, `--mms` model paths). Every sample
  outside the word's hole is the input's (checked, in the report). `--voice` / `--prompt-audio` condition the refill on
  a voice prompt (our replies, as W1d); without, the recording is its own context (real recordings, as W2b). Latin words
  in the text need `--align-text` (the same words in native script). `--length`: the hole rule (W8).
- *By sounds* (§4.3 x §4.1): `--sounds "t a m i zh s e l v a nn"` instead of `--new`; the S1 map writes the word for the
  reply's language (W5, W5b). To get a name's current sounds: `python -m eval.experiments.ps_optional.correct
  --from-script गौरव --reply ta` (prints the sounds, the corrections the reply's script cannot carry, the chosen form).
- *Before synthesis* (§4.3): `correct.sound_lexicon({"Gaurav": "g au r a v"}, make_name_translit(tl))` as the
  frontend's `name_translit`: names the user gave sounds for are written by the map, every other part as before
  (`test_correct.py` runs it through the frontend's renderer). The map's forms at generation time are S2's measure.
- *Demo* (run `demo_fixword3`, `build.py demo`: two cases per tested path, picked by a hash, not by outcome; length policy
  v2): input / output pairs and the report in `outputs/ps_optional/demo/` (our replies by spelling, Latin brands, by
  sounds in both directions, real studio recordings); every case kept the input outside the hole, about 1 s an edit.
- *Written to spoken* (§4.2): the student rewriter is `r3c_main`'s adapter (`rewriter_job.py generate`); opt-in, off by
  default (our replies are already colloquial).

---

## §4.3 Sound control: which sounds can a written form make this voice say?

**Inventory** (`inventory.py`). One ASCII symbol per sound, close to the Common Label Set of IIT Madras: 12 vowels
(short and long a, i, u; Dravidian short e and o and their long forms; ai, au) and 44 consonants (five places x
voicing x aspiration for stops, nasals, the Tamil ற ழ ள ன, sibilants, and the Hindi nukta fricatives), each with its
features. Renderers write a sound string as `D` Devanagari (Dravidian letters ऎ ऒ ळ ऴ ऱ ऩ for Tamil sounds), `T0`
Tamil letters only, `T1` with Grantha (ஜ ஷ ஸ ஹ ஶ, ஃப, ஃஜ), `T2` T1 plus the superscript digits of Sanskrit in Tamil
script (க² kha, க³ ga, க⁴ gha), `L0` a common romanisation that doubles long vowels (Deepa, Meenal, Tamizh), `L1` ISO
15919 (Bhārat, Aḻaku).

### S1: probe (rules fixed 26 Nov 2026, before any audio)

**Items** (`pairs.py`, `build.py probe`). 9 classes of minimal pairs, 6 items each; one property flipped in one
position: `ASP` voiceless aspiration (pal / phal), `ASPV` voiced aspiration (Barat / Bharat), `VOI` voicing (Kopal /
Gopal), `RET` dental vs retroflex, `VLEN` vowel length, `NUK` nukta fricative vs stop (Zara / Jara), `EO` Dravidian
short vs long e/o, `LIQ` ல / ள / ழ (triples, three pairs each), `RHO` ர / ற. 114 names; real names where they exist,
nonce twins otherwise. Hindi-type classes: ASP, ASPV, VOI, RET, VLEN, NUK. Tamil-type: EO, LIQ, RHO.

**Carriers and forms.** Hindi `नमस्ते {name} जी, आपकी बुकिंग कन्फर्म हो गई है।` with D, L0, L1, T1 (an inline
Tamil-script name); Tamil `வணக்கம் {name}, உங்கள் முன்பதிவு உறுதி செய்யப்பட்டது.` with T0, T1, T2, D (an inline
Devanagari name), L0, L1. A pair whose two members a form writes identically is "not written" by that form (chance by
construction, not synthesised): 549 judged pairs from 815 distinct texts.

**Synthesis.** Voices `member_k_pvcmix` (team speaker), `v3_bn_male_bn`, `v3_gu_female_en` (Part 2 `pvc_mix` prompts), 2
seeds; seed = f(language, form, voice, rep), so both members of a pair share it. OmniVoice package defaults, fp16.

**Judges** (`probe_job.py`). Each chooses which member of a pair a clip says, by the CTC log-likelihood of each
member's spelling over the name's frames (MMS forced alignment of the carrier, padded by 60 ms), or of each whole
transcript:
- `J1` the Hindi IPA phone recogniser `xlsr-ipa-phonemes` (wav2vec2-XLSR fine-tuned on IndicVoices Hindi; IPA tokens
  of the inventory);
- `J2h` MMS-1b-all CTC, `hin` adapter, the members in Devanagari; `J2t` the `tam` adapter, the members in Tamil script;
- `J3` Whisper large-v3, teacher-forced log-likelihood of the whole carrier with each member, carrier language token.
Designated judges: Hindi-type classes J1 + J2h; Tamil-type classes J2t + J3. Others reported.

*J1's token convention (fixed on the smoke run `s1_smoke`, before any S1 audio).* The recogniser's README does not say how
its rule-based G2P wrote र and ह, and its vocabulary has both `r`/`ɾ` and `h`/`ɦ`; on the smoke clips it scored `ɾ`
far below `r` for a plain र. J1 is therefore scored under all four conventions, and the one used is the convention
whose greedy transcripts of V1's natural Hindi speech contain the more frequent symbol for र and for ह (decided on V1,
before S1's accuracies are read).

**V1: judge validity on natural speech** (`--stages validate`, before S1's rule is applied). IndicTTS Hindi and Tamil
studio sentences (both genders), one word per class per sentence changed by one property (aspiration, voicing,
retroflex, vowel length, nukta in Devanagari; ல/ள/ழ, ர/ற, short/long e/o in Tamil script), up to 120 words per class.
Each judge chooses between the real word and its twin over the word's aligned frames (J3: the whole sentence). A
judge is **valid for a class** if it picks the real word in >= 0.85 of >= 60 words. J3's lexical prior (a real word
against a non-word) inflates its V1 score; that is reported, not corrected. A class whose two designated judges are not
both valid is decided by the valid one ("one judge"), or is "unjudged".

**Accuracy.** For a (class, carrier, form) and a valid judge: the share of clips in which the judge picks the member
the text wrote, over items, both members, seeds and voices; per voice as well. 95% CIs by a bootstrap over items
(10,000 resamples, seed 4). A tie counts 0.5; a clip the aligner cannot place counts as missing (reported).

**S1 rule, per (class, carrier, form).**
- **controls**: under every designated valid judge, pooled accuracy >= 0.80 with CI lower bound >= 0.65, and >= 0.70 in
  each voice;
- **partly**: under every designated valid judge, pooled accuracy >= 0.65 with CI lower bound > 0.50;
- **no control**: otherwise. "Not written": the form writes both members the same way.

**Questions fixed before audio.**
- Q-a. In a Tamil sentence, which form (T2, D inline, L0, L1) controls the Hindi-type properties that Tamil script
  cannot write (ASP, ASPV, VOI, NUK)?
- Q-b. In a Hindi sentence, which form (D with Dravidian letters, T1 inline, L1, L0) controls the Tamil-type
  properties (EO, LIQ, RHO)?
- Q-c. Native baselines: Hindi-type classes in the Hindi carrier under D, Tamil-type classes in the Tamil carrier
  under T1. If a native baseline does not control its class, the voice cannot say that property even when written
  natively, and the other forms of that class are reported but not interpreted.
- Q-d (cost, reported): an other-script name's ECAPA cosine to the prompt and Whisper's free transcript of the carrier
  words, against the native form of the same name. Flagged if the cosine drops by more than 0.02.

The map (Q-a to Q-c) is the shared inventory's *renderer*: for a sound string and a carrier, write each property in a
form that controls it. Correcting a name by its sounds (S2) is defined after S1's results.

### V1 result (`s1_v1b`, 1,320 words of IndicTTS speech; `s1_v1` crashed in Tamil on a sentence past Whisper's 448
decoder positions, fixed, rerun whole)

Every designated judge is valid for every class (share of real words chosen over their one-property twin; n = 120,
119 for J3 in Tamil):

| | J1 (IPA) | J2 (MMS) | J3 (Whisper) |
|---|---|---|---|
| ASP / ASPV / VOI | 0.975 / 1.000 / 0.917 | 0.975 / 0.975 / 0.958 | 0.983 / 0.975 / 1.000 |
| RET / VLEN / NUK | 0.992 / 0.950 / 0.933 | 0.992 / 0.925 / 0.983 | 0.992 / 0.925 / 0.942 |
| EO / RHO (Tamil) | - | 0.975 / 0.917 | 0.950 / 0.950 |
| LIQ l-ɭ / l-ɻ / ɭ-ɻ (Tamil) | - | 0.975 / 1.000 / 0.975 | 0.975 / 1.000 / 0.992 |

J1's convention: its greedy transcripts of the Hindi words write र as `r` 187 times and `ɾ` never, ह as `ɦ` 59 times and
`h` 3 times, so J1 uses `r=r,h=ɦ`. (The flipped property never involves र or ह, so V1's J1 accuracy is the same under all
four conventions.)

---

## §4.1 Fix one word: regenerate only the word, inside the recording

**Method** (`edit.py`). The source is a finished OmniVoice grid (8 codebooks x 25 frames a second) and its raw
decode. MMS forced alignment gives the wrong word's frames `[s, e]`; those frames and a margin on each side are emptied
in every codebook, the hole gets the new word's length plus the margins, and the package's own sampler (R03's
`infill.fill`, parity-checked) fills only the empty cells, under the corrected text of the whole reply and the same
voice prompt. The new decode is spliced into the source waveform: every sample before the hole and after it is the
source's own (checked per clip); 20 ms crossfades sit on held frames. Optionally a third row of the batch carries the
wrong text and `log p = c + g (c - u) + h (c - n)` pushes the hole away from it. No training; nothing is chosen among
generations (one edit per arm, each measured).

### W1: names said wrong in our own replies (rules fixed 26 Nov 2026, before any W1 audio except the smoke `w1_smoke`)

**Items** (`build.py fixword`, `inputs/fixword_w1.jsonl`). 200 Aksharantar Indian-origin names with their gold native
spelling G (the written-form study's N1/N2 lists; Hindi from N2's pool, Tamil from N1's), each with one wrong form W:
`lat` (Hindi, 40) the Latin name, read the voice's own way; `xlit` (40 Hindi, 40 Tamil) IndicXlit's top choice where it
differs from gold; `flip` (40 + 40) the gold spelling with one property changed (Hindi: aspiration, voicing, length,
retroflex; Tamil: ல/ள/ழ, ர/ற, short/long e/o). Each name sits in one of three reply carriers per language (name early,
middle or late). Voices `member_k_pvcmix`, `v3_bn_male_bn`, `v3_gu_female_en`; one seed per (item, voice), shared by every
arm.

**Arms.** `src` the reply with W (the existing recording); `regen` the whole reply generated again with G under the same
seed (re-recording: the control); edits of `src`: `rule` (**primary**: margin 3 frames, the hole's word length = W's
aligned frames x weight(G) / weight(W) by OmniVoice's own per-character duration weights), `same` (W's frames), `rate`
(weight(G) x the reply's frames per weight), `rule_neg` (rule + the wrong-text row, h = 1), `wide` (rule, margin 6
frames), `ident` (refilled with W itself: the edit's footprint when nothing should change).

**Measures** (`fixword_job.py measure`, every clip's raw decode at 16 kHz). The name's frames by MMS alignment to the
gold text; `gop_gold`, `gop_wrong`: MMS GOP of G and of W's native spelling (a Latin W: IndicXlit's top choice) over
them; `like_gold` (the written-form study's N1 rule): `gop_gold(clip) >= gop_gold(regen) - 0.25`, same item and voice;
`fc2` MMS chooses G over W; `fc3` Whisper's teacher-forced likelihood prefers the gold reply over the wrong one; `fc1`
(Hindi) the IPA recogniser prefers G (convention `r=r,h=ɦ`). Whisper's free transcript (the carrier's other words).
ECAPA cosine of the name's region (+/- 0.5 s) and of the clip to the prompt. At the edit's two cuts (src: the same
places, regen: the name's own edges): pitch jump (semitones, 80 ms of voiced pitch each side), loudness jump (dB, 40 ms)
and the log-mel change z-score. A blind edit finder: the three largest log-mel change z-scores of the clip.

**Broken units.** A unit (item, voice) is broken if its source is not spoken like gold: `gop_gold(src) < gop_gold(regen)
- 0.25`. Decided from `src` and `regen` alone; every W1 rule is over broken units, CIs by a bootstrap over items.

**W1 rule, per pair.**
- **W1-a (the word is now correct):** `rule` is like gold in >= 0.80 of broken units with CI lower bound >= 0.65, and its
  `fc3` rate is at least `regen`'s minus 0.10.
- **W1-b (the rest is kept):** every edit keeps the source's samples outside the hole, and Whisper recovers the
  carrier's other words in `rule` at least as often as in `src` minus 0.02.
- **W1-c (seams):** the median over both cuts of [pitch jump in `rule` - pitch jump in `src` at the same place] is at most
  0.5 semitones.
- **W1-d (voice):** mean name-region ECAPA cosine of `rule` >= that of `regen` - 0.02.
- **Fix one word holds (automatically measured) in a pair** if W1-a to W1-d pass.

Reported without a rule: every arm's rates by kind and carrier position, paired differences against `rule` (CIs),
`ident`'s footprint, loudness and spectral jumps, the blind finder's hit rate (its top peak within the edited region,
against the same region of `src`), and the time an edit takes against a regenerated reply. The blind find-the-edit
listening test (the PS's measure) is built from these clips after W1 (packs with untouched and cut-and-paste controls).

### W3: a learned length for the hole (rules fixed 26 Nov 2026, before the fit)

The fitted models, `inputs/duration_w3.pkl` and `inputs/duration_w3b.pkl`, learn from audio that OmniVoice rendered through its
Higgs Audio v2 codec, so under the Boson Higgs Audio 2 Community License (section 1.b.i) they are named "Higgs Audio 2 Duration
Model W3" and "Higgs Audio 2 Duration Model W3b" (notices: `NOTICE` section 4 at this folder's root).

`duration.py`. The hole must have the new word's length as this voice would say it in this place. Two rules: the word's
OmniVoice duration weight x the reply's average seconds per weight (`rule_clip`), or x the measured rate of its three
neighbours on each side (`rule_local`). The learned model: gradient-boosted trees on the log of a word's aligned
duration, from the word's text (OmniVoice weight, characters, vowels, script, punctuation after, capitals, position)
and the two measured rates. Data: the written-form study's runs E1, E2 and C1 (about 21,000 replies; MMS word
alignments of five Part 2 voices and FLEURS). `v3_gu_male_en` and FLEURS are never trained on; replies split 80/20 by a
hash of the reply id.

- **W3 passes** if, on held-out replies in the held-out voice `v3_gu_male_en`, the model's median absolute error is at
  least 20% below the better rule's, with a bootstrap CI (over replies) of that gain above 0. If it passes, a W1
  follow-up round adds the arm `learned` (the hole = the model's duration for the gold word); if not, the report says
  OmniVoice's own weights already give the hole's length.

---

## §4.2 Written to spoken

**Demand** (the directions doc): our own Tamil-English replies are already colloquial (உங்க in 29 of 50 contributed
replies, உங்கள் in none), so a rewriter is an optional mode, off by default, and the study's main question is the PS's
comparison: does speech from spoken-register text differ from speech from the formal original, in the same voice?

**Data** (`register_data.py`, rules for its use fixed 26 Nov 2026 before any of it was read). IndicVoices Tamil (the
shared copy's train parquets): 6,000 utterances of the Extempore and Conversation scenarios (spoken Tamil, verbatim
transcripts of real speakers) and 6,000 of the Read scenario (written text read aloud), 6-30 words, Tamil script, at most
4 per speaker. Back-translation pairs: Sarvam-M (open, greedy, no thinking, vLLM) rewrites 3,000 spoken sentences in
formal written Tamil, keeping meaning, names, numbers and politeness: the formal side is machine-written, the spoken
side is human. 400 formal Tamil agent messages with given facts (five domains) are the rewriter's test inputs. Every
prompt, the model digest and the settings are in the run's `report.json` (data manifest row).

### R2: a spokenness meter (rules fixed before the data is read)

MuRIL (frozen, mean-pooled last layer) + logistic regression, spoken (Extempore / Conversation transcripts) vs written
(Read prompts), speakers split 80/20 by a hash of the speaker id. It must measure register, not topic: the content-
matched back-translation pairs of held-out speakers (human spoken vs its formal rewrite) test that.
- **R2 passes** if AUC >= 0.90 on held-out speakers' sentences and the meter scores the spoken side above its formal
  rewrite in >= 0.85 of held-out pairs. Then it is the rewriter's spokenness measure and the gate of R3; otherwise
  spokenness is reported by marker counts only.

### R2 result (`r2_main`, meter stage): passes

AUC 0.996 on held-out speakers (2,466 sentences; 9,534 to train); on 599 held-out content-matched pairs the speaker's own
spoken sentence scores above its formal rewrite in 0.952 (rule: >= 0.85); mean P(spoken) 0.976 for the spoken side and
0.470 for the rewrites (Sarvam-M's rewrites keep some spoken forms: இப்போ, நம்மளால). The meter is R3's measure of register.

### R4a: does text register change delivery? (rules fixed before any of its audio)

Content-matched pairs from held-out speakers (human spoken sentence, its formal rewrite), 120 pairs, synthesised in the
same voice with the same seed. 2 x 2: text register (spoken, formal) x prompt style (a Read clip vs an Extempore clip of
the same IndicVoices speaker; 3 speakers), plus the team speaker's Part 2 `pvc_mix` prompt (read style) as a fifth
voice. Measures (automatic): speaking rate (syllables per second of speech), pauses per second, F0 range (semitones,
5th-95th percentile), and a spontaneity probe: logistic regression on *delivery* features only (articulation rate,
pause rate and mean pause length, F0 s.d., range and slope, level s.d.) trained to tell IndicVoices Tamil Extempore from
Read clips (speakers disjoint from the prompts' speakers; its own held-out AUC reported). A probe on self-supervised
features (WavLM-large, mean and s.d. of a middle layer) is reported beside it but is not used by the rule: such
features carry the words, so spoken-register words alone would move it (amended before any R4a data existed). Whisper
and MMS (tam, greedy) word recovery against each clip's own text (intelligibility).
- **R4a-1 (register moves delivery):** in the Part 2 voice and in each prompt style, spoken - formal on the probe's
  P(extempore), paired by sentence, has a CI above 0 (bootstrap over sentences), and the effect has the same sign in both
  prompt styles.
- **R4a-2 (prompt dominates):** reported: the Extempore - Read prompt difference against the text-register difference.
- **R4a-3 (cost):** intelligibility of spoken-register text is not lower than formal by more than 0.03 (word recovery).
A null R4a-1 ("the prompt sets the delivery, the text register does not") is reported as the result.

### W2: one word of a real studio recording (rules fixed 26 Nov 2026, before any W2 audio)

`realedit_job.py`. The PS asks for "an existing clean recording": per language, 60 IndicTTS studio sentences (6-14
words, 3-9 s, both genders; first parquet file, seed 4), one word (not the first or last, >= 3 letters) replaced by an
Aksharantar Indian-origin name Y (`build.py realedit`). The recording is encoded by OmniVoice's codec, the word's
frames +/- 3 are emptied and refilled under the new sentence, and the new region goes back into the *original*
waveform. Arms: `noref` (**primary**: no prompt, the recording's own frames are the only context; the hole by
OmniVoice's weights), `noref_learned` (the hole by W3's model), `ref` (another sentence of the same speaker as the
prompt), `noref_full` (the whole edited grid decoded: every sample through the codec), `codec` (the original encoded
and decoded, nothing edited: the trace of the codec alone), `tts` (the whole new sentence generated from the prompt:
re-recording by TTS).

Measures: `fc3` Whisper's teacher-forced likelihood prefers the new sentence; `new_heard` Y in Whisper's free transcript
(sound key); `fc2` MMS prefers Y over the old word on the word's frames; the other words recovered; WavLM-SV (the PS's
speaker model) and ECAPA cosine of the word's region (+/- 0.5 s) and of the clip to the original recording; pitch,
loudness and spectral jumps at the cuts against the original at the same places; the blind spectral finder.

- **W2-a (the new word is said):** `noref`'s `fc3` >= 0.80 with CI lower bound >= 0.65, and its `new_heard` >= `tts`'s
  minus 0.10.
- **W2-b (the rest is the recording):** every splice keeps the original's samples outside the hole, and the other words
  are recovered in `noref` at least as often as in the original minus 0.02.
- **W2-c (seams):** median [pitch jump in `noref` - in the original at the same place] <= 0.5 semitones.
- **W2-d (voice):** mean WavLM-SV cosine of the word's region in `noref` >= that of the `codec` control's minus 0.02.
- **Fix one word holds on real recordings (automatic)** in a language if W2-a to W2-d pass. Reported: `noref_learned`,
  `ref`, `noref_full` against `noref`; the finder on edits, originals and codec controls. Listening packs follow (edited,
  untouched originals, codec-only originals, cut-and-paste controls).

### R3: a learned rewriter, formal -> spoken Tamil (rules fixed 26 Nov 2026, before any training)

`rewriter_job.py`. Gemma-4-E4B-it (the frontend's fallback base) + LoRA r=16 on the text tower, trained on the
back-translation pairs of the train-fold speakers (input: Sarvam-M's formal rewrite; target: the speaker's own spoken
words), length ratio 0.6-1.7; 20% of the pairs get a fact clause appended to both sides from eight hand-written formal /
spoken templates (amounts, dates, times, PNR, application numbers, phone numbers, Dr. + name), so the model learns to copy
facts verbatim; early stopping on 5% of the train-fold speakers. A rewrite that loses a fact is replaced by its input
at run time (the fallback rate is reported; the rule below reads the rewrites *before* that fallback).

Test sets: `agent` (the 200 formal agent messages with ids 200-399) and `heldout` (120
formal rewrites of held-out speakers' sentences, the speaker's own words as the reference). Systems: `lora`;
`prompted` (Sarvam-M asked the same instruction zero-shot: the PS's prompted-LLM comparison); `rules` (19 hand-written
word and suffix substitutions); `identity`.

*Amended before any training (26 Nov, after reading the generated messages):* Sarvam-M wrote the given facts' labels in
Tamil (`account ending` -> கணக்கு, `Dr.` -> டாக்டர், `AM` -> காலை, names in Tamil script), so only 86 of 400 messages
contain every given string verbatim. A message's facts are therefore its *anchors*: every token with a digit, a Latin
letter or ₹; "keeps every fact" means every anchor of the input is in the output.

- **R3 passes** if, on `agent`: `lora` keeps every fact verbatim in >= 0.98 of messages, has no impolite form
  (நீ / உன் ...), and its mean meter P(spoken) is >= `identity`'s + 0.30 and >= `prompted`'s - 0.05; and, on `heldout`,
  its chrF to the speaker's own words beats `identity`'s with a bootstrap CI above 0 and is >= `prompted`'s - 2.
  Otherwise the report says which part fails (facts, politeness, register, closeness to real speech).
- Native review packs (meaning kept, sounds spoken, politeness) are built for `lora` and `prompted`; unrated packs
  carry no claim.

### S1 result (`s1_member_k`, `s1_bn`, `s1_gu`: 4,890 clips, all aligned; `score.py s1`, `outputs/ps_optional/s1_report.json`)

Pooled accuracy under the two designated judges (Hindi-type J1 / J2h, Tamil-type J2t / J3), verdict by the S1 rule
(**C** controls, **p** partly, - no control, blank: not written by that form):

| Hindi carrier | D | L0 | L1 | T1 (inline Tamil) |
|---|---|---|---|---|
| ASP | 0.97/0.99 **C** | 0.88/0.89 **C** | 0.86/0.89 **C** | |
| ASPV | 0.90/0.89 **C** | 0.76/0.78 p | 0.86/0.86 **C** | |
| VOI | 0.99/1.00 **C** | 0.99/1.00 **C** | 0.99/1.00 **C** | (1 pair) |
| RET | 1.00/1.00 **C** | | 0.68/0.69 - | 0.90/0.99 **C** |
| VLEN | 0.82/0.96 **C** | 0.67/0.75 p | 0.72/0.82 p | 0.92/0.99 **C** |
| EO | 0.62/0.57 - | | 0.56/0.56 - | 0.80/0.64 - |
| ல-ள | 0.94/0.65 - | | 0.57/0.53 - | 0.85/0.64 - |
| ல-ழ | 0.92/0.62 - | 0.96/0.83 **C** | 0.51/0.50 - | 0.96/0.71 p |
| ள-ழ | 0.64/0.61 - | 0.76/0.76 p | 0.42/0.50 - | 0.67/0.62 - |
| ர-ற | 0.50/0.47 - | | 0.50/0.44 - | 0.51/0.51 - |

| Tamil carrier | T0 | T1 | T2 (superscripts) | D (inline Devanagari) | L0 | L1 |
|---|---|---|---|---|---|---|
| ASP | | | 0.50/0.54 - | 0.82/0.71 p | 0.64/0.61 - | 0.71/0.61 - |
| ASPV | | | 0.43/0.44 - | 0.79/0.64 - | 0.57/0.54 - | 0.67/0.57 - |
| VOI | | (1 pair) | 0.52/0.45 - | 0.97/0.89 **C** | 1.00/0.97 **C** | 0.99/0.93 **C** |
| RET | 0.83/0.88 **C** | 0.83/0.88 **C** | 0.85/0.83 **C** | 0.86/0.86 **C** | | 0.65/0.61 - |
| VLEN | 0.82/0.82 **C** | 0.83/0.82 **C** | 0.81/0.79 p | 0.81/0.79 p | 0.61/0.62 - | 0.64/0.69 - |
| EO | 0.93/0.90 **C** | 0.96/0.92 **C** | 0.99/0.92 **C** | 0.82/0.83 **C** | | 0.76/0.69 p |
| ல-ள | 0.67/0.78 p | 0.67/0.78 p | 0.67/0.78 p | 0.71/0.85 p | | 0.51/0.50 - |
| ல-ழ | 0.93/0.96 **C** | 0.93/0.96 **C** | 0.93/0.96 **C** | 0.74/0.74 p | 0.72/0.79 p | 0.50/0.51 - |
| ள-ழ | 0.68/0.81 p | 0.68/0.81 p | 0.68/0.81 p | 0.47/0.76 - | 0.91/0.70 p | 0.31/0.44 - |
| ர-ற | 0.54/0.53 - | 0.54/0.53 - | 0.54/0.53 - | 0.50/0.49 - | | 0.46/0.49 - |

Answers to the questions fixed before audio:
- **Q-c (native baselines).** Devanagari in a Hindi sentence controls aspiration, voicing, retroflex and length; Tamil
  script in a Tamil sentence controls retroflex, length, short/long e/o and ல/ழ, only partly ல/ள and ள/ழ, and **not ர/ற**:
  the voice says ர and ற alike even when they are written natively (most modern spoken Tamil merges them too), so the
  other forms of ர/ற, and the partial liquids, are reported, not interpreted.
- **Q-a (Tamil sentence, Hindi sounds).** Voicing is controlled by an inline Devanagari name (0.97/0.89) or a Latin one
  (L0 1.00/0.97); aspiration only partly, and only by inline Devanagari (0.82/0.71; voiced aspirates 0.79/0.64 miss
  "partly"). The superscript digits of Sanskrit-in-Tamil (T2) do nothing for voicing or aspiration (0.43-0.54).
- **Q-b (Hindi sentence, Tamil sounds).** ழ is controlled only by the Latin spelling `zh` (L0 0.96/0.83; inline Tamil
  partly); Devanagari's ऴ, ळ, ऎ / ऒ do not work (J2t hears ऴ vs ल, Whisper does not). Short/long e/o and ல/ள are not
  controllable in a Hindi sentence by any form tried.
- **Q-d (cost).** No voice cost of an other-script name: ECAPA to the prompt, Tamil carrier D 0.770 vs T0 0.765 / T1
  0.776; Hindi carrier T1 0.823 vs D 0.815 (all within 0.02).

**NUK is unjudged (found after the rule was applied).** Every judge scores 0.50 on the nukta class in every form
because it always prefers the plain stop. V1 had passed the judges for NUK at 0.93-0.98, but V1's nukta words were
unbalanced: 110 of its 120 real words were the *plain* form. On the 10 real words that carry a nukta, J1 picks them 2/10,
J3 3/10, J2 8/10. V1's rule (>= 0.85 of >= 60 words) did not require both directions; every other class passes in both
directions (>= 0.81 each way; checked the same day). So the nukta row says nothing about the voice. (Whisper's and J1's
greedy transcripts do write फरीद, जरा, कादिर for the nukta spellings; with biased judges that is not evidence.)

### S2: correcting real names by their sounds (rules fixed 26 Nov 2026, before any S2 audio)

The S1 map is the shared inventory's renderer: for a sound string and a reply language, write each property in a form
that the voice obeys. S2 tests it on real names whose sounds the reply's own script cannot write (`build.py s2`):
- **Tamil reply, Hindi names:** 60 Aksharantar Indian-origin names (test split, gold Devanagari, not in the N1/N2 lists)
  with a voiced or aspirated stop, their sounds parsed from the gold (`inventory.deva_symbols`, Hindi schwa deletion),
  in the three W1 Tamil reply carriers. Forms: `T1` the sounds in Tamil script (what a Tamil reply writes today), `D`
  inline Devanagari (the map's choice for voicing and aspiration), `L0` Latin. Judged pairs: the name against each
  one-property twin (each aspirated stop deaspirated, `ASP`; each voiced stop devoiced, `VOI`), J1 + J2h.
- **Hindi reply, Tamil names with ழ:** Aksharantar's Tamil named entities have ழ in 2 of 1,216, so 24 common Tamil
  names with ழ (hand-listed: Azhagu, Tamizhselvan, Ezhil, Pazhani, Kuzhali, Yazhini ...), sounds parsed from the Tamil
  spelling (`inventory.tamil_symbols`, Tamil stop allophony), in the three W1 Hindi carriers. Forms: `Dl` the usual Hindi
  spelling (ழ as ल), `L0` Latin with `zh` (the map's choice), `T1` the Tamil spelling inline. Judged pairs: the name
  against its twin with each ழ as ல, J2t + J3.
Voices `member_k_pvcmix`, `v3_bn_male_bn`, `v3_gu_female_en`, one seed. Per (side, form, class): accuracy as in S1 (the
judge prefers the name's own sounds over the twin's), CI by a bootstrap over names.
- **S2-a (Tamil reply):** `D` - `T1` on VOI >= +0.15 with CI above 0 under both judges; ASP reported.
- **S2-b (Hindi reply):** `L0` - `Dl` on ZH >= +0.15 with CI above 0 under both judges.
- **Cost (reported):** ECAPA to the prompt and Whisper's recovery of the carrier's other words, per form.
If S2-a and S2-b pass, correcting a name by its sounds works through the map for these properties; the properties S1
found uncontrollable (ர/ற; ல/ள and short e/o in Hindi replies; aspiration in Tamil replies beyond partial) are the
limits, which only a voice fine-tuned on the inventory's labels could lift.

### R4b: speech from the rewriter's text against speech from the original (rules fixed 26 Nov 2026, before its audio)

`register_job.py --stages agent_tts,agent_measure --rewrite-run r3_main --probe-run r2_main`. The 200 formal agent
messages of R3's `agent` test set, three versions each: the original (`identity`), the LoRA rewrite (`lora`; a rewrite
that lost an anchor falls back to the original, as at run time) and the prompted Sarvam-M rewrite (`prompted`). Each is
read by the rules-only frontend (rule labels, IndicXlit + MuRIL rerank, the regex readers: digits and amounts become
words) and synthesised in `member_k_pvcmix`, `v3_bn_male_bn`, `v3_gu_female_en`, one seed per (message, voice) shared by
the three versions. Measures as R4a (delivery features, the delivery probe's P(extempore), Whisper and MMS word recovery
against the frontend's text).
- **R4b-1 (spoken text sounds more spontaneous):** `lora` - `identity` on the delivery probe's P(extempore), paired by
  message, CI above 0, in the team speaker's voice and pooled over the three voices.
- **R4b-2 (no intelligibility cost):** word recovery of `lora` >= `identity`'s - 0.03 (pooled, both recognisers).
- Reported: `prompted` - `identity`, every delivery feature, durations, the fallback rate.

### W2 result (`w2_main`: 95 sentences aligned, 56 Hindi / 39 Tamil (others outside 3-9 s or unaligned); 570 edits;
`score.py w2`, `outputs/ps_optional/w2_report.json`)

| | fc3 | MMS prefers Y | Y in Whisper's words | other words | WavLM-SV region | WavLM-SV clip |
|---|---|---|---|---|---|---|
| hi original | 0.00 | 0.00 | 0.04 | 0.884 | 0.962 | 1.000 |
| hi codec only | 0.00 | 0.00 | 0.04 | 0.885 | 0.952 | 0.991 |
| **hi noref** | **0.98 [0.95, 1.00]** | 1.00 | **0.75** | **0.881** | **0.941** | 0.993 |
| hi noref_learned | 1.00 | 1.00 | 0.77 | 0.880 | 0.942 | 0.994 |
| hi ref | 0.98 | 1.00 | 0.70 | 0.875 | 0.940 | 0.994 |
| hi noref_full | 0.98 | 0.98 | 0.73 | 0.876 | 0.937 | 0.987 |
| hi tts (re-record) | 1.00 | 1.00 | 0.82 | 0.905 | 0.935 | 0.971 |
| ta original | 0.00 | 0.03 | 0.00 | 0.806 | 0.949 | 1.000 |
| ta codec only | 0.00 | 0.03 | 0.00 | 0.790 | 0.947 | 0.988 |
| **ta noref** | **0.92 [0.82, 1.00]** | 1.00 | **0.49** | **0.781** | **0.940** | 0.997 |
| ta noref_learned | 0.97 | 1.00 | 0.54 | 0.775 | 0.940 | 0.997 |
| ta ref | 0.92 | 1.00 | 0.49 | 0.792 | 0.940 | 0.996 |
| ta noref_full | 0.92 | 0.97 | 0.49 | 0.772 | 0.938 | 0.986 |
| ta tts (re-record) | 1.00 | 1.00 | 0.64 | 0.837 | 0.933 | 0.974 |

- **Hindi: fix one word holds on real recordings** (W2-a: fc3 0.98, Y heard 0.75 vs TTS 0.82; W2-b: every splice keeps
  the original's samples outside the hole, other words 0.881 vs 0.884; W2-c: pitch jump vs the original at the same
  places, median -0.02 semitones; W2-d: region 0.941 vs the codec control's 0.952).
- **Tamil: does not hold.** W2-a fails on Y heard (0.49 vs the TTS re-recording's 0.64; Whisper's Tamil is weak on
  names in either clip), W2-b by 0.005 (other words 0.781 vs 0.806 - 0.02). Seams (median +0.05 st) and voice (0.940 vs
  0.947) pass.
- The whole clip stays closer to the original speaker after an edit (0.993-0.997) than after a codec pass (0.988-0.991)
  or a TTS re-recording (0.971-0.974): only the hole goes through the codec.
- Reported: W3's learned length (`noref_learned`) hears Y slightly more often (hi 0.77, ta 0.54 vs 0.75 / 0.49), within
  the CIs. A prompt of the same speaker (`ref`) adds nothing. Decoding the whole edited grid (`noref_full`) costs
  speaker similarity (0.987 vs 0.993).
- The blind spectral finder does not find the edits: its top peak falls in the edited region in 0.18 (hi) / 0.05 (ta)
  of edits against 0.14 / 0.23 of the originals' same region.

### S2 result (`s2_main`: 756 clips, all aligned; `score.py s2`, `outputs/ps_optional/s2_report.json`): passes

| side, property | form | J1 / J2h or J2t / J3 | names |
|---|---|---|---|
| Tamil reply, voicing | T1 (Tamil script) | 0.505 / 0.490 | 53 |
| | **D (inline Devanagari)** | **0.985 / 0.877** | 53 |
| | L0 (Latin) | 0.971 / 0.833 | 53 |
| Tamil reply, aspiration | T1 | 0.200 / 0.422 | 14 |
| | D | 0.733 / 0.667 | 14 |
| | L0 | 0.533 / 0.644 | 14 |
| Hindi reply, ழ | Dl (usual Hindi spelling, ल) | 0.307 / 0.000 | 24 |
| | **L0 (Latin `zh`)** | **0.893 / 0.840** | 24 |
| | T1 (inline Tamil) | 0.960 / 0.333 | 24 |

- **S2-a passes:** D - T1 on voicing +0.464 [0.363, 0.566] (J1), +0.398 [0.281, 0.510] (J2h). Written in Tamil script, a
  Hindi name's voicing is chance: the voice picks k or g at random. Aspiration (reported): D - T1 +0.524 [0.310, 0.714]
  / +0.238 [0.095, 0.405]; even inline Devanagari carries it only in about 0.7 of names (S1's "partly").
- **S2-b passes:** L0 - Dl on ழ +0.569 [0.444, 0.694] (J2t), +0.840 [0.708, 0.944] (J3). Inline Tamil script is heard as
  ழ by MMS (0.96) but not by Whisper (0.33), as in S1 ("partly").
- No cost: ECAPA to the prompt 0.821-0.849, every form within 0.01 of the reply's own script.

So a user can correct a name by its sounds for these properties: `correct.py` writes the sound string in the form the
map chooses, and the voice says the property as intended. The limits stay as S1 found them (ர/ற; ல/ள and short e/o in a
Hindi reply; aspiration in a Tamil reply only partly): a written form cannot reach them with this voice.

### W1 result (`w1_{member_k,bn,gu}` + learned arm `w1l_*`: 4,800 clips measured; `score.py w1`, `outputs/ps_optional/w1_report.json`)

Broken units: Hindi 118 of 360 (xlit 48, lat 39, flip 31), Tamil 60 of 240 (xlit 50, flip 10: one changed property rarely
moves the gold GOP by 0.25). Rates over broken units, CIs over items:

| arm | hole (x wrong word's aligned frames) | hi like gold | hi fc3 | ta like gold | ta fc3 |
|---|---|---|---|---|---|
| src | - | 0.00 | 0.25 | 0.00 | 0.08 |
| regen (new seed, whole reply) | - | 1.00 (reference) | 0.94 | 1.00 (reference) | 0.88 |
| **rule (primary)** | 1.00 | **0.69 [0.61, 0.78]** | 0.92 | **0.72 [0.59, 0.82]** | 0.87 |
| same | 1.00 | 0.74 | 0.93 | 0.68 | 0.87 |
| rate | 1.37 | 0.82 [0.76, 0.89] | 0.94 | 0.82 [0.71, 0.91] | 0.83 |
| rule_neg | 1.00 | 0.71 | 0.93 | 0.70 | 0.90 |
| wide (6-frame margin) | 1.00 | 0.69 | 0.92 | 0.70 | 0.90 |
| learned (W3) | 0.85 | 0.57 [0.46, 0.67] | 0.93 | 0.45 [0.29, 0.60] | 0.83 |
| ident (refilled with W) | 1.00 | 0.24 | 0.25 | 0.12 | 0.05 |

- **W1-a fails in both pairs** (the primary `rule` is under 0.80); its fc3 is within 0.10 of `regen`'s (0.92 vs 0.94,
  0.87 vs 0.88). **W1-b, W1-c, W1-d pass in both:** every edit keeps the source's samples outside the hole; the other
  words are recovered as in the source (0.88 / 0.88); pitch jumps at the cuts minus the source's at the same places,
  median -0.02 (hi) / -0.03 (ta) semitones; name-region ECAPA as `regen`'s (0.68 / 0.66-0.67).
- **The hole's length decides it** (reported, not a rule): like gold rises with the hole: learned 0.85x (0.57 / 0.45) <
  same / rule 1.00x (0.69-0.74) < rate 1.37x (0.82 / 0.82). `rate` - `rule`: +0.127 [0.032, 0.229] (hi), +0.100
  [0.016, 0.200] (ta). The aligned span (MMS CTC) is the word's core, shorter than the word as spoken; a hole of that size
  squeezes the new word. W3's model predicts exactly that span (its -27% error is real) and so gives the worst holes:
  it learned the wrong quantity. `rule_neg` (the wrong text as a negative row) and a wider margin add nothing.
- `ident` (the same frames refilled with the wrong text) is like gold in 0.24 / 0.12: regeneration alone fixes a few;
  the corrected text does the rest.
- The blind spectral finder does not find the edits (hi `rule` 0.08 vs the source's same region 0.09; ta 0.02 vs 0.12).
- Cost: an edit takes as long as a whole new reply (1.09 vs 1.09 s in Hindi): 32 passes over the whole grid.

Next (rules below, written before its audio): retarget the learned length to the word's *slot* (W3b), and confirm on
fresh names with `rate` as the primary arm (W1c).

### W3b: the learned length, retargeted to the word's slot (rules fixed 26 Nov 2026, before the fit)

W1 showed that the hole must hold the word as spoken, not its CTC core. W3b's target is the word's *slot*: from the
midpoint of the gap before the word to the midpoint of the gap after it (the first and last words keep their own edges),
with the neighbours' rates measured on slots too; same data, features, splits and model as W3 (`duration.py build|train
--target slot`). At edit time the new word's slot is predicted from the source's own alignment (the old word's span stays
in place for the neighbours' slots).
- **W3b passes** if, on held-out replies in the held-out voice, its median absolute error on slots is >= 20% below the
  better rule's (slot rules: weight x the reply's seconds per weight, or x the neighbours' slot rate), CI above 0. Its
  use in an edit is tested in W1c as the arm `learned_slot`, whatever W3b's error result.

### W1c: confirmation on fresh names, the `rate` hole as primary (rules fixed 26 Nov 2026, before any W1c audio)

W3b result first (`duration.py --target slot`, fit before W1c): on held-out replies of the held-out voice the slot
model's median error is 116.8 ms against 160.5 ms for the better rule (-27.2% [-23.9, -30.2]): **W3b passes.**

Items (`build.py fixword-c`, `inputs/fixword_w1c.jsonl`): 160 names never used in W1: Hindi from N2's list (40 `xlit`,
40 `lat`), Tamil from Aksharantar's test named entities outside N1/N2 (80 `xlit`; IndicXlit beam-8 in run `w1c_xlit2`:
169 of 300 top choices differ from gold). Same carriers, voices, seeds and measures as W1. Arms: `src`, `regen`, **`rate`
(primary**: the hole's word length = weight(G) x the source's frames per weight), `rule` (W1's primary, for the
replication of the difference), `learned_slot` (W3b's predicted slot of the gold word).
- **W1c-a..d:** W1's four rules with `rate` in place of `rule`, per pair, over broken units.
- **Fix one word holds on our own replies (automatic)** in a pair if W1c-a to W1c-d pass.
- Reported: `rate` - `rule` (does W1's difference replicate: CI above 0), `learned_slot` - `rate`.

### R3 result (`r3_main` + resumed `r3_main_b`: the prompted stage first failed because the trained model still held
the GPU, 59 of 79 GB, when vLLM started; `score.py r3`, `outputs/ps_optional/r3_report.json`): **fails**

| `agent` (200 formal messages) | P(spoken) | facts kept (R3's tokens) | facts kept (digit/Latin runs) | impolite | fillers added |
|---|---|---|---|---|---|
| identity | 0.000 | 1.000 | 1.000 | 0 | 0.00 |
| rules | 0.010 | 1.000 | - | 0 | - |
| **lora** | **0.562** | **0.590** | 0.915 | 0 | **0.91** |
| prompted (Sarvam-M) | 0.625 | 0.055 | 0.165 | 0 | 0.03 |

| `heldout` (120 sentences) | P(spoken) | chrF to the speaker's own words |
|---|---|---|
| identity | 0.444 | 43.9 |
| rules | 0.484 | 44.1 |
| **lora** | 0.896 | **51.3** (+7.5 [5.5, 9.4] vs identity; +21.0 [17.9, 24.2] vs prompted) |
| prompted | 0.898 | 30.4 |

- R3's parts: facts **fail** (0.59 < 0.98); politeness **passes** (no நீ / உன் anywhere); register **fails** by 0.013
  (0.562 vs prompted 0.625 - 0.05); closeness to real speech **passes** (chrF CI above 0 and above prompted).
- Found on reading the outputs (after the rule): R3's fact definition counts a number with a Tamil suffix glued on
  (`9803347072க்கான`) as lost when the rewrite separates it; counting digit / Latin runs, `lora` keeps 0.915 (still
  under 0.98; its digits are identical in 0.97 of messages) and prompted Sarvam-M 0.165 (it rewrites dates and times
  as "12th October 2026", "morning 7:00 AM", and answers in Tanglish: "fund maturity date", "check பண்ணிட்டு").
- The LoRA rewriter learned the conversation transcripts' **fillers**: "ஆ ஓகே மேம் வணக்கம் மேம் ..." opens 91% of
  its rewrites, and some add content ("thank you for your advance call"). Spoken register, learned from transcribed
  speech, comes with disfluencies an agent should not say.

### R3b: monologue targets without fillers (rules fixed 26 Nov 2026, before R3b's training)

Same as R3 but the training targets are Extempore utterances only (no Conversation) with standalone fillers removed
(ஆ, ஆமா, ஓகே, மேம், மேடம், சார், அதாவது, ம்ம்); facts are digit / Latin / ₹ runs (`fact_runs`); prompted outputs reused from
`r3_main` (same test sets). **R3b passes** if, on `agent`: facts kept (runs) >= 0.98, no impolite form, fillers added in
<= 0.10, P(spoken) >= identity + 0.30 and >= prompted - 0.05; on `heldout`: chrF to the speaker's words above
identity's (CI above 0) and >= prompted's - 2.

### R4a result (`r2_main`: 1,680 clips; `score.py r4`, `outputs/ps_optional/r4_report.json`): **null**

The probe first: on held-out IndicVoices speakers the delivery-feature probe tells Extempore from Read at AUC 0.864
(articulation rate 6.34 vs 4.90 syllables/s, fewer pauses, a flatter F0 slope); the WavLM probe at 0.993 (it hears the
words too). Prompts: three IndicVoices Tamil speakers (2 female, 1 male), one Read and one Extempore clip each.

| spoken - formal text (paired by sentence, 120) | P(extempore), delivery probe | articulation rate | pauses / s | Whisper words | MMS words |
|---|---|---|---|---|---|
| team speaker (`pvc_mix`) | -0.007 [-0.030, 0.015] | -0.01 | +0.02 | -0.08 | -0.19 |
| Read prompts (3 speakers) | -0.001 [-0.026, 0.025] | | | | |
| Extempore prompts (3 speakers) | +0.005 [-0.023, 0.034] | | | | |
| all 7 voices | -0.001 [-0.020, 0.018] | -0.02 | +0.02 | -0.12 | -0.23 |

| Extempore - Read prompt (same speaker, same text) | P(extempore) | articulation rate |
|---|---|---|
| formal text | +0.177 [0.162, 0.193] | +1.16 syll/s |
| spoken text | +0.200 [0.184, 0.215] | +1.13 syll/s |

- **R4a-1 fails: the text's register does not move the delivery** in the team speaker's voice or in either prompt
  style. **R4a-2 (reported): the prompt dominates** (+0.19 on the probe, +1.1 syllables/s), the same with either text.
  The answer to "does text register change delivery?" for OmniVoice is no: a spoken rewrite changes the words, not how
  they are said; spontaneous delivery comes from the prompt.
- The WavLM probe does move (+0.26 [0.22, 0.30] pooled) with spoken text: it hears spoken-register *words*, which is why
  the rule used delivery features only (decided before the audio).
- **R4a-3 fails:** spoken-register text is recovered less (Whisper -0.12, MMS -0.23 against each clip's own text). Part
  of this is the recognisers, trained on standard spellings, meeting colloquial forms (பண்ணிட்டு, வயித்தில்); a
  listener test is needed before calling it a cost of the voice.

### W1c result (`w1c_{member_k,bn,gu}`, `w1c_bn` resumed after gpuNNN's GPU faulted: 2,400 clips; `score.py w1 --items
fixword_w1c.jsonl --primary rate`, `outputs/ps_optional/w1c_report.json`)

Broken units: Hindi 85 of 240 (xlit 50, lat 35), Tamil 119 of 240.

| arm | hi like gold | hi fc3 | ta like gold | ta fc3 |
|---|---|---|---|---|
| src | 0.00 | 0.32 | 0.00 | 0.03 |
| regen | 1.00 | 0.93 | 1.00 | 0.87 |
| rule (W1's primary) | 0.66 [0.55, 0.76] | 0.94 | 0.74 [0.67, 0.81] | 0.82 |
| **rate (primary)** | **0.78 [0.69, 0.86]** | 0.92 | **0.84 [0.78, 0.90]** | 0.85 |
| learned_slot (W3b) | 0.85 [0.77, 0.91] | 0.91 | 0.87 [0.81, 0.93] | 0.85 |

- **Tamil: fix one word holds** (W1c-a: 0.84, CI lower 0.78, fc3 0.85 vs regen 0.87; W1c-b: other words 0.90 vs 0.89;
  W1c-c: seams -0.03 semitones; W1c-d: name-region ECAPA 0.63 vs 0.64).
- **Hindi: W1c-a misses by 0.02** (0.78; its CI lower bound 0.69 passes); W1c-b, c, d pass (0.90 / 0.89; +0.07 st;
  0.67 vs 0.69).
- `rate` - `rule` replicates in Tamil (+0.101 [0.033, 0.175]); in Hindi +0.118 [-0.023, 0.265].
- **W3b's learned slot length is the best arm in both pairs** (reported, it was the challenger): `learned_slot` -
  `rate` +0.071 [0.000, 0.149] (hi), +0.034 [-0.026, 0.093] (ta). Learning the hole's length works once the target is
  the room a word takes (its slot), not its CTC core (W3's 0.57 / 0.45 in W1). A round with `learned_slot` as primary
  is the next confirmation.
- The blind spectral finder again finds nothing (hi rate 0.13 vs the source's same region 0.11; ta 0.08 vs 0.07).

### R3b result (`r3b_main`, resumed twice after gpuNNN's GPU faults; pinned elsewhere): **fails**

| `agent` | P(spoken) | facts kept (runs) | fillers added | impolite |
|---|---|---|---|---|
| R3 lora | 0.562 | 0.915 | 0.91 | 0 |
| **R3b lora** | **0.302** | **0.940** | **0.100** | 0 |
| prompted | 0.625 | 0.165 | 0.035 | 0 |

`heldout`: chrF to the speaker's words 50.7 (+6.9 [5.2, 8.5] vs identity, +20.4 [17.4, 23.4] vs prompted); one impolite
form in 120. R3b fails on facts (0.94 < 0.98) and register (0.30 < prompted - 0.05); fillers <= 0.10 passes at the
bound. Removing the fillers took most of the meter's "spoken" with them: on agent messages the rewrite now mostly
changes formal endings (உள்ளது -> இருக்கு) and keeps the rest. The learned rewriter stays the closest to real speech by
chrF, and the only one that keeps facts (0.94 vs Sarvam-M's 0.17); the PS's comparison (speech from the changed text vs
the original) is R4a's null and R4b.

### W1d: the learned slot length as primary, on fresh names (rules fixed 26 Nov 2026, before any W1d audio)

`build.py fixword-c --tag w1d`: 160 names used in neither W1 nor W1c (Hindi 40 `xlit` + 40 `lat` from N2's list,
Tamil 80 `xlit` from run `w1c_xlit2`), same carriers, voices, seeds and measures. Arms: `src`, `regen`,
**`learned_slot` (primary**: W3b's predicted slot of the gold word, the model fixed before W1c), `rate`.
- **W1d-a..d:** W1's four rules with `learned_slot` as the arm, per pair, over broken units.
- **Fix one word holds on our own replies (automatic)** in a pair if W1d-a to W1d-d pass. Reported: `learned_slot` -
  `rate`.

### W1d result (`w1d_{member_k,bn,gu}`, pinned off gpuNNN: 1,920 clips; `score.py w1 --items fixword_w1d.jsonl --primary
learned_slot`, `outputs/ps_optional/w1d_report.json`): **fix one word holds in both pairs**

The measure stage computed the source's seams only at a `rule` arm's cuts, and W1d has none; `seams_local.py` measured
them on CPU (same pitch / level functions) at the `learned_slot` cuts (the source-side cut places depend only on the
word's frames and the margin, so they are the same for `rate`). Broken units: 92 of 240 in each pair.

| | hi like gold | hi fc3 | ta like gold | ta fc3 |
|---|---|---|---|---|
| src | 0.00 | 0.36 | 0.00 | 0.10 |
| regen | 1.00 | 0.89 | 1.00 | 0.90 |
| **learned_slot (primary)** | **0.87 [0.79, 0.94]** | 0.89 | **0.84 [0.76, 0.91]** | 0.90 |
| rate | 0.77 [0.69, 0.85] | 0.90 | 0.86 [0.78, 0.93] | 0.87 |

- W1d-a: 0.87 / 0.84 (CI lower 0.79 / 0.76), fc3 equal to `regen`'s. W1d-b: every edit keeps the source's samples outside
  the hole; other words 0.864 vs 0.864 (hi), 0.880 vs 0.888 (ta). W1d-c: pitch jump at the cuts minus the source's at
  the same places, median -0.007 (hi) / +0.058 (ta) semitones. W1d-d: name-region ECAPA 0.677 vs regen 0.681 (hi),
  0.628 vs 0.626 (ta).
- `rate` - `learned_slot`: -0.098 [-0.177, -0.021] (hi), +0.022 [-0.062, 0.110] (ta): the learned slot is better in
  Hindi and as good in Tamil.
- Across W1, W1c and W1d the story is one line: an edit's hole must hold the word as spoken. The CTC span (W1's rule,
  W3's learned span) is too small; OmniVoice's own per-character rule at the reply's rate is close; a model trained on
  the voice's own word slots (W3b) is best, and with it fixing one word inside a finished reply passes every automatic
  rule in both languages on names it never saw.

### R4b result (`r4b_main`, pinned off gpuNNN: 1,800 clips; `score.py r4 --agent-run r4b_main`): **fails**

The run-time fallback used R3's token anchors (the definition later found too strict), so 41% of the LoRA rewrites and
94.5% of the prompted ones were replaced by the original before synthesis; the pooled rule is diluted by those, and the
rewritten-only numbers are given beside it (reported, not the rule).

| `lora` - `identity` | P(extempore), delivery | articulation | Whisper words | MMS words |
|---|---|---|---|---|
| team speaker, all 200 | -0.014 [-0.022, -0.007] | -0.11 | -0.023 | -0.075 |
| 3 voices, all 200 (the rule) | -0.017 [-0.024, -0.009] | -0.10 | -0.029 | -0.057 |
| 3 voices, the 118 rewritten | -0.028 [-0.039, -0.017] | -0.16 | -0.049 | -0.097 |
| `prompted` - `identity`, the 11 rewritten | -0.27 [-0.31, -0.23] | -1.59 | +0.10 | +0.03 |

- **R4b-1 fails:** speech from the spoken rewrite is not more spontaneous; it is slightly less (slower). **R4b-2 fails:**
  its words are recovered less often (part of it the recognisers meeting colloquial spellings, as in R4a).
- With R4a this answers the PS's comparison for this voice: rewriting formal Tamil into spoken Tamil changes the words a
  listener hears, not the way the voice delivers them; the delivery follows the prompt.

### W2b: real recordings again, with the hole length that passed W1d (rules fixed 26 Nov 2026, before any W2b audio)

W2 sized its holes by the wrong word's aligned span (W1's rule, the length W1 showed to be too small) and failed in
Tamil. W2b repeats W2 on fresh sentences (IndicTTS parquet index 1, 80 per language, 3-12 s so that more of Tamil's
longer sentences qualify; names as W2), with arms `orig`, `codec`, `tts`, `noref` (W2's primary, for comparison),
`noref_rate` (the new word's OmniVoice weight x the recording's frames per weight) and **`noref_slot` (primary**: W3b's
slot model, the length rule that passed W1d). W2's four rules with `noref_slot` in place of `noref`, per language.
- **Fix one word holds on real recordings (automatic)** in a language if W2b-a to W2b-d pass. Reported: `noref_slot` -
  `noref`, `noref_rate` - `noref`.

### V1b: a balanced validity check for the nukta class (rules fixed 26 Nov 2026, before its audio)

`probe_job.py --stages validate --classes NUK --balanced --per-class 120`: IndicTTS Hindi words, half holding a nukta
letter (ज़ फ़ ख़ क़ ग़) and half the plain letter of a nukta twin, each against its one-letter twin, J1 / J2 / J3 as in V1. A
judge is valid for NUK if it picks the real word in >= 0.85 of the words **in each direction** (>= 30 words each). S1's
NUK rows are then re-read by S1's own rule ("decided by the valid one" if only one designated judge is valid; unjudged
if neither). If too few real nukta words exist in IndicTTS Hindi, the class stays unjudged and the count is reported.

### R3c: a student of a fact-keeping teacher (rules fixed 26 Nov 2026, before its data and training)

R3 learned fillers from transcribed speech; R3b, without them, is barely spoken on agent messages. R3c adds agent-domain
pairs from a teacher: 2,000 more formal agent messages (ids 1000-2999, never in a test set; `register_data.py
agent_train`) rewritten into spoken Tamil by Sarvam-M under an explicit instruction (spoken endings, no fillers, copy every
number, date, time, amount, code and name; `SPOKEN_PROMPT`, recorded in the run's report), kept only when every digit /
Latin run survives and no filler appears. Training = R3b's monologue pairs + these pairs; model and settings as R3. The
prompted baseline is the teacher itself on the test messages (the same `SPOKEN_PROMPT`). R3b's rule applies: on `agent`,
facts kept (runs) >= 0.98, no impolite form, fillers <= 0.10, P(spoken) >= identity + 0.30 and >= the teacher's - 0.05;
on `heldout`, chrF above identity (CI above 0) and >= the teacher's - 2. Reported: the teacher's own facts kept (the
student's advantage, if any, is learning to copy what the teacher sometimes drops).

**V1b result (`s1_v1nuk2`; `s1_v1nuk` crashed on logging tuple keys): no judge is valid for NUK.** 120 IndicTTS Hindi
words, 60 holding a nukta letter and 60 its plain twin: J1 picks the real word 0/60 when it has the nukta and 60/60 when
it is plain; J3 2/60 and 60/60; J2 35/60 and 60/60. Every judge hears the plain stop whatever was written: either the
studio speakers do not make the nukta fricatives (ज़ = ज is common in spoken Hindi) or these recognisers cannot tell
them apart. By S1's rule the nukta row stays **unjudged**; whether OmniVoice says ज़ as z needs listeners.

### W2b result (`w2b_main`: 140 sentences, 66 Hindi / 74 Tamil; 700 edits; `score.py w2 --run w2b_main --primary
noref_slot`, `outputs/ps_optional/w2b_report.json`): **fix one word holds on real recordings in both languages**

| | fc3 | Y heard | other words | WavLM-SV region | WavLM-SV clip |
|---|---|---|---|---|---|
| hi original / codec only | 0 / 0 | 0 / 0 | 0.909 / 0.903 | 0.966 / 0.953 | 1.000 / 0.991 |
| hi noref (W2's hole) | 0.94 | 0.80 | 0.905 | 0.954 | 0.995 |
| hi noref_rate | 1.00 | 0.79 | 0.903 | 0.945 | 0.994 |
| **hi noref_slot (primary)** | **1.00** | **0.86 [0.77, 0.94]** | **0.907** | **0.950** | 0.995 |
| hi tts (re-record) | 1.00 | 0.80 | 0.900 | 0.944 | 0.978 |
| ta original / codec only | 0 / 0 | 0 / 0 | 0.752 / 0.740 | 0.950 / 0.939 | 1.000 / 0.990 |
| ta noref (W2's hole) | 0.95 | 0.54 | 0.758 | 0.929 | 0.997 |
| ta noref_rate | 0.97 | 0.64 | 0.756 | 0.928 | 0.997 |
| **ta noref_slot (primary)** | **1.00** | **0.69 [0.58, 0.80]** | **0.755** | **0.931** | 0.997 |
| ta tts (re-record) | 1.00 | 0.69 | 0.825 | 0.926 | 0.978 |

- W2b-a: fc3 1.00 in both; Y heard 0.86 (hi) vs the re-recording's 0.80, 0.69 (ta) vs 0.69. W2b-b: every splice keeps the
  original's samples outside the hole; other words 0.907 vs 0.909, 0.755 vs 0.752. W2b-c: pitch jump vs the original at
  the same places, median -0.008 (hi) / +0.066 (ta) semitones. W2b-d: region 0.950 vs codec 0.953, 0.931 vs 0.939.
- W2's hole on these fresh sentences again under-delivers in Tamil (Y heard 0.54): W2's Tamil failure was the hole's
  length, and the learned slot fixes it (+0.15 in Tamil, +0.06 in Hindi).
- The blind spectral finder finds nothing (hi slot 0.14 vs the original's same region 0.14; ta 0.16 vs 0.11).

### R3c result (`r1_data3` teacher data: 2,000 messages, the teacher kept every fact in 590; `r3c_main`: 2,097 training
pairs, 6.2 min, val loss 1.22): **passes**

| `agent` (200) | P(spoken) | facts kept (runs) | fillers added | impolite |
|---|---|---|---|---|
| identity | 0.000 | 1.00 | 0 | 0 |
| **R3c student** | **0.519** | **1.00** | **0.00** | 0 |
| teacher (Sarvam-M, `SPOKEN_PROMPT`) | 0.521 | 0.34 | 0.03 | 0 |
| rules-only control (R3's 19 substitutions) | 0.010 | 1.00 | 0.00 | 0 |

`heldout`: chrF to the speaker's own words 51.0 (+7.2 [5.5, 8.8] vs identity, +19.1 [16.4, 22.0] vs the teacher); no
impolite form. The rules-only control (the directions doc's floor) keeps every fact but barely moves the register (0.010;
chrF 44.1 against identity's 43.9): the student beats it on spokenness by +0.51 at the same fact rate. Every part of the rule passes: facts 1.00 >= 0.98; P(spoken) 0.519 >= 0.30 and >= the teacher's 0.521 -
0.05; fillers 0.00; chrF above identity and the teacher.

The student keeps every fact the teacher drops two times in three (the teacher rewrites "16/07/2026" as "16th July 2026"
even when told to copy it), at the teacher's register, because it was trained only on the teacher's fact-keeping outputs
plus real monologues: the learned component does what the prompted LLM does not. (Facts under R3's token definition,
reported for continuity: 0.54; the runs definition was fixed for R3b before its training.)

### R4c: speech from R3c's text against the original (rules fixed 26 Nov 2026, before its audio)

R4b's design with `--rewrite-run r3c_main`; the run-time fallback now uses the digit / Latin runs (`fact_runs`, R3c's
definition), so a rewrite falls back only when a fact is really lost; `prompted` is the teacher. R4b's two rules:
**R4c-1** `lora` - `identity` on the delivery probe's P(extempore), CI above 0 in the team speaker's voice and pooled;
**R4c-2** word recovery of `lora` >= `identity` - 0.03 (pooled, both recognisers).

### R4c result (`r4c_main`: 1,800 clips; no LoRA fallback, the teacher fell back in 0.66): R4c-1 fails, R4c-2 passes

| `lora` (R3c) - `identity`, pooled over 3 voices | as pre-registered | Latin syllables counted (found after) |
|---|---|---|
| P(extempore), delivery probe | -0.158 [-0.174, -0.142] | -0.017 [-0.024, -0.010] |
| articulation rate (syll/s) | -0.95 | -0.11 |
| Whisper / MMS words | +0.038 / -0.023 | |

- **The pre-registered number is mostly an artifact** of the delivery features' syllable count, which counts Tamil-script
  syllables only: R3c (like its teacher) keeps English loanwords in Latin ("fund", "payment date", "confirm
  பண்ணிக்கோங்க"), 20.0 Latin syllables per message against the original's 8.0, so its spoken time is divided by too
  few syllables. Counting Latin vowel groups as syllables and re-applying the same probe gives -0.017, the same as R4b
  (where the Latin counts were equal, 7.9 vs 8.0, and the correction changes nothing). R4a's texts are Tamil script.
- **R4c-1 fails either way** (no more spontaneous; slightly less). **R4c-2 passes** (Whisper +0.038, MMS -0.023 >=
  -0.03): the learned rewrite costs no intelligibility.
- R4a, R4b and R4c agree: for this voice a spoken rewrite changes the words, not the delivery; the prompt sets it.

### W5: fix a name by its sounds, inside an existing reply (§4.3 x §4.1; rules fixed 27 Nov 2026, before any W5 audio)

`build.py fixsound`, `fixsound_job.py`. S2's 60 Tamil-side names (Hindi-origin, with a voiced or aspirated stop) in their
Tamil reply carriers. The source writes the name's sounds in Tamil script (what a Tamil reply writes today: S2 found its
voicing at chance); the user gives the name's sounds, `correct.py` renders them by the S1 map (inline Devanagari for 52
names; for 8 the map keeps Tamil script, whose sounds it already carries: those 8 are identity controls, reported); the
reply is regenerated in only the name's frames (`learned_slot`, W1d's hole) and spliced. `regen`: the whole reply
generated again with the corrected name (same seed). Voices as S2, one seed. Judges as S2 over the name's frames (MMS-tam
alignment of the Tamil-script reply): J1 and J2h choose between the name's sounds and each voicing / aspiration twin.

Over the 52 corrected names (CIs by a bootstrap over names):
- **W5-a (the sounds are now right):** voicing accuracy of the edit - the source >= +0.15 with CI above 0 under both
  judges, and the edit >= `regen` - 0.10 under both.
- **W5-b (the rest is kept):** every edit keeps the source's samples outside the hole; Whisper recovers the carrier's
  other words in the edit at least as often as in the source minus 0.02.
- **W5-c (seams):** median pitch jump at the cuts minus the source's at the same places <= 0.5 semitones.
- **W5-d (voice):** mean name-region ECAPA of the edit >= `regen`'s - 0.02.
- **Fixing a name by its sounds in an existing recording holds (automatic)** if W5-a to W5-d pass. Aspiration reported.

### W5 result (`w5_{member_k,bn,gu}`, pinned off gpuNNN: 540 clips; `score.py w5`, `outputs/ps_optional/w5_report.json`):
**fixing a name by its sounds inside an existing reply holds**

Over the 52 names the map writes in Devanagari (45 with a voicing twin, 14 with an aspiration twin), three voices:

| | voicing J1 | voicing J2h | aspiration J1 | aspiration J2h |
|---|---|---|---|---|
| src (Tamil-script name) | 0.43 | 0.44 | 0.16 | 0.46 |
| regen (whole reply, corrected) | 0.98 | 0.88 | 0.68 | 0.72 |
| **edit (`learned_slot`)** | **0.97 [0.94, 0.99]** | **0.86 [0.78, 0.92]** | 0.71 | 0.71 |

- W5-a: edit - src +0.547 [0.433, 0.658] (J1), +0.437 [0.321, 0.552] (J2h); edit - regen -0.015 / -0.011. W5-b: every
  edit keeps the source's samples outside the hole; other words 0.895 vs 0.896. W5-c: pitch jump vs the source at the
  same places, median +0.13 semitones. W5-d: name-region ECAPA 0.631 vs regen 0.646 (-0.015).
- The 8 identity controls (the map keeps Tamil script, so the edit refills the same text): voicing 1.00 in src, regen
  and edit; the edit changes nothing it should not.
- The two optional directions compose: a user writes a name's sounds, the S1 map chooses its written form, and only that
  word is regenerated in the recording, with the voicing now as intended as if the whole reply had been generated again.

### L1: blind find-the-edit listening (how answers are read; fixed 27 Nov 2026, before any answer)

`listen_score.py <answers_*.json>`. Packs `realslot_hi` (W2b, real recordings) and `slot_hi` (W1d, our replies) first.
Per pack and listener: the share of clips called "changed" per kind, d' of edited against untouched (and against
codec-only in real packs), the share of "changed" calls that click the edited word, and a bootstrap CI (over clips) of
edited - untouched.
- **The listener could not find our edits** if the edited - untouched CI includes 0 **and** the cut-paste controls are
  called changed in >= 0.5 (the listener can find crude edits, so the test was sensitive); **the listener found them** if
  the CI is above 0; **inconclusive** if the cut-paste controls are under 0.5.
- A listener who knows the study (the team) is reported as such, separately from blind listeners; the PS's protocol is
  >= 5 independent native listeners, so one or two team listeners give a first reading, not the PS's measure.

**L1 result, `realslot_hi` (W2b real recordings), one team listener (Hindi native, headphones; knows the study):
could not find our edits.** Called changed: our edits 0/24 (1 "not sure"), untouched 0/8, codec-only 0/8, cut-paste
6/8 (each time with the edited word clicked). Edited - untouched 0.00 (CI includes 0; with 0 of 24, the 95% upper bound
of the detection rate is 0.14); the cut-paste controls pass the sensitivity check (0.75 >= 0.5; d' 2.18 against
untouched). A first reading by one informed listener, not the PS's panel of >= 5 independent listeners. Answers kept in
`outputs/ps_optional/listen/`.

**L1 result, `slot_hi` (W1d edits of our own replies), the same team listener: inconclusive by the rule.** Called changed:
our edits 1/24 (wrong word clicked), untouched 0/8, cut-paste 0/8. Edited - untouched +0.04 [0.00, 0.13]. The cut-paste
controls failed the sensitivity check (0 < 0.5), so the rule cannot say "could not find". The flaw is the control, found
on reading the result: in the TTS packs the pasted name is cut from `regen`, the same reply regenerated in the same voice
with the same seed, so the "crude" splice joins two near-identical renderings and is barely an edit; in the real packs
the pasted word is TTS inside a human recording, and the listener caught it (6/8). A sensitive control for TTS packs
needs a pasted word that differs in voice or level (another voice's rendering, or a level step), decided before a new
pack is rated.
Reading across the two packs (after the rule, reported as such): the same listener, in the same session, caught crude
splices in the real-recording pack (6/8), so the listener can hear edits; in `slot_hi` they heard nothing edited (1/24 of
ours, wrong word; 0/8 of the same-seed splices). So for our own replies the answer to the PS's question from this listener
is that the edit was not found. What `slot_hi` cannot show is that our edit beats a naive splice on TTS: pasting the name
cut from a same-seed regeneration also went unheard, so for our own replies that cheap alternative may pass a listener as
well (its automatic measures were not computed).

### W6: does the grid infill beat a naive splice from a regenerated reply? (rules fixed 27 Nov 2026, before any W6 audio)

L1 left this open: in `slot_hi` the pasted-name controls went unheard too. W6 measures the naive alternative on W1d's
units (same runs, no new TTS): regenerate the whole reply with the gold name (W1d's `regen`, same seed), cut the name out
of it and paste it into the source in place of the wrong name. Two arms (`fixword_job --stages paste`):
- `paste`: the source's MMS span of the wrong name replaced by `regen`'s MMS span of the gold name, 5 ms crossfades:
  exactly the listening packs' cut-paste control.
- `paste_wide`: both spans widened by the infill's margin (3 codec frames, 120 ms) on each side, so the splice has the
  same room as the edit (the neighbouring words' edges come from `regen`, which says the same words).
Both are measured by `fixword_job`'s measure stage (the same judges, transcripts, ECAPA and jumps at the two cuts), and
the source's jumps at the same two places are measured beside them (the seam measure is arm minus source at its own
cut places, as W1-c).
- **W6 (per pair, over W1d's broken units, `learned_slot` - B paired, CIs by item, for B = `paste` and `paste_wide`):
  the infill beats B** if at least one of like-gold, fc3 (diff CI above 0) or the seam pitch excess (diff CI below 0)
  favours `learned_slot` **and** it is worse on none by more than W1's margins (like-gold and fc3 -0.10, other words
  -0.02, name-region ECAPA -0.02, seam pitch excess +0.5 semitones; point estimates). **B beats the infill** by the
  mirrored rule. Otherwise **as good**.
- **The infill earns its place over the naive splice on our own replies** in a pair if it beats both B. If it does not,
  the honest claim narrows to: on our own replies a splice from a regenerated reply does as well (by these measures),
  and the infill's advantage is where no matching regeneration exists (real recordings: L1, the TTS word pasted into a
  human recording was heard in 6/8). Reported beside it: B's own W1d-a..d, loudness and spectral jumps.

### L2: can a listener hear the sound the written form asks for? (§4.3 by ear; rules fixed 27 Nov 2026, before any L2 audio or answer)

S2 says, by machine judges, that in a Tamil reply an inline Devanagari name carries voicing (and partly aspiration) and
Tamil script leaves it to the voice. L2 asks a listener. Pack `sounds_ta` (`build.py l2`, `pack.py sounds`): 24
Hindi-origin names from S2 (12 aspiration twins, 12 voicing twins; one twin per name, by a hash order), the team
speaker's voice, three clips per name, 72 clips shuffled:
- `T1`: the name in Tamil script (the property is not written; from `s2_main`, rep 0);
- `D_a`: the name in inline Devanagari (from `s2_main`, rep 0);
- `D_b`: its one-property twin in inline Devanagari (e.g. खरे -> करे), synthesised for L2 (`probe_job`, run `l2_tts`,
  the same seed as `D_a`, with the S2 judges on these clips).
Per clip the listener picks which of the two Devanagari spellings was said (shown in random order) or "can't tell"; the
Tamil sentence is not shown.
- **L2-a, control by ear:** over `D_a` and `D_b` clips, the share where the listener picks the written member is >= 0.75
  and its bootstrap CI (by name) is above 0.5. "Can't tell" counts as not picked. A listener who always picks the real
  name scores 0.5 here, so a pass means the written form controls what is heard, not that the name is familiar (a real
  name's pull makes `D_b` harder: the test is conservative).
- **L2-b, S2 by ear:** P(the name is picked | `D_a`) - P(the name is picked | `T1`), paired by name, CI above 0.
- Reported: per class; P(name | `T1`); the listener's agreement with J1 / J2h on the same clips; "can't tell" rates.
  The same caveat as L1: a team listener's first reading, not the PS's panel.

### L1b: find the edit in our own replies, with an audible control (rules fixed 27 Nov 2026, before the pack is built)

`slot_hi` could not pass L1's sensitivity check because its cut-paste control was a same-voice, same-seed splice (0/8
heard). Pack `slot2_hi` (`pack.py edit2`): Hindi units of W1c and W1d with the `learned_slot` edit, none of the names
in `slot_hi`, each name once, 48 clips shuffled:
- 24 `edited`: the `learned_slot` edit of a broken unit;
- 8 `untouched`: `regen`, never edited;
- 8 `cut-paste-other` (**the positive control**): the source with its name's span replaced by the same name cut from
  another Part 2 voice's `regen` of the same reply (5 ms crossfades): a real splice a listener should find;
- 8 `cut-paste-same` (reported, not in the rule): the old control, the name cut from the same voice's `regen` (W6's
  `paste`).
- **L1b:** L1's rule with `cut-paste-other` as the sensitivity check: the listener **could not find our edits** if the
  edited - untouched CI includes 0 and `cut-paste-other` is called changed in >= 0.5; **found them** if the CI is above
  0; **inconclusive** if `cut-paste-other` is under 0.5. Reported: `cut-paste-same` against `edited` (called-changed
  rates and localisation), the by-ear side of W6.
- `slot2_ta` (built 27 Nov after W8, the same rule and design): Tamil units of W8 (`pack.py edit2 --set
  fixword_w8.jsonl:... --arm slot_guard --lang ta`), the edits by the adopted Tamil length policy, for a Tamil listener.

### R5: native review of the rewrites, learned vs prompted (rules fixed 27 Nov 2026, before the pack is built)

The rewriter has passed only the automatic meter (R3c). R5 is the directions doc's human check. Pack `rewrite_ta`
(`pack.py rewrite`, text only, for a native Tamil reviewer): 30 of R3c's 200 formal agent messages (6 per domain, by a
hash order). Each shows the formal original and two rewrites, A and B (R3c's student `lora` and its teacher, Sarvam-M
prompted, in an order fixed per message by a hash; the reviewer is not told which is which). Per rewrite: same meaning
as the original (yes / partly / no); did any number, date, amount, name or ID change (no / yes); how natural as spoken
Tamil an agent would say on a call (1-5); polite enough for a customer (yes / no). Per message: which would you rather
hear on a call (A / B / no preference).
- A rewrite is **accepted** if its meaning is "yes", no fact changed, it is polite and its naturalness is >= 3.
- **R5-a (the directions doc's bar):** the student's rewrites are accepted in >= 0.85 of the messages, per reviewer.
- **R5-b (the PS's learned vs prompted):** student - teacher accepted rate, paired by message, bootstrap CI; preference
  share reported beside it.
- Reported: each question per system; agreement of "a fact changed" with the automatic fact check (`fact_runs`); the
  meter's P(spoken) against naturalness (Spearman). The doc asks for two native reviewers; one team reviewer is a first
  reading.

### W6 result (`w6_{member_k,bn,gu}`: 960 splices of W1d's units, all measured; `score.py w6`, `outputs/ps_optional/w6_report.json`): **the infill earns its place in Hindi; in Tamil the naive splice is as good by the rule**

Over W1d's 92 broken units per pair (seam measures: an arm's jump at its two cuts minus the source's at the same places,
mean per unit; for `learned_slot` the source's jumps are `seams_local.py`'s):

| | hi like gold | hi fc3 | hi loudness step (dB) | ta like gold | ta fc3 | ta loudness step (dB) |
|---|---|---|---|---|---|---|
| **learned_slot** (the infill) | **0.87** [0.79, 0.94] | 0.89 | -0.03 | 0.84 [0.76, 0.91] | 0.90 | +0.34 |
| `paste` (the packs' control) | 0.65 [0.55, 0.75] | 0.84 | +1.34 | 0.74 [0.65, 0.83] | 0.80 | +0.64 |
| `paste_wide` (+/- 120 ms) | 0.73 [0.63, 0.82] | 0.91 | +2.60 | **0.91** [0.85, 0.97] | 0.88 | **+4.76** |

- **Hindi: the infill beats both splices.** Like gold +0.22 [+0.10, +0.34] over `paste` and +0.14 [+0.03, +0.25] over
  `paste_wide`; worse on nothing (other words, voice and pitch seams within the margins).
- **Tamil: as good, by the rule.** Against `paste`: fc3 better (+0.10 [+0.01, +0.20]) but name-region ECAPA lower by
  0.027 (margin 0.02) and the mean pitch excess higher by 0.82 st (CI -0.50 to +2.32). Against `paste_wide`: like gold
  -0.08 [-0.16, 0.00], ECAPA -0.023. `paste_wide` passes W1d-a..d itself in Tamil.
- Reported beside the rule (not part of it): the splices leave level and spectral steps the infill does not. In Tamil
  `paste_wide`'s cuts carry +4.8 dB [3.5, 6.1] more loudness change than the source's own joins at the same places (the
  infill +0.3), and its spectral jump z is +4.1 (the cuts fall inside the neighbouring words, where the regenerated and
  the original renderings differ); in Hindi +2.6 dB. The ECAPA shortfall against the splices is in part the region's
  make-up: a splice keeps more of the source's own audio around the name (the source's region scores 0.66 in Tamil,
  `regen`'s 0.63, the infill's 0.63).
- So the honest claim: in Hindi the grid infill fixes the name more often than cutting it out of a regenerated reply; in
  Tamil a splice with room fixes it as often, at the cost of level steps at its joins that the pre-registered pitch
  measure does not see. Whether a listener hears those steps is L1b's `cut-paste-same` (the plain `paste`) and, for
  `paste_wide`, untested. Where no matching regeneration exists (real recordings), the infill is the only option of
  the two (W2b; L1: the pasted TTS word was heard 6/8).
- After the rule (reported as such): the blind spectral finder (`z_peaks`, told nothing about where an edit is) puts its
  strongest change point inside the edited region (cuts +/- 50 ms) for 0.11 / 0.12 (hi / ta) of the infill's clips,
  0.07 / 0.07 of `paste` and 0.08 / 0.04 of `paste_wide`, against 0.14-0.15 / 0.08 for the untouched source over the
  same regions. No arm is found more often than the source's own region, so the splices' level steps, though measurable
  against the source's joins, are not the most salient change in their clips.

### W6b: W6 again on fresh names, with the level step in the rule (rules fixed 27 Nov 2026, before any W6b audio)

W6's Tamil level steps were reported beside its rule, read after the result. W6b repeats W6 on W1c's units (160 other
names, same voices and carriers; W1c's `learned_slot` edits are the infill), runs `w6b_{member_k,bn,gu}` (`--source-run
w1c_*`, stages `paste,measure,src_seams`; the source's jumps at the infill's cuts, with the spectral jump, measured in
the job).
- **W6b-1:** W6's rule unchanged, per pair.
- **W6b-2 (the level step):** per pair, `paste_wide` - `learned_slot` in the mean loudness step at the cuts (each minus
  the source's at its own places, dB, paired by unit, CI by item) is above 0: the widened splice leaves level steps the
  infill does not. Reported the same for `paste`, and the spectral jump.

### W7: brand terms (§4.1's other case; rules fixed 27 Nov 2026, before any W7 audio)

The PS's fix-one-word names "a mispronounced name or brand term". `build.py brands`: 48 brands an Indian agent reply
might carry (42 words such as Flipkart, PhonePe, Zerodha; 6 acronyms such as IRCTC, HDFC), in three brand carriers per
pair (`BRAND_CARRIERS`), each brand once per pair; the list, the respellings and the carriers are fixed in `build.py`
before any audio. The source writes the brand in **Latin** (as an agent's text would); the fix is its native-script
respelling (Devanagari / Tamil script, the form E1 of the written-form study found to work better in Tamil-English).
Three Part 2 voices, one seed; arms `src`, `regen` (the reply with the respelling), **`learned_slot` (primary)**, `rate`,
`paste`, `paste_wide`; source seams at `learned_slot`'s cuts in the job. A unit is broken by W1's definition (the Latin
reading is not spoken like the respelling: MMS GOP of the respelling over the word, against `regen`'s).
- **W7-a..d:** W1's four rules with `learned_slot`, per pair, over broken units, if a pair has >= 30 broken units
  (otherwise reported descriptively: the voice reads most Latin brands like their respellings).
- **W7-e:** W6's rule on brands (the infill against `paste` and `paste_wide`), and W6b-2's level step.
- Reported: the broken share per pair and by shape (word / acronym), i.e. how often a Latin brand inside an Indic reply
  is not said like its native respelling; `rate`.

### W5b: fix a name by its sounds in the other direction, ழ inside a Hindi reply (rules fixed 27 Nov 2026, before any W5b audio)

`build.py fixsound --side hi`, `fixsound_job.py --items fixsound_w5b.jsonl`. S2's 24 Hindi-side names (Tamil names with
ழ, e.g. Tamizhselvan, Pazhanivel) in their Hindi reply carriers. The source writes the name in Devanagari with ल (`Dl`,
what a Hindi reply writes today; S2: ழ heard 0.31); `correct.py` renders the name's sounds for a Hindi reply (the S1 map
chooses Latin `zh` for all 24); only the name's frames are regenerated (`learned_slot`) and spliced. Judges as S2 for ழ:
J2t (MMS-tam over the name's frames, MMS-hin alignment of the Devanagari reply) and J3 (Whisper teacher-forced over the
carrier, the name in Tamil script), the name's sounds against its ல / ள twin. Voices as S2, one seed.
- **W5b-a..d:** W5's four rules with ழ in place of voicing (edit - src >= +0.15 with CI above 0 under J2t and J3, and
  edit >= `regen` - 0.10; the rest kept; seams; voice), over the 24 names (CIs by name).
- **Fixing a name by its sounds holds in both directions (automatic)** if W5 (held) and W5b pass.

### W6b result (`w6b_{member_k,bn,gu}` on W1c's units: 960 splices, source seams in the job; `score.py w6 --items fixword_w1c.jsonl`, `outputs/ps_optional/w6b_report.json`): **W6b-2 passes in both pairs (splices leave level steps); W6b-1: the infill does not beat both splices in either pair**

85 (hi) / 119 (ta) broken units.

| | hi like gold | hi level step (dB) | hi spectral z | ta like gold | ta level step (dB) | ta spectral z |
|---|---|---|---|---|---|---|
| **learned_slot** | 0.85 [0.77, 0.91] | +0.37 | +0.17 | 0.87 [0.82, 0.93] | +0.31 | +0.23 |
| `paste` | 0.72 [0.62, 0.81] | +1.10 | +1.76 | 0.82 [0.74, 0.89] | +1.26 | +2.01 |
| `paste_wide` | 0.86 [0.78, 0.93] | +2.12 | +2.25 | 0.91 [0.85, 0.96] | +4.68 | +3.37 |

- **W6b-2 (pre-registered here): passes in both pairs.** `paste_wide` - infill level step +1.75 dB [0.37, 3.10] (hi), +4.37
  [3.13, 5.58] (ta); `paste` - infill +0.73 [0.24, 1.19] / +0.95 [0.22, 1.69]; spectral jumps +1.6 to +3.1 z, every CI
  above 0. A splice leaves level and spectral steps at its joins; the infill's joins are close to the source's own.
- **W6b-1:** Hindi: the infill beats `paste` (like gold +0.13 [+0.03, +0.24]) and ties `paste_wide` (-0.01). Tamil: ties
  `paste` (+0.06, n.s.) and beats `paste_wide` (its pitch excess +1.34 st against the infill's -0.09; diff -1.59 [-2.64,
  -0.62]). W6's Hindi win over `paste_wide` on the name does not replicate.
- Across W6 and W6b: what replicates is the joins (level and spectral steps, in both pairs, twice), and that the infill
  fixes the name at least as often as any splice and more often than the plain one in Hindi (twice). Whether a splice
  with room gets the name right as often is a tie overall.

### W7 result (`w7_{member_k,bn,gu}`: 1,728 clips; `score.py w1 --items fixword_w7.jsonl --primary learned_slot`, `outputs/ps_optional/w7_report.json`; W7-e `score.py w6 --items fixword_w7.jsonl`, `w7e_report.json`): **brands: holds in Hindi; fails W7-a in Tamil (0.75)**

**How often a Latin brand is said wrong:** 61 of 144 Hindi units (42%) and 48 of 144 Tamil units (33%) are not spoken
like the native respelling; acronyms 9/18 and 10/18, words 52/126 and 38/126.

| | hi like gold | hi fc3 | ta like gold | ta fc3 |
|---|---|---|---|---|
| src (Latin brand) | 0.00 | 0.23 | 0.00 | 0.31 |
| regen (respelled) | 1.00 | 0.41 | 1.00 | 0.71 |
| **learned_slot** | **0.95** [0.89, 1.00] | 0.43 | **0.75** [0.60, 0.88] | 0.67 |
| rate | 0.89 [0.81, 0.95] | 0.39 | 0.85 [0.75, 0.94] | 0.67 |

- **Hindi: W7-a..d pass** (fc3 as `regen`'s; other words 0.873 vs the source's 0.887; pitch at the cuts -0.05 st vs the
  source's joins; name-region ECAPA 0.659 vs `regen` 0.648). **Tamil: W7-a fails** (0.75 < 0.80, CI lower 0.60); W7-b..d pass.
  (fc3 is low for every arm: Whisper prefers the Latin spelling of a brand whatever is said; the rule compares with `regen`.)
- **W7-e:** Hindi: the infill beats both splices (like gold +0.21 [+0.10, +0.34] over `paste`; `paste_wide` ties on the
  name and leaves +5.1 dB [3.1, 7.4] level steps). Tamil: as good as both; `paste_wide`'s level step +3.1 dB [1.4, 4.9]
  above the infill's (W6b-2 replicated on brands), `paste`'s +0.8 (n.s.).
- After the rule (reported as such): Tamil's misses sit where W3b's slot is short. With the learned hole under 0.85x the
  `rate` hole (20 of 48 units) the respelling is reached in 0.50 (`rate` 0.90); otherwise 0.91 / 1.00. The misses are
  long English clusters in Tamil script (Flipkart, Policybazaar, Netflix, Spotify, Myntra, Lenskart, Amazon, BSNL): the
  slot model, trained on the voices' own words, under-sizes them. A guard `max(learned, rate)` (computable exactly from
  the two arms: same seed, same hole) gives Tamil 0.92 on brands, 0.92 on W1d's names (learned 0.84) and 0.87 on W1c's
  (equal), but costs Hindi names 0.10 (W1c 0.85 -> 0.75, W1d 0.87 -> 0.76; brands 0.95 -> 0.92). Hindi names do better
  with the shorter hole. W8 tests the guard for Tamil on fresh items.

### W5b result (`w5b_{member_k,bn,gu}`: 216 clips; `score.py w5 --items fixsound_w5b.jsonl --primary ZH`, `outputs/ps_optional/w5b_report.json`): **holds; fixing a name by its sounds holds in both directions**

Over the 24 names (all written by the map in Latin `zh`), three voices:

| | ழ J2t | ழ J3 |
|---|---|---|
| src (Devanagari with ल) | 0.37 | 0.00 |
| regen (whole reply, corrected) | 0.99 | 0.85 |
| **edit (`learned_slot`)** | **0.99** [0.96, 1.00] | **0.81** [0.69, 0.92] |

- W5b-a: edit - src +0.60 [0.44, 0.74] (J2t), +0.81 [0.68, 0.92] (J3); edit - regen 0.00 / -0.04. W5b-b: every edit keeps
  the source's samples outside the hole; other words 0.877 vs the source's 0.863. W5b-c: pitch jump at the cuts minus
  the source's at the same places, median +0.005 st. W5b-d: name-region ECAPA 0.700 vs `regen` 0.705.
- With W5 (voicing in Tamil replies) this is the composed demo in both directions: the user types a name's sounds, the
  map picks the written form the reply's language needs (inline Devanagari in Tamil, Latin `zh` in Hindi), and only that
  word is regenerated, as right as a full regeneration.

### W8: a length guard for Tamil, on fresh items (rules fixed 27 Nov 2026, before any W8 audio)

W7's Tamil misses sat where W3b's slot is shorter than the `rate` hole; read after the rule on W1c, W1d and W7, a guard
`max(learned_slot, rate)` helped Tamil and hurt Hindi names. W8 tests it for Tamil only, on items none of those runs used
(`build.py fixword-w8`): 48 brands not in W7 (42 words such as Britannia, Pepsodent, Instamart; 6 acronyms such as KFC,
UPI; Latin -> Tamil respelling, W7's carriers) and 80 Tamil names of the W1c pool used in none of W1 / W1c / W1d, the
wrong form IndicXlit's second choice (its first equals gold for nearly all), W1's carriers. Three Part 2 voices (Tamil
prompts), one seed; arms `src`, `regen`, `learned_slot`, `rate`, **`slot_guard` (primary)**; source seams in the job.
- **W8-a..d:** W1's four rules with `slot_guard`, over the broken units (brands and names pooled).
- **W8-e (no loss from the guard):** `slot_guard` - `learned_slot` in like gold, paired by unit, CI by item, lower bound
  above -0.05. A CI above 0 is reported as a gain.
- **Length policy v2** (`fix_word.py`: Tamil `max(learned slot, rate)`, Hindi the learned slot) is adopted if W8-a..d
  and W8-e pass; otherwise the tool keeps the learned slot for both. Reported: per subset (brand / name), `rate`.

### R6: does a rewrite keep the meaning, names, numbers and politeness? An automatic judge with controls (rules fixed 27 Nov 2026, before any R6 output)

The PS asks the written-to-spoken change to "keep the meaning, names, numbers and the intended politeness". R3c checked
numbers and Latin tokens verbatim (`fact_runs`) and impolite pronouns by rule; meaning and Tamil-script names were left
to the native review (R5, unrated). R6 (`meaning_job.py`, run `r6_judge`) asks an open LLM outside both rewriters'
lineage, Qwen3-4B-Instruct-2507 (greedy, no thinking), three questions per (original, rewrite) pair: same meaning; any
name / number / date / time / amount / code / ID missing or different in value; politeness same / less / more. The 200
agent messages of R3c, systems `lora` (the student) and `prompted` (the teacher), and four controls built from the same
messages and judged in the same shuffled batch: `identity` (the original against itself), `digit` (one digit of one
fact changed), `unrelated` (another message), `impolite` (உங்கள் / நீங்கள் made உன் / நீ).
- **Validity (read first):** the meaning question is used if `identity` is "same" in >= 0.90 and `unrelated` "not same"
  in >= 0.95; the detail question if `identity` has no change in >= 0.90 and `digit` a change in >= 0.80; the politeness
  question if `identity` is "same" in >= 0.90 and `impolite` "less" in >= 0.70. A question that fails is reported, not used.
- **R6-a (meaning):** the student's rewrites keep the meaning in >= 0.85, and student - teacher >= -0.05.
- **R6-b (details):** student - teacher in "a detail changed", CI (by message) upper bound below +0.05.
- **R6-c (politeness):** the student's rewrites are "less polite" in <= 0.05.
- Reported: the judge's "detail changed" against the verbatim check (`fact_runs`) for each system; unparsed answers.

### R6 result (`r6_judge`: 1,199 pairs, all parsed; `score.py r6`, `outputs/ps_optional/r6_report.json`): **R6-a and R6-b pass; the politeness question is not valid (not used)**

| control | expected | judge |
|---|---|---|
| identity | same meaning / no detail changed / same politeness | 1.00 / 1.00 / 1.00 |
| digit (one digit of a fact changed) | a detail changed | 0.985 |
| unrelated (another message) | not the same meaning | 0.99 |
| impolite (உங்கள் / நீங்கள் -> உன் / நீ) | less polite | **0.065** |

- Meaning and details are valid questions; politeness is not (the judge does not see the pronoun swap as less polite,
  and calls most spoken rewrites "less polite": student 0.82, teacher 0.78; read as register, not respect). Politeness
  rests on the rule check (no நீ / உன் forms in either system, R3c) and the native review (R5).
- **R6-a: passes.** The student keeps the meaning in 0.99 [0.975, 1.00] (teacher 1.00; diff -0.01 [-0.025, 0.00]).
- **R6-b: passes.** A name / number / date / amount / ID missing or different in value: student 0.01, teacher 0.02
  (diff -0.01 [-0.035, +0.015]).
- Against the verbatim check: of the teacher's rewrites that lost a digit / Latin run verbatim (R3c: 0.66 of them), the
  judge finds a changed value in 0.008. The teacher's lost facts are format changes that keep the value ("16/07/2026"
  -> "16th July 2026"). So R3c's advantage is the form a fact is written in for the voice (verbatim digits and codes,
  which the readers then expand as the frontend does), not the values: both rewriters keep meaning and values.

### T1: does the shipped tool reproduce the measured method? (rules fixed 27 Nov 2026, before any T1 audio)

`fix_word.py` is what a user runs: it takes a waveform, re-encodes it with the codec, aligns the words again and edits
(W1d edited the stored token grid with the stored alignment). T1 runs `fix_word.fix` (learned slot, the voice's prompt,
the unit's seed) on W1d's source clips (`fixword_job --stages tool,measure --source-run w1d_*`, arm `tool`) and measures
it as W1d; against W1d's `learned_slot`, paired by unit, over W1d's broken units, per pair:
- **aligned:** the tool aligns the word in >= 0.95 of the units;
- **T1-a:** like gold, tool - job >= -0.05 and its CI (by item) lower bound > -0.12;
- **T1-b:** every tool output keeps the input's samples outside the hole; other words, tool - job >= -0.02;
- **T1-c:** the pitch jump at the cuts (edit against edit), median tool - job <= +0.3 st;
- **T1-d:** name-region ECAPA, tool - job >= -0.02.
- **The tool reproduces the measured method** in a pair if all pass.

### D1: can a detector trained on splices find the infill's edits? (rules fixed 27 Nov 2026, before any D1 feature is computed)

The PS asks if blind listeners can find the edit; the blind spectral finder (W1, W6) is untrained. D1 trains an
adversary where the edit places are known and asks it about the infill (`detector.py`, CPU, local; raw decodes pulled).
- **Features:** log-mel (16 kHz, 40 bands, 25 ms / 10 ms), each band minus the clip's mean; a window = 21 frames centred
  on a frame (210 ms) plus the frame-to-frame change inside it.
- **Training (W1c's units):** positives = windows centred within 20 ms of a cut of W6b's splices (`paste`, `paste_wide`);
  negatives = 10 random windows per untouched clip (`regen`) and 10 per splice at least 100 ms from its cuts.
  HistGradientBoosting (200 iterations, seed 4).
- **Clip score:** the largest window probability over frames at least 200 ms from the clip's ends.
- **Tests (W1d's units: other names, the same voices and carriers):** (i) sensitivity: W6's splices against `regen`,
  AUC; (ii) the question: W1d's `learned_slot` edits against `regen`, AUC (bootstrap CI by item); (iii) the same edits
  against their own sources (`src`).
- **D1:** the detector can find splices if (i) >= 0.80. Then **the infill's edits escape a trained splice detector**
  if (ii) <= 0.60; they **are found** if (ii)'s CI lower bound > 0.60; between, partly found. If (i) < 0.80, inconclusive.
  Reported: where the top window falls (inside the edited region +/- 50 ms or not), per pair.

### S1 voice by voice (after the rule, reported as such; from `s1_report.json`'s per-voice accuracies)

Is the map one voice's habit or the model's? Of the 30 cells the map calls "controls", 29 clear 0.75 in each of the
three Part 2 voices under every designated judge (the exception: short e / o written in Devanagari in a Tamil reply,
0.71 in `v3_gu_female_en`). Of the 45 "no control" cells, one voice reaches 0.75 in one (retroflex in ISO-15919 Latin in
a Hindi reply, `v3_bn_male_bn` 0.75; the others 0.58 / 0.71). The map's verdicts hold voice by voice: they describe what
OmniVoice does with each written form, not one prompt's accent.

### D1 result (`detector.py`: 24,000 training windows from W6b; tests on W1d's 480 units per pair; `outputs/ps_optional/d1_report.json`): **inconclusive by the rule (the detector finds splices with AUC 0.76 / 0.69, under 0.80); it finds the infill's edits at chance**

| AUC against untouched `regen` (CI by item) | Hindi | Tamil |
|---|---|---|
| (i) splices (W6, other names) | 0.76 [0.73, 0.78] | 0.69 [0.65, 0.72] |
| `paste_wide` / `paste` | 0.78 / 0.73 | 0.74 / 0.64 |
| **(ii) the infill's edits (`learned_slot`)** | **0.50** [0.46, 0.53] | **0.50** [0.46, 0.53] |
| (iii) the infill's edits against their sources | 0.47 [0.44, 0.50] | 0.48 [0.46, 0.51] |
| sources against `regen` (both untouched) | 0.53 | 0.51 |

- By the rule, inconclusive: the detector's sensitivity to splices (0.76 / 0.69) is under the 0.80 it had to reach.
  Read beside the rule: a detector that tells splices from untouched replies well above chance (CI lower bounds 0.73 /
  0.65) scores the infill's edits exactly at chance (0.50 / 0.50) and no higher than their own unedited sources.
- Where its top window falls (the code's first run lacked the baseline; added and rerun, AUCs identical): inside the
  infill's edited region in 0.73 / 0.45 of edits, and inside the same region of the untouched source in 0.73 / 0.48. It
  is drawn to the name in any clip; edits are located no more often than untouched audio. `paste_wide` 0.87 / 0.71.

### D2: a stronger detector, on fresh material (rules fixed 27 Nov 2026, after D1's results, before any D2 feature)

D1's detector was not sensitive enough for its rule. D2 adds the signals W6b showed a splice leaves, and is tested on
units D1 never touched. Features: D1's window plus, at the window's centre, the level difference (dB) and the log-mel
distance between the 100 ms before and the 100 ms after, and the same at +/- 50 ms (a step shows at the centre, not
around it). Training: W6 and W6b's splices (W1d and W1c's units, both pairs; positives within 20 ms of a cut, negatives
as D1) and their untouched `regen` clips. HistGradientBoosting (300 iterations, seed 4). Test: W7's brand units (other
words, other carriers): (i) W7's `paste` + `paste_wide` against `regen`; (ii) W7's `learned_slot` edits against
`regen`; (iii) the edits against their `src`.
- **D2:** the detector finds splices if (i) >= 0.80; then the infill's edits **escape** it if (ii) <= 0.60, **are found**
  if (ii)'s CI lower bound > 0.60, partly found between; inconclusive if (i) < 0.80. Per pair.

### T1 result (`t1_{member_k,bn,gu}`: 480 tool runs on W1d's sources, all measured; `score.py t1`, `outputs/ps_optional/t1_report.json`): **the shipped tool reproduces the measured method in both pairs**

Over W1d's 92 broken units per pair: the tool aligned every word (0 failures) and kept the input's samples outside the
hole in all 480 runs.

| | hi like gold | hi fc3 | ta like gold | ta fc3 |
|---|---|---|---|---|
| W1d's job (`learned_slot`, stored grid) | 0.87 | 0.89 | 0.84 | 0.90 |
| **`fix_word.py`** (re-encoded waveform) | **0.88** [0.82, 0.94] | 0.88 | **0.86** [0.79, 0.92] | 0.90 |

- T1-a: tool - job +0.01 [-0.06, +0.09] (hi), +0.02 [-0.05, +0.10] (ta). T1-b: other words +0.007 / +0.001. T1-c: pitch
  jump at the cuts, median tool - job +0.07 / -0.15 st. T1-d: name-region ECAPA -0.001 / -0.001. Re-encoding the
  waveform and aligning it again cost nothing measurable: what `fix_word.py` does is what W1d measured.

### W7, read after the rule: is the respelled brand more English, or only different?

"Like gold" in W7 measures closeness to the respelling. Each W7 clip also carries MMS-English's GOP of the brand's Latin
spelling over the brand's frames (`gop_eng`). Respelled (`regen`) minus Latin-written (`src`), CIs by brand:
- Hindi: +0.03 [-0.03, +0.09] over all units, **+0.19 [+0.11, +0.28] over the broken ones**: where the voice misread the
  Latin brand, the respelling also moves it towards its English pronunciation (words and acronyms alike).
- Tamil: -0.05 [-0.09, -0.01] over all units, +0.03 [-0.01, +0.07] over the broken ones: the Tamil respelling gives the
  brand its Tamil-English pronunciation (how a Tamil speaker says it), not a more English one.
So a "fixed" brand in Hindi is closer to English; in Tamil it is the brand as a Tamil speaker would say it. Which one a
listener counts as correct is for the native review, not for an English recogniser (MMS-eng on Indian-accented speech).

### W8 result (`w8_{member_k,bn,gu}`: 1,920 clips of 128 fresh Tamil items; `score.py w1 --items fixword_w8.jsonl --primary slot_guard`, `outputs/ps_optional/w8_report.json`): **passes; length policy v2 adopted**

120 broken units of 384 (brands 46 of 144, of which acronyms 3 of 18; names 74 of 240).

| | like gold | fc3 | brands | names |
|---|---|---|---|---|
| src | 0.00 | 0.17 | | |
| regen | 1.00 | 0.90 | | |
| learned_slot | 0.81 [0.73, 0.88] | 0.87 | 0.85 | 0.78 |
| rate | 0.83 [0.76, 0.90] | 0.85 | 0.91 | 0.78 |
| **slot_guard** (primary) | **0.86** [0.79, 0.92] | 0.85 | 0.89 | 0.84 |

- **W8-a..d pass:** like gold 0.86 (CI lower 0.79), fc3 within 0.10 of `regen`; every edit keeps the source's samples
  outside the hole, other words 0.887 vs the source's 0.889; pitch at the cuts -0.001 st vs the source's joins; name-region
  ECAPA 0.632 vs `regen` 0.641.
- **W8-e passes, as a gain:** `slot_guard` - `learned_slot` +0.05 [+0.02, +0.09].
- **Adopted:** `fix_word.py --length policy2` (the default from now): Tamil holes `max(learned slot, rate)`, Hindi the
  learned slot (Hindi names lose 0.10 with the guard: W1c, W1d). Read beside it (after the rule, W2b's two arms): on real
  studio recordings the guard neither helps nor hurts Tamil (0.68 vs 0.69, new word heard); the learned slot stays the
  better choice there in Hindi.

### D2 result (`detector.py --d2`: 48,000 training windows from W6 + W6b; tests on W7's 144 brand units per pair; `outputs/ps_optional/d2_report.json`): **inconclusive by the rule again (splice AUC 0.68 / 0.74)**

| AUC against untouched `regen` (CI by item) | Hindi | Tamil |
|---|---|---|
| (i) splices (W7's `paste` + `paste_wide`) | 0.68 [0.63, 0.73] | 0.74 [0.71, 0.77] |
| **(ii) the infill's edits (`learned_slot`)** | **0.50** [0.46, 0.55] | **0.55** [0.51, 0.59] |
| (iii) the edits against their sources | 0.51 | 0.57 [0.53, 0.60] |
| sources against `regen` (both untouched) | 0.50 | 0.49 |

- The added level and spectral steps did not make the detector more sensitive on the fresh brands (0.68 / 0.74 against
  D1's 0.76 / 0.69 on names), so the rule cannot rule. Read beside it: in Hindi the edits again score at chance; in
  Tamil slightly above (0.55, CI lower 0.51), where the splices score 0.74. These are W7's Tamil edits with the learned
  hole, the arm that failed W7-a (0.75; too short for English clusters); W8's guard was adopted after them and is not in
  this test.
- Across D1 and D2: trained detectors find splices well above chance (0.68-0.76) and the infill's edits at or near chance
  (0.50, 0.50, 0.50, 0.55). Neither reached the 0.80 sensitivity the rules asked of an adversary, so the claim stays a
  reading, not a pass.

### W2c: a brand term in a real studio recording (rules fixed 27 Nov 2026, before any W2c audio)

The PS's case in its own words: "a mispronounced name or brand term in an existing clean recording". W2b covered names
in real recordings, W7 / W8 brands in our replies. W2c puts brands into real recordings: W2b's design on fresh
sentences (IndicTTS parquet index 3, 80 per language, 3-12 s), the new word a brand's native respelling
(`build.py realedit-brands`: Hindi W7's 48, Tamil W7's and W8's 96). Arms: `orig`, `codec`, `tts`, `noref_rate`,
`noref_slot`, `noref_guard` (max(slot, rate)); **primary: length policy v2** (Hindi `noref_slot`, Tamil `noref_guard`).
"New word heard" also counts the brand's Latin spelling in Whisper's transcript (for the edit and `tts` alike).
- **W2c-a..d:** W2's four rules with the primary arm, per language.
- **Fixing a brand term in a real recording holds (automatic)** in a language if W2c-a to W2c-d pass. Reported:
  `noref_slot` against `noref_guard` in both languages; `noref_rate`.

### D3: a detector on learned speech features (rules fixed 27 Nov 2026, after D1 / D2, before any D3 feature)

D1 / D2 (log-mel, level and spectral steps) found splices at 0.68-0.76, under the 0.80 an adversary needed. D3 uses
WavLM-large (layer 6, 20 ms frames): a frame's feature is [mean of the 5 frames before, mean of the 5 after, their
absolute difference] (3 x 1024); logistic regression (features standardised, balanced classes, C = 0.1, seed 4).
Training as D2 (W6 + W6b's splices, positives within 20 ms of a cut; their `regen` clips and far splice frames as
negatives); clip score = the largest frame probability at least 200 ms from the ends; test on W7 as D2 (the third
design tested there: each round made the adversary stronger, which makes "the edits escape" harder to claim, not
easier). `detector.py --d3` in a GPU job.
- **D3:** the detector finds splices if (i) W7's splices against `regen` >= 0.80; then the infill's edits **escape** it
  if (ii) <= 0.60, **are found** if (ii)'s CI lower bound > 0.60, partly found between; inconclusive if (i) < 0.80.
  Per pair; W7's `learned_slot` edits (the Tamil ones are the short-hole arm that failed W7-a).

### D3 result (`d3_wavlm`: 40,320 training windows from W6 + W6b; tests on W7's 144 brand units per pair; `outputs/ps_optional/d3_report.json`): **passes in both pairs: the infill's edits escape a trained splice detector**

| AUC against untouched `regen` (CI by item) | Hindi | Tamil |
|---|---|---|
| (i) splices (W7's `paste` + `paste_wide`) | **0.83** [0.79, 0.87] | **0.82** [0.78, 0.86] |
| `paste` / `paste_wide` | 0.84 / 0.83 | 0.80 / 0.84 |
| **(ii) the infill's edits (`learned_slot`)** | **0.54** [0.49, 0.59] | **0.53** [0.46, 0.59] |
| (iii) the edits against their sources | 0.52 | 0.51 |
| sources against `regen` (both untouched) | 0.52 | 0.52 |

- (i) >= 0.80 in both pairs: a detector on learned speech features finds splices it never saw, on words and carriers it
  was not trained on. (ii) <= 0.60 in both pairs: it tells the infill's edits from untouched replies about as well as it
  tells two untouched renderings apart (0.52). This includes W7's Tamil edits with the short learned hole.
- With D1 / D2 (log-mel detectors, not sensitive enough for their rules, edits at 0.50-0.55): the automatic answer to the
  PS's "can the edit be found" is no, by every detector we built, while each of them finds splices. The listener test
  itself (the PS's measure) is the one-listener reading of L1 and the unrated packs.

### D4: the trained detector on real studio recordings (rules fixed 27 Nov 2026, before any D4 feature)

D3's question for the PS's own case, a real recording. Splices are built as the real listening packs' cut-paste
control: the original recording with the new word's region cut from the `tts` re-recording of the sentence (its MMS
span, `realedit_job spans`) pasted over the old word's aligned span (5 ms crossfades). Training: W2's sentences
(IndicTTS file 0, `w2_main` + `w2_spans`): positives within 20 ms of a splice's cuts; negatives 10 random frames per
original and per codec-only clip, and splice frames >= 100 ms from the cuts. D3's features and classifier (WavLM-large
layer 6, logistic regression). Test: W2b's sentences (file 1, `w2b_main` + `w2b_spans`), per language: (i) splices
against the originals; (ii) the `noref_slot` edits (W2b's primary) against the originals; (iii) the edits against the
codec-only clips (every sample through the codec: what the edit's region alone shares with them).
- **D4:** the detector finds splices if (i) >= 0.80; then the edits **escape** it if (ii) <= 0.60, **are found** if
  (ii)'s CI lower bound > 0.60, partly found between; inconclusive if (i) < 0.80. Per language.

### D4 result (`d4_real`: 3,420 training windows from W2's 95 sentences; tests on W2b's 66 Hindi / 74 Tamil sentences; `outputs/ps_optional/d4_report.json`): **passes, narrowly: the edits escape by the rule (0.596 / 0.595 <= 0.60)**

| AUC (CI by sentence) | Hindi | Tamil |
|---|---|---|
| (i) splices (the `tts` word pasted into the original) against the originals | **0.985** [0.97, 1.00] | **0.99** [0.98, 1.00] |
| **(ii) the `noref_slot` edits against the originals** | **0.596** [0.53, 0.66] | **0.595** [0.53, 0.66] |
| (iii) the edits against the codec-only clips | 0.53 [0.46, 0.60] | 0.55 [0.47, 0.63] |
| codec-only clips against the originals (nothing edited) | 0.56 [0.50, 0.62] | 0.56 [0.49, 0.62] |

- A TTS word pasted into a human recording is found almost always (0.985 / 0.99; the one listener of L1 caught 6/8).
  The infill's edits are under the rule's 0.60, but only just, and their CIs sit above 0.5: the detector tells them from
  the original slightly. What it picks up is the codec: clips that went through OmniVoice's codec with nothing edited
  score about the same against the originals (0.56), and the edits are hardly told from those (0.53 / 0.55). The edit
  itself adds little beyond the codec's trace in its region; the codec's trace is what a careful listener could hear.

### W2d: undo the codec's colour in the edited region of a real recording (rules fixed 27 Nov 2026, before any W2d audio)

D4: in a real recording, what a detector picks up is the codec (codec-only clips 0.56 against the originals; the edits
0.60, and hardly told from codec-only clips). The edit's region is OmniVoice's decode; the rest is the studio recording.
W2d estimates the codec's local response and undoes it in the region only: over the 1.5 s on each side of the hole
(outside it), the long-term spectrum of the codec-only clip against the original's gives H(f) = sqrt(P_codec / P_orig)
(STFT 1024 / 256 at 24 kHz, smoothed over 9 bins, clipped to [0.5, 2]); the edit's region (the cuts +/- 20 ms) is
filtered by 1 / H and crossfaded back (20 ms); every sample outside it stays the edit's (the original's). Arm
`noref_slot_eq` from W2b's `noref_slot` (run `w2d_eq`, `realedit_job --source-run w2b_main --stages eq,measure`), measured
as W2b; D4's detector, retrained exactly as in D4, scores both.
- **W2d-1 (less detectable):** per language, AUC(`noref_slot_eq` vs originals) <= AUC(`noref_slot` vs originals) - 0.03,
  and the paired clip-score difference (eq - edit) has a CI (by sentence) below 0.
- **W2d-2 (nothing lost):** against `noref_slot`: new word heard >= -0.05, other words >= -0.02, WavLM-SV of the region
  >= -0.02, and the median pitch jump at the cuts against the original's <= 0.5 st.
- **Adopted** in `fix_word.py` for recordings edited without a prompt (real recordings) if W2d-1 and W2d-2 pass in both
  languages; otherwise reported only.

### W2d result (`w2d_eq`: 140 EQ'd edits of W2b, measured; `d4_eq`: D4's detector retrained, its D4 numbers reproduced exactly; `outputs/ps_optional/w2d_report.json`): **W2d-1 fails; not adopted**

| | Hindi | Tamil |
|---|---|---|
| codec response H over the hole's context, mean | -0.21 dB | -0.19 dB |
| AUC against the originals: `noref_slot` / `noref_slot_eq` | 0.596 / 0.595 | 0.595 / 0.598 |
| clip score, eq - edit (CI by sentence) | +0.003 [-0.007, +0.013] | +0.001 [-0.006, +0.007] |
| W2d-2 (new word, other words, voice, seams against the edit) | passes (all diffs 0 or within 0.001) | passes (SV -0.002) |

- Undoing the codec's long-term colour changes nothing a detector sees: the colour is small (about -0.2 dB on average)
  and is not what D4 picks up. The codec's trace in a real recording is finer than a spectral envelope (its noise floor,
  phase, transient detail) and is not removed by an EQ. Reported as a negative; `fix_word.py` is unchanged.

### W2c result (`w2c_main`: 147 fresh sentences, 71 Hindi / 76 Tamil, 735 edits and controls; `score.py w2 --run w2c_main --primary noref_slot|noref_guard`, `outputs/ps_optional/w2c_*_report.json`): **brand terms in real recordings: holds in Hindi; Tamil fails W2c-a (the brand heard 0.54 vs a TTS re-recording's 0.68)**

| | hi fc3 | hi heard | ta fc3 | ta heard |
|---|---|---|---|---|
| `tts` (the whole sentence re-recorded) | 1.00 | 0.65 | 1.00 | 0.68 |
| `noref_slot` | **0.99** | **0.70** | 0.99 | 0.53 |
| `noref_rate` | 0.96 | 0.70 | 1.00 | 0.55 |
| `noref_guard` | 0.96 | 0.70 | **1.00** | **0.54** |

- **Hindi (primary `noref_slot`): W2c-a..d pass.** The brand is heard as often as in a TTS re-recording; other words 0.905
  vs the original's 0.911; pitch at the cuts -0.07 st vs the original's joins; WavLM-SV of the region 0.931 vs the
  codec-only control's 0.939.
- **Tamil (primary `noref_guard`): W2c-a fails** on "heard" (0.54 < 0.68 - 0.10); fc3 1.00, and W2c-b..d pass (other
  words 0.776 vs 0.769; pitch +0.13 st; SV 0.922 vs 0.937, within 0.02). No length rule reaches the re-recording here
  (0.53-0.55). Whisper writes the brand in Latin in 2 of 76 clips in both arms: the gap is not a script artefact. A
  Tamil-script brand inside a human Tamil recording is recognised less often than in a fully synthetic sentence; with
  names (W2b) the edit matched the re-recording (0.69 / 0.69).
- Reported: the blind spectral finder puts its top change inside the edited region in 0.24 (hi) / 0.22 (ta) of edits,
  against 0.09 in the originals' same regions and 0.13-0.14 in codec-only clips: on brands in real recordings the
  edits are somewhat more salient than W2b's names were.
- After the rule (reported as such): the Tamil gap is even across brand shapes (short words 0.71 vs the re-recording's
  0.84, long 0.42 vs 0.58, acronyms 0.25 vs 0.38), so it is not a hole length the guard misses. The comparison arm is
  easier for Whisper throughout: in the TTS re-recording it recovers the *other* words in 0.815, against 0.769 in the
  human original (Hindi 0.904 vs 0.911). An edit keeps the human recording around the word, and in Tamil that recording
  is harder for this recogniser; the rule's comparison carries that handicap. W2 found no gain from a voice prompt (`ref`).
