# written_form: learn the written form from how the voice says it

Direction §2 of `reports/Part 3 improvement and novelty directions.md` (outer repo). Branch `research/part3-voice-written-form`;
own ledger `outputs/written_form/campaign.json`; own cluster folder `workdir/member_a/member_c_part3_written_form/`.

**Question.** Once the frontend writes the right words, does the *written form* of a word change how the frozen Part 2
voice (OmniVoice under a `pvc_mix` prompt) says it, and can a small trained model choose, per word, the form this voice
says right? Three instances: English words (§2.1, Q1 "right language"), fact readings (§2.2), names (§2.3).

**Rules kept throughout.**
- The chooser is trained and picks one form from text before synthesis. No selection among generations at inference
  (`ps.md` §6.3). Round-trip synthesis only builds training labels.
- Labels come from recognisers of a different family than the project's judge: Whisper-large-v3 (encoder-decoder,
  OpenAI) and MMS-1b-all CTC (wav2vec2, Meta). Indic-Transcribe is never a label source or selector; it is loaded only for
  final evaluation.
- Only the eval set's `validation` split is read. `test`, the 50 mid-term listening replies and the 57 name recordings
  are not used for building or choosing anything.
- Every LLM that writes training data is open, frozen and recorded (`spell.py` writes the prompt, model folder digest and
  settings to its `report.json`).
- Rules written before the audio they judge (below). A pilot may change the *next* stage's rule, never its own.

## Instance 1: English words (§2.1)

**Targets** (`build.py targets`): plain words the gold labels mark English that stay in Latin letters in the gold spoken
text, located by offset (`payment`, `Sorry,`, `account-ல` with its Tamil suffix kept). Capitals (KYC), single letters,
camel-case brands, names and fact readings are excluded (other decisions). 160 E1 replies (80 per pair; agent sources,
>= 3 native words, >= 2 targets, no Latin run longer than 4 words, <= 45 spoken words; seed 4) and a pool of 923 other
validation replies. 1,449 word types; 20% of types held out by a hash of their spelling (`word_fold`).

**Forms.** `L` Latin (today's frontend); `N` native-script loan spelling from Sarvam-M (open; the PS's baseline LLM),
IndicXlit top-1 when its answer does not parse; `X` IndicXlit top-1 (spelling-source control). The CMU-phoneme form
(`[B EY1 S]`) is a later exploratory arm.

**Measures per target word** (`job.py`):
- `W` Whisper recovery: the reply's Whisper transcript (its language, task transcribe) holds the word, in Latin letters
  or in native script (scored on CPU by `score.py`, script-agnostic sound key).
- `G` native GOP: MMS (hin / tam adapter) CTC goodness of pronunciation of the best native loan spelling over the word's
  frames (forced alignment of a fully native reference). High = said with the language's own sounds (an Indian
  rendering of the loanword).
- `E` English GOP: MMS eng adapter, the Latin letters over the same frames. High = close to English orthography;
  reported, not a criterion (it rewards non-Indian English, which Q1 penalises).
- Side measures: GOP of the non-target words (does the change hurt the rest of the reply), ECAPA cosine to the voice's
  prompt, duration.

### E1: uniform script ablation (rules fixed 24 Nov 2026, before any audio)

Design: 160 replies x arms {L, N, X} x 6 voices (5 Part 2 `pvc_mix` voices: team speaker `member_k`, `v3_bn_male_bn`,
`v3_gu_female_en`, `v3_gu_female_gu`, `v3_gu_male_en`; plus the benchmark's FLEURS voice) x 2 seeds. Seeds depend on
(reply, voice, rep) only, so arms share seeds. Per reply, every measure is averaged over the 5 Part 2 voices and 2 seeds
(FLEURS reported separately); 95% CIs by a bootstrap over replies (10,000 resamples, seed 4), per pair.

- **E1-a (does uniform native beat Latin?)** N - L on W and on G. "Native wins" in a pair if both CIs are above 0, or
  one is above 0 and the other's CI includes 0 with a point estimate above -0.02 (W) / -0.05 (G). "Latin wins" by the
  mirror rule. Otherwise "no uniform winner".
- **E1-b (safety)** a winning arm must not lower the non-target words' mean GOP by more than 0.05 nor the ECAPA cosine
  by more than 0.01 (point estimates), and must not add failed clips.
- **E1-c (does the best form depend on the word?)** per word type with >= 3 occurrences in E1, the type's mean N - L on
  W computed separately on two halves of the Part 2 voices (`member_k`, `v3_bn_male_bn` vs `v3_gu_female_en`,
  `v3_gu_female_gu`, `v3_gu_male_en`); types labelled N / L / tie at |d| >= 0.25. Per-word variation is "real" if
  Cohen's kappa between the halves' labels is >= 0.4 *and* both N and L labels occur among the types where the halves
  agree on a non-tie label, the minority label covering >= 20% of those types. If real, E2 (a trained per-word chooser)
  is run; if not, the uniform result of E1-a is the policy and the report says the form is a per-language, not a
  per-word, choice.
- **E1-d (spelling source)** X - N on W and G, reported; no rule.

Listening: blinded A/B packs of L vs N (25 replies per pair, team speaker) are made for native listeners; until they are
rated, every conclusion here is "by the automatic proxies".

### E1 result (runs `wf_e1_a/b/c`, 5,760 clips, none failed; `score.py e1`)

Part 2 voices, per-reply means, N - L [95% CI]:

| | W (Whisper recovery) | G (native GOP) | other words' GOP | ECAPA | seconds | E1-a | E1-b | E1-c |
|---|---|---|---|---|---|---|---|---|
| ta-en | +0.025 [0.006, 0.045] | +0.112 [0.093, 0.132] | +0.020 [0.004, 0.037] | -0.003 | +0.57 | native wins | safe | kappa 0.30: not real |
| hi-en | -0.003 [-0.016, 0.010] | -0.011 [-0.055, 0.028] | -0.062 [-0.087, -0.039] | +0.000 | +0.14 | no uniform winner | not safe | kappa 0.47 on 2 decided types |

- E1-c in hi-en passes the rule's letter on **two** agreed decided types (one each way); the rule set no minimum count. That
  is not evidence of per-word variation and is not reported as such. Without the seven leaked spellings (below) it fails
  (kappa 0.31, one decided type). E1 has about three occurrences per type and W is near ceiling in Hindi: E1-c is
  underpowered, which is what E2 is for.
- Spelling source (E1-d): IndicXlit top-1 (X) does as well as Sarvam-M in Tamil (X - L: W +0.038 [0.012, 0.068],
  G +0.098; X - N: W +0.014 [-0.006, 0.038], G -0.014 [-0.027, -0.002]). The frontend's own transliterator suffices.
- The voice matters in Hindi: N - L on W is +0.028 [0.010, 0.048] for FLEURS, about +0.01..+0.02 for the four v3 voices
  and -0.063 for the team speaker's fast prompt (8.2 s per reply against 11-15 s), which also loses 0.23 GOP on the
  reply's other words under N. The Hindi safety failure is that one voice.
- Leak found after the audio: seven of Sarvam-M's answers that passed the sound-key check are translations or garbles
  (`delay`→देरी, `provide`, `validity`, `authorities`, `sugar`, `successfully`, `accept`; now `build.LLM_REJECT`). E1 is
  scored as run; without those types (`--exclude-keys`) every E1-a and E1-b outcome is unchanged
  (`outputs/written_form/e1_report_sensitivity.json`).
- Mechanism: OmniVoice's text tokenizer reads a Latin English word as about one whole-word token (1.02 tokens per word)
  and its native spelling as 6 (Hindi) to 9 (Tamil) byte-level tokens (`features.py`).

### E1 control: duration-matched Latin (`L@`)

Native Tamil spellings make replies 0.57 s longer. `L@` speaks the Latin text in exactly the seconds its N clip took
(`job.py --match-run`). Reported, no rule: if `L@` recovers most of N's gain, the gain is time, not script.

Result (`wf_e1m_a/b`, the four training voices; `c` reported with E2): the generator's `duration` only bought about half
of N's extra time after its own silence trimming (Tamil: L@ - L +0.26 s, N - L@ +0.29 s). Tamil: the native-GOP gain is
script (N - L@ +0.100 [0.078, 0.122] of +0.112); the other words' gain is time (L@ - L +0.017 [0.007, 0.027], N - L@
+0.000); the Whisper gain splits about 40/60 time/script, neither part with a CI above 0. Hindi: at matched time native
script still costs the other words (N - L@ -0.075 [-0.105, -0.046]).

### C1: confirmation of the Tamil policy on the test split (rules fixed 25 Nov 2026, before any C1 audio)

The policy E1 points to, fixed now: **in ta-en, an English plain word is written by IndicXlit's top choice** (the
frontend's own transliterator; no LLM at run time); hi-en keeps Latin. C1 reads the eval set's `test` split once, for
evaluation only: every agent-side test reply with a target (218 ta-en, 231 hi-en; `build.py confirm`). Arms `L` and `X`
(IndicXlit top-1), 5 Part 2 voices, 1 seed. Measures as E1, plus the project's judge (Indic-Transcribe core, native mode)
transcribing every clip, scored by the same sound-key matcher; the judge is reported, never used to choose.

- **C1 confirms the Tamil policy** if X - L, Part 2 voices, per-reply means, has W CI above 0 and G CI above 0, and passes
  E1-b's safety bounds. Reported alongside: the judge's English-word recovery X - L, and the same numbers in Hindi (no
  Hindi policy is tested).

**C1 result (`wf_c1_*`, 4,490 clips, none failed; IndicConformer `wf_conf_c1_*` and judge `wf_judge_c1_*` added for
reporting; `score.py c1`): not confirmed.** ta-en X - L, per-reply means over the 5 Part 2 voices:

| Whisper W | MMS native GOP | IndicConformer | judge (Indic-Transcribe) | other words' GOP | ECAPA |
|---|---|---|---|---|---|
| +0.009 [-0.016, 0.032] | +0.121 [0.102, 0.141] | +0.039 [0.028, 0.050] | +0.026 [0.016, 0.035] | -0.000 | -0.001 |

The rule needed Whisper's CI above 0, and it is not. Three of four recognisers, the project's judge among them, hear
English words better in Tamil script; the English-dominant one is neutral (F1 showed Whisper favours English readings).
hi-en (report only): W -0.001, IndicConformer -0.001, judge -0.008 [-0.018, 0.002], GOP +0.100, other words -0.032.

### E2: per-word chooser (rules fixed 25 Nov 2026, before any E2 audio)

Design (`build.py mixed`): 918 pool replies (not E1), each spoken twice per voice, every English word native in one
version and Latin in the other (random per word, seed 4), so each occurrence has both outcomes in each voice.
Voices: training `member_k_pvcmix`, `v3_bn_male_bn`, `v3_gu_female_en`, `v3_gu_female_gu`; held out `v3_gu_male_en` (Part 2)
and FLEURS. Word types: 20% held out by spelling hash. Native forms: Sarvam-M unless rejected, else IndicXlit top-1.

- Score of a form for an occurrence in a voice: `s = W + 0.5 G` (G missing: -3).
- Chooser (`chooser.py`): logistic regression on PCA-128 of frozen MuRIL vectors (word in context, word alone) and
  OmniVoice-tokenizer counts per form; trained per pair on training types and voices, weighted by |s_N - s_L|;
  regularisation by 5-fold cross-validation grouped by word type.
- Baselines: always Latin, always native, the pair's best uniform form on the training data, and a lookup table (a
  seen type's training majority; unseen types get the uniform form).
- **E2 passes in a pair** if, on held-out types in the held-out Part 2 voice, chooser - best uniform >= +0.03 in `s`
  with CI above 0, and chooser - table has CI lower bound above -0.01. Otherwise the policy is the uniform form and the
  report says a per-word choice adds nothing measurable for this voice family.

### E2 result (runs `wf_e2_*`, 11,016 clips, none failed; `chooser.py table|train`, `outputs/written_form/e2_report.json`)

**E2 fails in both pairs.** Held-out types, held-out voice `v3_gu_male_en`, chooser - best uniform (in `s`):
hi-en +0.011 [-0.042, 0.063], ta-en -0.001 [-0.045, 0.043]. Cross-validation chose the strongest regularisation
(C = 0.001) and the chooser mostly writes native (78% / 75%). The best uniform form on the training data is native in
**both** pairs.

Reported beside the rule:
- On *seen* types in the held-out voice, a type's preference learned on the four training voices carries over:
  chooser - uniform ta-en +0.063 [0.035, 0.089], hi-en +0.027 [0.005, 0.050]; table - uniform +0.021 / +0.012. Per-type
  effects correlate across voices (split halves of the training voices: 0.34 ta / 0.23 hi; training voices to the held-out
  voice: 0.28 / 0.44). Per-word preferences exist and transfer to an unseen speaker; text features (MuRIL, tokenizer
  counts) do not predict them for unseen words at this data size (about 1,000 training types per pair).
- Word level vs reply level: with half of a reply's English words native (E2), native helps every Hindi voice, the team
  speaker included (W +0.010..+0.028, G +0.06..+0.14). Switching a whole reply (E1) hurt the team speaker's fast prompt in
  Hindi. Tamil: G favours native in every voice; W is mixed per voice on this broader pool (-0.040..+0.025).
- 72-73% of the English tokens of the unseen `test` replies are types seen in E2 training: a lexicon learned from the
  voice covers most of real text; new words would take the uniform form.

### E2b: second look (exploratory, frozen 25 Nov 2026 before reading its held-out numbers)

`explore_features.py` compared four text models by cross-validation grouped by type on E2's *training* types only
(training voices). Only one beat uniform native: **ta-en, character 2-4-gram TF-IDF of the Latin word + ridge
(alpha 10)**, CV gain +0.023 [0.011, 0.037]; nothing beat uniform in hi-en. That model, trained on all ta-en training
types, is now read once on the held-out types in the held-out voice and FLEURS (`explore_features.py --heldout`).
Whatever it shows is a second look at a set already used for E2's rule: a lead for a fresh-word round, not a result.

Result: nothing. ta-en held-out types, gain over uniform native: held-out voice -0.001 [-0.059, 0.055], FLEURS +0.012
[-0.035, 0.057], training voices -0.011 [-0.038, 0.016] (the model chose Latin for 30% of occurrences). The
cross-validated signal on training types does not reach new words. E2's negative stands.

## Instance 2: fact readings (§2.2)

**Spans** (`build.py facts`): ID and PHONE facts of validation replies outside E1 whose code has >= 4 characters and a
digit and whose reading is found in the gold spoken text; 75 per pair, two thirds with a repeated digit (seed 4).
150 spans: 85 digit codes, 25 ten-digit mobiles, 40 codes with letters.

**Candidates** (all Appendix B readings, made by the identifier reader's own `spell`; R01's readings are consumed, not
re-decided): `en` English digit words + Latin letters (today); `en_dbl` the same with double / triple; `nat` the pair's
digit words (Hindi / Tamil); `nat_dbl`; `en_script` the *same English words written in the native script*
(`नाइन वन`, `ஒன் எய்ட்`) with native-script letter names; `en_script_dbl`; `en_natletters` today's reading with only the
letters in native script. Double forms only on spans with a repeated digit; letter forms only on codes with letters.

**Measure.** "Code heard": the code's characters in order in the recogniser's transcript (`codes.py`: numerals, number
words 0-99 in three languages, English digit words in native script, double / triple, letter names in either script;
Tamil-script letters stand for every letter they can be). Label recognisers: Whisper-large-v3 and IndicConformer-600m
CTC (AI4Bharat; run on CPU). Indic-Transcribe (the project's judge) is read only for the final report of a winner.

### F1: pilot (rules fixed 24 Nov 2026, before any audio)

Design: 150 spans x their candidates x 3 Part 2 voices (`member_k_pvcmix`, `v3_bn_male_bn`, `v3_gu_female_en`) x 2 seeds.
Per span and arm, `h` = share of the 6 clips in which the code is heard. 95% CIs by a bootstrap over spans.

- **F1-i (a fixed reading helps)** within a pair and shape (`mobile`, `digits`, `alnum`; double arms on the repeated-digit
  subset), an arm with mean `h_arm - h_en >= +0.03` whose CI is above 0 under Whisper *and* whose CI is above 0 under
  IndicConformer. If IndicConformer cannot be run, the rule needs Whisper's CI above 0 and the report says one recogniser.
- **F1-ii (the best reading depends on the span)** cross-fitted on seeds: per span choose the arm with the best `h` on
  seed 0 (ties: the class's best fixed arm on seed 0), score it on seed 1, and the reverse; compare with the best fixed
  arm per pair and shape chosen the same way. A per-span gain >= +0.02 with CI above 0 (Whisper) justifies a trained
  ranker; otherwise a fixed per-class table is the result, reported with its ablation, and the report says learning
  adds nothing here.
- **F1-iii (safety)** a carried arm must not lower the ECAPA cosine by more than 0.01.

### F1 result (runs `wf_f1_*` + `wf_conf_f1_*`, 4,740 clips, none failed; `score.py f1`)

- **F1-i: no arm passes in any class.** The two label recognisers disagree in sign about the reading *language*: in
  ta-en digits, native digit words are heard better by IndicConformer (+0.17 [0.09, 0.26]) and worse by Whisper
  (-0.19 [-0.27, -0.11]); `en_script` and native letters show the same split. Each recogniser favours readings in its own
  dominant language (the ASR-family confound), so neither can label the language of a reading; only listeners can.
- Within one language, double / triple (R03's hand-off) is not shown to help: ta-en digits `en_dbl` +0.05 (Whisper),
  +0.03 (IndicConformer), both CIs include 0; hi-en mobiles -0.11 / +0.06.
- **F1-ii** passes only in ta-en codes with letters (23 spans; cross-fitted +0.065 [0.007, 0.130], Whisper). With the
  confound above and 23 spans, no ranker is trained; this is left as a follow-up that needs listener labels.
- **F1-iii** ECAPA never drops (all arms within +0.02).
- Today's English digit-by-digit reading stays. Codes with letters are the weak class in Tamil (W 0.50, IndicConformer
  0.17 under today's reading).

## Instance 2b: why the voice fails a code (diagnostic, no rule)

Codes lost under every arm are listed with their shapes (R03 found losses concentrate on doubled codes alone in short
phrases).

## Instance 3: names (§2.3)

The 57 name reference recordings are answers: they are not used here. The intended pronunciation comes from an
external gold spelling instead: Aksharantar's test named entities of Indian origin (`AK-NEI`, gold native spelling).

### N1: pilot, spelled vs spoken accuracy (rules fixed 25 Nov 2026, before any audio)

Design (`build.py names`, `names-arms`): 240 names (120 per pair, lowercase Latin key of >= 3 letters, seed 4) in one
fixed native carrier per pair; arms `N` the gold spelling, `X1`..`X3` IndicXlit's beam top 3 (the frontend writes `X1`
for a name outside `names.tsv`), `L` the Latin name; 3 Part 2 voices (`member_k_pvcmix`, `v3_bn_male_bn`,
`v3_gu_female_en`), 1 seed. Measure: `Gg` = MMS GOP of the *gold* spelling over the name's frames in a clip.
A candidate clip is "spoken like gold" when its `Gg` is at least the gold clip's `Gg` (same voice) minus 0.25.
A name's candidate is spoken like gold when it is in at least 2 of the 3 voices. CIs by a bootstrap over names.

- **N1-a (measurement)** among names whose `X1` spelling differs from gold, the share whose `X1` is spoken like gold.
- **N1-b (headroom for a chooser)** the share of all names where `X1` is not spoken like gold but `X2` or `X3` is. If it is
  >= 0.10 with CI lower bound > 0.05, a trained n-best chooser for names is the next step; otherwise the result is that
  the choice among IndicXlit's spellings does not matter to this voice, and name work belongs to the spelling model.
- **N1-c (reported)** the same share for `L` (the name left in Latin letters).

### N1 result (runs `wf_n1_*`, 3,600 clips; `score.py n1`)

| | hi-en | ta-en |
|---|---|---|
| IndicXlit top-1 spelled exactly as gold | 68/120 (57%) | 57/120 (48%) |
| IndicXlit top-1 spoken like gold, all names | 0.84 [0.78, 0.91] | 0.83 [0.76, 0.89] |
| N1-a: spoken like gold when spelled differently | 0.63 [0.50, 0.75] | 0.67 [0.54, 0.78] |
| N1-b: X1 not like gold, X2 or X3 is | **0.13 [0.075, 0.20]: passes** | 0.10 [0.05, 0.16]: fails (lower bound = 0.05) |
| N1-c: Latin spoken like gold | 0.59 | 0.88 |
| Whisper hears the gold spelling: N / X1 / L | 0.85 / 0.75 / 0.66 | 0.76 / 0.70 / 0.66 |

Spelling accuracy understates what the voice says right by about 30 points: a name measure has to be acoustic. In Hindi
an n-best chooser has headroom; N1-b is an oracle count (best of three on the same clips), so a trained chooser must be
judged cross-fitted. Tamil names left in Latin are spoken like gold as often as IndicXlit's spelling by this GOP, but
Whisper hears them less (0.66 vs 0.70): the two proxies disagree there.

### N2: a trained n-best chooser for Hindi names (rules fixed 25 Nov 2026, before any N2 audio)

N1-b passed in Hindi only, so N2 is Hindi only. Training names: 480 more Indian-origin named entities (`AK-NEI`) from
the same Aksharantar test file, none sharing a key with N1's names (Latin key of >= 3 letters; seed 4), each spoken as
the gold spelling and IndicXlit's top 4, in N1's carrier and N1's three voices (`build.py names --tag n2`). Label of a candidate: the share of the three voices in which
it is spoken like gold (N1's GOP rule).

- Chooser (`names_chooser.py`): logistic regression on text-only features of a candidate against the name's top-1
  (rank, IndicXlit score and its gap to the top, sound-key distance, length difference, and the spelling changes that
  separate them: vowel length, anusvara vs nasal + virama, nukta, virama count). At inference it picks the candidate
  with the highest predicted probability among the top 3; it never sees audio.
- Test: N1's 120 Hindi names (Aksharantar test, never used to train), using N1's existing clips: a name scores 1 when its
  chosen candidate was spoken like gold (2 of 3 voices).
- **N2 passes** if chooser - top-1 >= +0.04 with a bootstrap CI over names above 0. Otherwise IndicXlit's top choice
  stays and the report says the voice's name errors are not fixable by re-ranking its n-best with text features.

**N2 result (`wf_n2_*`, 7,200 clips; `names_chooser.py`, `outputs/written_form/n2_report.json`): fails.** On N1's 120
Hindi names the chooser left IndicXlit's top choice for 14 names and gained nothing: 0.000 [-0.033, 0.033] (top-1 spoken
like gold 0.84). The 480 training names replicate N1's measurement: top-1 spelled as gold 0.60, spoken like gold 0.84
[0.80, 0.87], 0.59 when spelled differently; oracle headroom 0.10 [0.08, 0.13] (top 3), 0.12 (top 4). The headroom is
real but text features do not find it.
