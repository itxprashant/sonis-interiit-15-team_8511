# How the pronunciation score is calculated, and why it can be near zero

> **Submitted system (this branch):** Hindi = Option C, as described here. Tamil = **P6** by default (`pronunciation/p6_tamil.py`: MMS Tamil + CDAC w2v-BERT + IndicConformer CTC, scaled, worst 3%); the Tamil analysis in this doc is Option C (MMS-1b letters, worst sound), available as `--tamil_method optionc`. P6 was chosen on Kathbath text-error tests and has not been run on spoken errors (see `docs/PART4_FINAL_METHODS.md` §5). The point about order still holds for P6 (Spearman uses only the ranking), and P6's worst-3% clip score has the same kind of rating limitation; the Tamil numbers below are for MMS alone.

*Frozen scorer (option C): Hindi IndicConformer, Tamil MMS-1b letters, score = the single worst sound. All numbers below are the scorer's real values for three clips of our Part 4 test set (`PART_FOUR_DATASET`), taken from the stored per-sound results.*

## 1. The calculation in four steps

**Step 1: find the sounds worth checking.** The scorer walks through the text and marks every sound that has a meaning-changing partner from the problem statement's list:

| Contrast | Example |
|---|---|
| Aspiration | प ↔ फ |
| Retroflex vs dental ("place") | ट ↔ त |
| Vowel length | ि ↔ ी |
| Nasalisation | ू ↔ ूँ |
| Gemination (double consonant) | पता ↔ पत्ता |

A 15-second clip has about 110–120 such sounds.

**Step 2: GOP for each checked sound.** The acoustic model listens to the whole clip and gives two numbers:
- how well the audio fits the **text as written**: log P(text | audio);
- how well it fits the **same text with just that one sound swapped** for its partner. If a sound has several possible partners, the best-fitting one is used.

**GOP = log P(text as written) − log P(text with the swap)**

- **Positive GOP:** the audio fits the written sound better. Good.
- **Negative GOP:** the audio fits the *partner* sound better. The sound is likely mispronounced.

GOP is a difference of log-probabilities in natural-log units, so it has no fixed range. A GOP of +10 means the written version is e¹⁰ ≈ 22,000 times more likely than the swap. A GOP of −14.7 means the swap is e¹⁴·⁷ ≈ 2.4 million times more likely.

**Step 3: turn each GOP into a 0–1 confidence.** confidence = sigmoid(GOP) = 1 / (1 + e^(−GOP))

| GOP | −15 | −5 | −2 | 0 | +2 | +5 | +10 |
|---|---|---|---|---|---|---|---|
| Confidence | 0.0000003 | 0.007 | 0.12 | 0.50 | 0.88 | 0.993 | 0.99995 |

**Step 4: clip score = the confidence of the worst sound.** One clearly wrong sound is enough to pull the clip down, however long the sentence is.

## 2. A good clip: 0.964

**Clip 1 (`clip_0293`):** Hindi, a team member reading, 13.4 s.

- **115 sounds checked.**
- **No sound has a negative GOP.** The lowest is +3.29 and the median is +11.5.

The five lowest:

| Word | Contrast checked | GOP | Confidence |
|---|---|---|---|
| **मना** | vowel length | **+3.29** | **0.964** |
| मिनटों | nasalisation | +3.44 | 0.969 |
| साइलेंट | vowel length | +3.88 | 0.980 |
| साइलेंट | vowel length | +4.20 | 0.985 |
| बंद | nasalisation | +4.36 | 0.987 |

The most confident sounds reach GOP +30 to +42 (in कार्यक्रम).

**Score = sigmoid(+3.29) = 0.964.** Every checked sound fits its written form better than its partner, so the score is high.

## 3. A bad clip with a real error: 0.000001

**Clip 2 (`clip_0047`):** Hindi, Sarvam Bulbul v3, 8.0 s.

- **121 sounds checked.**
- **5 sounds have negative GOP.** The median is still +10.

The five lowest:

| Word | Contrast checked | GOP | Confidence | At |
|---|---|---|---|---|
| **हूँ** | nasalisation (ूँ vs ू) | **−14.46** | **0.0000005** | 5.2 s |
| हूँ | vowel length (ू vs ु) | −8.80 | 0.0002 | 5.2 s |
| घूम | vowel length | −5.83 | 0.003 | 6.3 s |
| हूँ (an earlier one) | nasalisation | −4.97 | 0.007 | 3.6 s |
| रहा | vowel length | −2.03 | 0.12 | 5.0 s |

**Score = sigmoid(−14.46) ≈ 0.000001.** The model is very sure the हूँ at 5.2 s sounds like हू (no nasal, and short). The same problem appears at 3.6 s, and घूम also looks short. That is a plausible real TTS error, so a low score is deserved.

## 4. A good clip that still got 0.000: why near zero happens

**Clip 3 (`clip_0131`):** Tamil, a team member reading, 14.2 s.

- **117 sounds checked.**
- **115 of 117 are fine.** The median GOP is +8.9.
- **One sound is very negative.**

| Word | Contrast checked | GOP | Confidence | At |
|---|---|---|---|---|
| **வேலைக்குக்** | gemination (க்க vs க) | **−14.71** | **0.0000004** | 12.1 s |
| கிளம்புகிறார்கள் | place | −1.12 | 0.25 | 12.5 s |
| பார்த்துத்தான் | gemination | +0.83 | 0.70 | 10.9 s |
| ஆணி | place | +2.92 | 0.95 | 2.8 s |
| ஒரு | vowel length | +3.20 | 0.96 | 2.3 s |

**Score = sigmoid(−14.71) ≈ 0.000.**

What happened at 12.1 s: the text reads வேலைக்குக் கிளம்புகிறார்கள். The final க் of வேலைக்குக் is a *sandhi* doubling: it joins with the க of the next word. In natural speech that doubling is often light or merged across the word boundary. The model heard a single க, so it judged the doubled form as wrong, with great confidence.

This is our reading; a Tamil speaker should confirm it. A Tamil listener would most likely not call this a pronunciation error. **One borderline sound out of 117 sent a good human clip to zero.**

## 5. Why scores pile up near 0 and near 1

1. **GOP values are large.** A whole-sentence log-probability difference is often ±5 to ±40. The sigmoid flattens anything above +5 to about 1 and anything below −5 to about 0, so most sounds sit at the extremes.
2. **The worst of about 115 sounds is an extreme value.** Even in clean speech, a few sounds per clip are borderline: word boundaries, sandhi, fast connected speech, a fuzzy alignment. Taking the minimum picks exactly those.
3. **So the score behaves almost like a yes/no question:** "is there at least one sound that clearly sounds like its partner?"
   - **No:** about 0.95–0.99.
   - **Yes:** about 0.
   - Only clips whose worst sound sits in the narrow GOP range of about −3 to +3 get an in-between score.

This is why Tamil scores look so low. Tamil text has many sandhi doublings and long words, which give more borderline sounds per clip.

## 6. The same three clips with the other recipes

| Clip | Single worst sound (frozen) | Mean of worst 10% (earlier recipe) | Mean of all sounds |
|---|---|---|---|
| Clip 1, Hindi human, clean | 0.964 | 0.986 | 0.999 |
| Clip 2, Hindi Sarvam, real error | **0.000001** | **0.561** | 0.952 |
| Clip 3, Tamil human, one borderline sound | **0.000** | 0.810 | 0.980 |

- **Single worst sound:** maximally sensitive. It catches the real error in clip 2, but punishes clip 3 just as hard for one borderline sound.
- **Worst 10%:** orders these three sensibly, clean > borderline > real error. It's softer on a single real error, but still ranks it lowest.
- **Mean:** barely moves. One wrong sound among 120 is diluted away.

## 7. What it means for scoring

- **Agreement with listeners is a rank correlation, computed per language.** So the absolute value 0.000 costs nothing by itself, and Tamil being lower than Hindi overall doesn't matter.
- **What matters is the order.** A good clip at 0.000 is *tied with or below* clips that have real errors. That is the ordering problem we measured: with the frozen recipe the human clip outscores TTS clips of the same text only about half the time (48% Hindi, 52% Tamil). With worst 10% it's 55–63%.
- **Why the frozen recipe was still chosen:** on our main dev test (one error inserted into the same sentence) the single worst sound was clearly best, +0.13 to +0.22 AUC over worst 10%. In that test both clips have the same sentence and the same borderline sounds, so the borderline sounds cancel out. Across *different* clips and systems they don't cancel, and that's where the single worst sound is noisy.
- **Word identification is not affected.** The word decision compares the target and contrast sentences directly and never uses this score.

## 8. Decision (29 Nov 2026) and the limitation to state in the report and presentation

**Decision:** keep the frozen recipe, the single worst sound. It was chosen by the dev rule written before any result was seen. Changing it now would be a post-hoc choice made on a weak proxy (one speaker, 30 texts). The trade-off below is stated openly instead.

**The limitation, in one sentence:** the single-worst-sound score is built to *detect an error*, and it does that best. But it is a poor fit for *rating a whole clip*, because one borderline sound (for example a sandhi doubling merged in natural speech) can send a well-pronounced clip to about 0.

**Numbers to show (all from the evaluation evidence, `pronunciation_evidence.zip`):**

| | Single worst sound (frozen) | Worst 10% | Mean (= baseline recipe) |
|---|---|---|---|
| One error written into the text (T1 FLEURS), Hindi / Tamil | **0.954 / 0.863** | 0.802 / 0.656 | 0.800 / 0.834* |
| One error spoken by the TTS (T2, the Part 4 case), Hindi / Tamil | **0.589 / 0.619** | 0.583 / 0.565 | 0.581 / 0.542* |
| Human clip scores above a TTS clip of the same text (our Part 4 set) | 48% / 52% (chance) | 55% / 63% | 56% / 61% |
| The three example clips above (clean / real error / borderline) | 0.964 / 0.000001 / 0.000 | 0.986 / 0.561 / 0.810 | 0.999 / 0.952 / 0.980 |

\* For Tamil, the "Mean" column of the first two rows is the IndicConformer baseline; the others use our Tamil model (MMS-1b).

**How to say it (report / slides):**
- **What it's good at:** the clip score answers "does this clip contain a clearly mispronounced sound?". On that question it beats every alternative we tested: +0.13 to +0.22 AUC when the error is written into the text, and equal or better when it is spoken.
- **What it's weak at:** a 1–5 listener rating is an overall impression. Utterance-level GOP scoring usually *averages* over sounds for that reason (Witt & Young, 2000). Our minimum is sensitive to one borderline sound per ~115.
  - **Proxy:** on our Part 4 set it ranks the human above TTS only at chance, while worst 10% does so 55–63% of the time.
  - **Absolute values:** many clips sit near 0 or near 1. Because agreement is a rank correlation computed per language, the absolute value doesn't matter, but the order does.
- **What we'd do with listener ratings:** pick the clip score by agreement with ratings. Worst 10% is the ready alternative, already in the frozen code as `--aggregate worst10` and tested. Mean is not an option: in Hindi it would make our system identical to the baseline.
- **Unaffected:** word identification (it compares the target and contrast sentences directly and never uses this score) and the explanations (they list the flagged sounds, so a borderline flag is visible and can be checked by ear).

**Caveats to keep with it:**
- The human-above-TTS proxy uses one speaker per language and 30 texts, and assumes listeners rate the human highest.
- The sandhi reading of the Tamil example is ours; a Tamil speaker should confirm it.
- No listener ratings existed before the freeze.
