# Why the pronunciation score should track listeners, and where that argument has limits

> **Submitted system (this branch):** Hindi = Option C, as described here. Tamil = **P6** by default (`pronunciation/p6_tamil.py`: MMS Tamil + CDAC w2v-BERT + IndicConformer CTC, scaled, worst 3%); the Tamil analysis in this doc is Option C (MMS-1b letters, worst sound), available as `--tamil_method optionc`. P6 was chosen on Kathbath text-error tests and has not been run on spoken errors (see `docs/PART4_FINAL_METHODS.md` §5). The argument below still applies to P6 in shape; the Tamil evidence cited (MMS on spoken errors) is for Option C, and is the reason P6's untested spoken-error performance is listed as a limitation.

*For the Part 4 report and presentation (29 Nov 2026). Frozen scorer: GOP over the PS contrasts; IndicConformer for Hindi, MMS-1b letters for Tamil; clip score = the single worst sound. The calculation is explained in `docs/pronunciation/p_score_ex.md`.*

## 1. The proxy argument, the same shape as for speaker similarity

Neither criterion could be tested against listener ratings before the freeze, because none existed. Both rely on a proxy: a measurable ability that should translate into agreement with listeners.

| | Speaker similarity | Pronunciation |
|---|---|---|
| What we can measure | Telling *who* is speaking across different recordings (cross-recording top-1 85.6%, EER 1.94%) | Detecting a known mispronunciation: a correct clip should outscore the same sentence with one error (one-error AUC; spoken errors 0.589 Hindi / 0.619 Tamil) |
| The assumption | A model that recognises the person across recordings will also order TTS clips by how much they sound like the reference | Listeners rate a clip lower when sounds are wrong, especially meaning-changing contrasts, so a scorer that detects such errors orders clips like listeners |
| Tested? | The measurable part, yes; agreement with ratings, no | The measurable part, yes; agreement with ratings, no |

**The pronunciation argument, step by step:**
1. **Listeners penalise wrong sounds.** The PS names the ones that matter: aspiration (pal/phal), retroflex vs dental, double consonants, vowel length and nasal vowels.
2. **A scorer that detects such an error ranks that clip below a correct one.** This is the step our AUC tests verify, with errors inserted on purpose.
3. **So better error detection gives an order closer to listeners'.**

Step 2 is measured. Steps 1 and 3 are assumptions.

## 2. The grey zone: nobody speaks the written form perfectly

Natural speech, human speech especially, is full of **acceptable variation** that doesn't match the spelling:
- connected-speech changes, such as a Tamil sandhi doubling merged into the next word (வேலைக்குக் கிளம்பு...);
- Hindi schwa deletion and reduced vowels;
- nasals assimilating to the next consonant;
- fast, casual articulation.

**Our scorer measures how closely the audio matches the *written* sounds**: the canonical, citation-form pronunciation of exactly the PS contrasts. It does not measure whether a native ear finds the speech correctly pronounced.

### Consequence 1: TTS can legitimately score higher than humans
TTS reads the text literally and canonically, so by the scorer's definition it really is closer to the written form. A model-generated clip getting a higher pronunciation score than a human is therefore *not* a malfunction: it is what canonical correctness means.

On our Part 4 test set, the human clip outscores the TTS clips of the same text only about half the time:

| Clip score | Hindi | Tamil |
|---|---|---|
| Single worst sound (frozen) | 48% | 52% |
| Worst 10% (alternative) | 55% | 63% |

**A concrete case:** a well-pronounced Tamil human clip scored 0.000. The only flagged sound was the sandhi doubling at the end of வேலைக்குக், merged into the next word, as natural speech does. The other 115 of 117 checked sounds were clearly correct.

### Consequence 2: listeners may not see it that way
A native listener hears a merged sandhi or a dropped schwa as perfectly correct, often more natural than a literal reading. For listeners, "correct pronunciation" plausibly means **acceptable to a native ear**, not **identical to the spelling**. Untrained listeners may also blend pronunciation with overall naturalness (a halo effect).

## 3. What this means for the two scored measures

| Measure | Effect of the grey zone |
|---|---|
| **Word identification** (1 point, exact match with the word listeners heard) | **Low risk.** It asks a narrow question (target or contrast?) on a word chosen to differ by one meaning-changing sound. Casual variation rarely flips that. The scorer is right 0.98 of the time when the TTS says the target word. *(Its weak spot is different: when Hindi TTS says the partner word, the whole-sentence prior keeps the answer on the target, 0.21.)* |
| **Agreement with ratings** (Spearman, per language; about 1 point) | **This is where it bites.** If the pooled evaluation data contains human recordings or very natural TTS, the scorer may rank them below more literal TTS while listeners rate them higher. The size of the effect depends on the mix of clips, which we cannot know in advance. |

## 4. Why we kept the frozen recipe anyway

- **It was chosen by a rule written before any result was seen** (best dev one-error AUC). It is the best *error detector* we found: +0.13 to +0.22 AUC when the error is in the text, a tie or better when it is spoken.
- **The alternative (worst 10%) is softer on borderline sounds** and orders humans above TTS more often. But the evidence for switching was a post-hoc proxy (one speaker per language, 30 texts). Switching on that the day before the freeze would itself be weak practice.
- **The trade-off is stated openly** (`docs/pronunciation/p_score_ex.md` §8). Worst 10% is the ready alternative if listener ratings ever become available: it is already in the frozen code (`--aggregate worst10`).

## 5. The framing for the report and slides

> Our pronunciation score measures **canonical correctness of meaning-changing sounds**: how closely the audio matches the written form on exactly the contrasts the PS lists. It detects real errors well (one-error AUC tests on held-out data). It cannot tell an acceptable natural variant (sandhi, schwa deletion) from a true error, so it can score literal TTS above natural human speech. Whether listeners' ratings follow canonical correctness or native acceptability is untested. Word identification, a narrow target-or-contrast decision, is largely unaffected.

**Why this framing helps rather than hurts:**
- **It's an honest, clearly explained limitation,** which the PS explicitly rewards: "a clearly explained negative result can reach a judge score of 4".
- **It explains *why* the human-vs-TTS result looks the way it does,** which is the "deep understanding" the presentation criterion asks for.

## 6. What would settle it

- **Listener ratings on a few dozen clips per language,** human and TTS mixed, compared with the scorer's ranking. The organisers' answers (released 3 Dec) give exactly this for the evaluation items.
- **A variant-aware check:** score human clips with the *spoken* form (for example, sandhi merged) as an accepted alternative, and see whether the human-vs-TTS order flips. That would confirm the cause.
