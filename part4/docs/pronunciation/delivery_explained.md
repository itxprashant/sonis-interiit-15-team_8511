# Delivery evaluator: pace and question by pitch

*Part 4 optional direction "Delivery". Built 28 Nov 2026, in `part4/final-best` at commit `8f96e19`.*

## 1. What the problem statement asks

Part 4 lists three optional directions under "Room to go further". The first is:

> **Delivery:** judge if speech has a requested pace or tone, or the prosody that a sentence needs, such as a question marked only by pitch.

We built two of these:
- **Pace:** is the speech slow, normal or fast?
- **Question by pitch:** does the sentence end with the rising pitch of a yes/no question?

Tone is not covered.

These directions earn no results points. They count toward the judged "Novelty & depth: rest of system" criterion (6 points). The scored criteria stay the three in the output contract (naturalness, pronunciation, speaker similarity), so the delivery tool writes its own file and does not touch the scored outputs.

## 2. What the tool does

`delivery/` is a command-line tool. It uses no model and no training, and it takes well under a second per clip on CPU.

```sh
python -m delivery.score --input_manifest inputs/manifest.csv --output delivery.csv
```

It reads the normal Part 4 manifest (`clip_id, audio_path, language, text`), plus two optional columns: `requested_pace` and `question`. It writes one row per clip.

### Pace

1. **Count the syllables in the text.** In Hindi and Tamil script a syllable is a vowel letter, or a consonant that is not silenced by a virama (्) or pulli (்). So कमल = 3 and पत्ता = 2.
2. **Find the time actually spent speaking.** An energy detector marks the 25 ms frames that contain speech and removes silence and pauses (gaps of 0.25 s or more).
3. **Articulation rate** = syllables ÷ seconds of speech.
4. **Compare with native read speech** (FLEURS). The tool labels a clip *slow* below the 10th percentile and *fast* above the 90th:
   - Hindi: normal is 4.65–7.40 syllables per second, median 5.80.
   - Tamil: normal is 4.40–7.23 syllables per second, median 5.91.

**Why not just divide syllables by clip length?** Because silence would then count as slow speech. A TTS that pads 1 s of silence onto each end would look slow even if it talks fast. That naive measure is our comparison point.

### Question by pitch

In Hindi and Tamil, a yes/no question can be marked only by pitch: तुम घर जा रहे हो? vs तुम घर जा रहे हो। A statement usually ends level or falling, and a question ends rising.

1. **Track the pitch with Praat**, in semitones relative to the speaker's own median, so voices of any height are comparable.
2. **Measure the final rise:** the pitch over the last 0.2 s of voiced speech, minus the low point of the 0.5 s before it.
3. **If the rise is above a threshold** (Hindi 0.81 st, Tamil 0.96 st), mark `ends_high`. If the text ends in "?", `prosody_ok` says whether the clip actually ended high.

## 3. How we know it works

Natural audio comes with no "true pace" or "true question" labels, so we made audio where we know the answer, starting from real FLEURS read speech (60 dev and 60 test sentences per language):

| Test | How it was made | What a good measure does |
|---|---|---|
| **Speed** | Each sentence played at 0.80×, 0.90×, 1.00×, 1.12× and 1.25× (pitch unchanged, Praat) | Ranks the 5 versions in order, with the right ratios |
| **Silence** | The same sentence with and without 0.7–2.8 s of added silence (before, after, and one pause inside) | Gives the same rate both times |
| **TTS speed** | MMS-TTS speaking the same text at 5 speaking rates | Ranks them in order |
| **Questions** | Each sentence resynthesised with its last 0.3 s bent up +2, +4 or +6 semitones, or down −3, against an unchanged copy. Words, voice and timing are identical | Scores rises above the control and falls below it |

**Dev and test were kept apart.** Three settings were chosen on dev sentences only:
- the shortest gap that counts as a pause;
- the rise definition, from 9 candidates;
- the question threshold.

Test sentences were measured once.

## 4. Results (test sentences, 95% confidence intervals)

| | Hindi | Tamil |
|---|---|---|
| Pace ranks the 5 speeds correctly (rank correlation) | 1.000 | 1.000 |
| Pace error on the speed ratio | about 1.4% | about 0.6% |
| **Our pace when silence is added** | **unchanged (≈ 0%); 2% of clips change label** | **unchanged; 3% change label** |
| Naive pace (syllables ÷ clip length) when silence is added | 15% slower; 25% change label | 15% slower; 28% change label |
| Detects a +6 semitone question rise (AUC; 0.5 = chance) | 0.74 [0.68, 0.82] | 0.87 [0.81, 0.94] |
| Detects a +2 semitone rise | 0.60 | 0.71 |
| A −3 semitone fall (below 0.5 means correctly scored as not rising) | 0.34 | 0.25 |

**What this means.**
- **Pace is solid.** It is accurate and silence does not fool it, while the naive measure is fooled badly.
- **Question by pitch is a moderate signal.** Statements already end in very different ways: some fall a lot, some are level. So only a clear rise (around 4–6 semitones or more) is caught reliably. Real yes/no questions often rise that much, but the tool should flag and rank clips, not deliver verdicts.

## 5. What it found on our Part 4 test set (300 clips, 5 systems)

| System | Hindi pace (syllables/s) | Hindi clips labelled fast | Tamil pace | Tamil clips labelled fast |
|---|---|---|---|---|
| Human (team member) | 6.9 | 27% | 6.2 | 0% |
| Indic Parler-TTS | 7.0 | 27% | 6.5 | 30% |
| MMS-TTS | 7.2 | 37% | 6.1 | 0% |
| OmniVoice | 6.6 | 7% | 6.4 | 0% |
| **Sarvam Bulbul v3** | **9.1** | **100%** | 6.8 | 30% |

- **Sarvam Bulbul v3 Hindi is much faster than native read speech:** every one of its 30 Hindi clips is above the 90th percentile.
- **MMS-TTS cannot ask a pitch-only question.** Its text vocabulary has no punctuation, so "?" and "." give identical input and identical audio.
- **Our set cannot test questions.** Only one Tamil text ends in "?", and no system (not even the human) ends high on it. That's most likely because Tamil marks that question with a word ending rather than with pitch.

## 6. Honest notes

**What we changed after seeing results.** All of it is disclosed in the scripts and in the report:
1. **The first silence test was flawed.** It padded every speed of a sentence identically, so it could not show the effect of silence. We added the with/without-silence comparison.
2. **Bug: digital silence.** Padding made of exact zeros pulled the noise estimate down, so background noise counted as speech and the rate dropped 14%. Fixed: exact-zero frames are now ignored when estimating levels.
3. **Bug: clips with no silence.** A clip with no silence at all had nothing to estimate a noise floor from. Fixed: the floor is capped at 25 dB below the loud level.

After each fix, the pause setting was re-chosen on dev. The runs before the fixes are kept in the evidence (`*_before_*` files).

**Limits.**
- **The question rises are artificial.** They were added by resynthesis, because natural pitch-only questions are almost absent from the data (3 in all of FLEURS).
- **The pace norms come from read speech.** Conversational speech is naturally faster, so a chatty TTS may be labelled "fast".
- **Tone is not covered.**

## 7. Where everything is

| What | Where |
|---|---|
| The tool, its settings and tests | `delivery/` (`README.md`, `params.json`, `tests/`) |
| Validation scripts and the item list | `experiments/delivery/` (`run_all.sh` reruns everything in about 30 min) |
| Report section | `PART4_TECHNICAL_REPORT.md` §5.6 |
| Evidence (results, Part 4 per-clip output, pre-fix runs) | `8_delivery/` in `pronunciation_evidence.zip` (goes in `evaluation.zip`; not in git) |
| Working audio and caches | regenerated by `experiments/delivery/run_all.sh` (not in git) |
