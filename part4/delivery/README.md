# Delivery evaluator (Part 4 optional direction)

This tool checks two delivery properties of Hindi and Tamil TTS:
- **Pace:** how fast the speech is.
- **Question by pitch:** whether a sentence ends with the rising pitch that marks a yes/no question.

It uses no model and no training, and it runs on CPU in well under a second per clip. It is separate from the three scored Part 4 criteria: the output contract has no delivery criterion. Its output therefore goes in a file of its own.

```sh
python3.11 -m venv delivery/.venv && delivery/.venv/bin/pip install -r delivery/requirements.txt
delivery/.venv/bin/python -m delivery.score --input_manifest inputs/manifest.csv --output delivery.csv
```

**Input.** The Part 4 manifest (`clip_id, audio_path, language, text`), plus two optional columns:
- `requested_pace`: slow, normal or fast.
- `question`: 1 if the clip should be a question. Without this column, a text ending in `?` counts as a question.

**Output.** One row per clip:

| Column | Meaning |
|---|---|
| `articulation_rate` | Syllables per second of active speech, with pauses and silence removed |
| `pace_label` | `slow`, `normal` or `fast` against native read speech |
| `pace_ok` | Whether the label matches `requested_pace` |
| `final_rise_st` | Final pitch rise in semitones |
| `ends_high` | Whether the ending rises above the threshold |
| `question_expected` | Whether the text calls for a question |
| `prosody_ok` | Whether the ending matches what the text calls for |
| `note` | Why a measure is missing, if one is |

## How it works

- **Syllables** are counted from the text: independent vowels, plus consonants not followed by a virama or pulli (so पत्ता counts as 2).
- **Active speech** comes from an energy detector:
  - It works on 25 ms frames.
  - It ignores exact-zero padding and caps the noise floor at 25 dB below the loud level.
  - Gaps shorter than 0.25 s are not counted as pauses.
- **Final rise:** Praat pitch in semitones relative to the clip's median. The rise is the median of the last 0.2 s of voiced speech minus the low point (10th percentile) of the 0.5 s before it.
- **Settings** are in `params.json`:
  - The pause setting, the rise definition (one of 9 candidates) and the question threshold were all chosen on dev data only.
  - The pace norms are the 10th / 50th / 90th percentiles of native FLEURS read speech:
    - Hindi: 4.65 / 5.80 / 7.40 syllables per second.
    - Tamil: 4.40 / 5.91 / 7.23 syllables per second.

## Validation

Validated on audio with known ground truth: `experiments/delivery/`, test split, 60 FLEURS sentences per language. CIs are bootstrap over sentences.

| Check | Hindi | Tamil |
|---|---|---|
| Pace: 5 known speeds of real speech; rank correlation within each sentence | 1.000 [0.999, 1.000] | 1.000 [1.000, 1.000] |
| Pace: speed-ratio error, log2 (0 = exact) | 0.020 | 0.008 |
| Pace: MMS-TTS at 5 speaking rates; rank correlation | 1.000 | 0.997 |
| **Silence robustness:** the same speech with 0.7–2.8 s of silence added; change in measured rate | **≈ 0% (\|log2\| 0.013); 2% of clips change label** | **≈ 0% (0.015); 3% change label** |
| The same check for the naive rate (syllables ÷ clip length) | −15%; 25% change label | −15%; 28% change label |
| Question: AUC of a +6 semitone final rise against the same sentence unchanged | 0.74 [0.68, 0.82] | 0.87 [0.81, 0.94] |
| Question: AUC of a +2 semitone final rise | 0.60 | 0.71 |
| Question: a −3 semitone fall scored as rising (AUC; below 0.5 is correct) | 0.34 | 0.25 |
| Question: real statements flagged as rising at the dev threshold | 0.40 | 0.22 |

**Reading the results.**
- **Pace** is accurate and unaffected by silence, which the naive measure is not.
- **Question by pitch** is a moderate signal. Statements already end in very different ways, so only a clear rise of 4–6 semitones or more is detected reliably. Use `ends_high` to rank and flag clips, not as a verdict.

**On our Part 4 test set** (300 clips, `PART_FOUR_DATASET`):
- Sarvam Bulbul v3 Hindi speaks at a median of 9.1 syllables per second. All 30 of its clips are faster than 90% of native read speech.
- The other systems sit at 6.1–7.2 syllables per second.
- MMS-TTS cannot mark a pitch-only question at all: its vocabulary has no punctuation, so `?` and `.` produce identical audio.

**Limits.**
- The question rises are imposed by resynthesis, not taken from natural questions. Real pitch-only questions are almost absent from FLEURS (3 in total) and from our set.
- The pace norms describe read speech. Conversational speech is faster, so a conversational TTS may be labelled fast.
- Tone, the other part of the PS's "pace or tone", is not covered.
