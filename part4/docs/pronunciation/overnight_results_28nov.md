# Overnight results, 27–28 Nov 2026 (pronunciation, Part 4)

> **Historical document**, written during the work and kept as it was. Folder names such as `pronunciation_phase2_dump/` refer to `experiments/pronunciation/<folder>/` in this repo; `TTSCOMP/` is the repo root. The story in one place: [README.md](README.md).


**Decision taken in the morning (28 Nov): option C.**
- Clip score = the single worst sound.
- Hindi ear = IndicConformer.
- Tamil ear = MMS-1b letters.

Being put into `TTSCOMP/pronunciation/` (phase 7).

## Glossary

| Term | Meaning |
|---|---|
| Ear | The acoustic model the scorer reads. |
| GOP | How much better the intended text fits the audio than its best one-sound rival. |
| One-error AUC | P(a clean clip scores above the same sentence with one error). 0.5 = chance. |
| D1 / T1 | The error is written into the text; the audio is clean (dev / test). |
| D2 / T2 | The error is in the audio (MMS-TTS speaks it); the text is clean (dev / test). This is the Part 4 case. |

All CIs are 95% bootstrap over sentences (1000 draws, seed 0).

## 1. Every ear scored once, every sound stored (phase 2)

| | |
|---|---|
| Experiment | 4 ears × 2 languages × all dev and test sets, scored once. Every checked sound and its GOP is stored, so later studies re-analyse instead of re-running. |
| Folder | `pronunciation_phase2_dump/` |
| Result | All 6 runs done by 05:25. A self-check matched each engine's own score on every run. |
| Lost time | The Mac slept on battery from about 01:00 to 03:27; no data was lost. |
| Conclusion | The stored data is trustworthy: the studies below reproduce every earlier number exactly (e.g. T2 0.550 / 0.581 / 0.565 / 0.542). |

## 2. Which ear? (phase 3a, rule fixed before any number was seen: best D2 AUC at worst-10%)

| Ear | D2 dev | T1 text test | T2 audio test | T4 word ID |
|---|---|---|---|---|
| Hindi: xnpx phonemes (old) | 0.571 | 0.669 | 0.550 | 0.620 |
| Hindi: **IndicConformer** | 0.594 | 0.802 | 0.583 | 0.595 |
| Hindi: Vakyansh | 0.536 | 0.522 | 0.532 | 0.520 |
| Tamil: **MMS-1b letters** | 0.625 | 0.656 | 0.565 | 0.870 |
| Tamil: IndicConformer | 0.626 | 0.834 | 0.541 | 0.860 |
| Tamil: Vakyansh | 0.551 | 0.561 | 0.529 | 0.590 |

- The rule picks IndicConformer in both languages, but neither lead is real:
  - Hindi +0.024 [−0.023, +0.070];
  - Tamil +0.001 [−0.044, +0.043].
- **Conclusion:** no ear clearly hears spoken errors better at this recipe. Vakyansh is clearly worst everywhere.

## 3. Why 10%? (phase 3b: worst single sound … plain mean, chosen on dev)

The **single worst sound** wins dev for every main ear. Gain over worst-10% on test:

| | Text errors, T1 FLEURS | Text errors, our human speakers | Audio errors, T2 |
|---|---|---|---|
| xnpx Hindi | +0.215 [+0.194, +0.236] | +0.209 [+0.110, +0.273] | +0.002 [−0.039, +0.043] |
| IndicConformer Hindi | +0.152 | +0.170 | +0.006 |
| MMS Tamil | +0.207 [+0.186, +0.230] | +0.169 [+0.086, +0.227] | **+0.054 [+0.016, +0.094]** |
| IndicConformer Tamil | +0.133 | +0.078 | +0.007 |

- **Conclusion:** worst-10% was not the best recipe. The single worst sound is a large, test-confirmed gain on text errors and never hurts.
- **Open risk:** whether a one-sound score tracks listener 1–5 ratings as well is untested, because we have no ratings.
- Figure: `pronunciation_phase3_studies/results/sweep.png`.

## 4. Ears compared at the new recipe (post-hoc, not pre-registered)

| Paired difference vs IndicConformer, worst sound | D2 | T2, 1 error | T2, 3 errors | T1 text |
|---|---|---|---|---|
| MMS Tamil | **+0.079 [+0.032, +0.131]** | **+0.070 [+0.017, +0.119]** | +0.070 [+0.017, +0.119] | −0.103 |
| xnpx Hindi | −0.031 [−0.083, +0.018] | −0.036 [−0.085, +0.013] | +0.014 | −0.070 |

- **Conclusion:** in Tamil, MMS hears spoken errors better than IndicConformer at this recipe. In Hindi, IndicConformer is at least as good everywhere. That is the basis of option C.
- **Caveat:** D2/T2 audio is MMS-TTS, the same family as the MMS ear. The T3 test (section 8) checks this.

## 5. Errors by type (phase 3c)

- Spoken errors are hard for every ear: AUC 0.45–0.67 by type.
- Hindi nasal errors are near chance for all ears.
- Tamil retroflex/dental ("place") is the weak contrast. In T4 word ID it scores 0.53–0.56, while length and double consonants score 0.92–1.00.

## 6. Controlled comparisons (phase 3d, same ear, same audio)

- Worst-10% vs plain mean: about 0 on spoken errors; +0.006 [+0.003, +0.009] on text errors.
- Robust word matching vs the old prefix swap: no difference on our sets, because every pair word matched exactly. It matters only for odd inputs (the stress test).

## 7. Speed (phase 3e) and explanations (phase 6)

**Speed** (`pronunciation_phase3e_timing/`; s per 10 s of audio, 3 CPU threads):

| Ear | s per 10 s | Peak RAM |
|---|---|---|
| xnpx | 0.62 | 3.3 GB |
| IndicConformer Hindi | 0.49 | 2.7 GB |
| IndicConformer Tamil | 0.78 | 2.6 GB |
| MMS-1b | 1.70 | 4.8 GB |
| Vakyansh | about 0.35 | about 2 GB |

All are far faster than real time, so speed decides nothing.

**Explanations** (`pronunciation_phase6_explain/`). Flags are rebuilt exactly as the package makes them. Error positions come from a text diff, which agrees with the stored D2 error words on every row.

| One spoken error, T2 | Top flag in the error word (Hit@1, no threshold) | Chance | Right contrast named | Clean clips flagged |
|---|---|---|---|---|
| IndicConformer Hindi | 0.27 [0.21, 0.35] | 0.06 | 0.83 | 31% |
| MMS Tamil | 0.35 [0.27, 0.43] | 0.09 | 0.95 | 57% |

- **Conclusion:** the flags are 3–5× better than chance and usually name the right contrast, but they are not reliable on a single spoken error.
- The MMS flag threshold (−2) over-flags clean audio; a per-ear threshold set on dev would fix this.
- Time accuracy cannot be checked without hand-marked times.

## 8. Still running: T3, Indic Parler-TTS spoken errors

| | |
|---|---|
| Purpose | Tests whether MMS's Tamil lead survives on a TTS family nothing was tuned on. |
| Design | Same 100 sentences per language and the same errors as T2. |
| Verdict rule | Fixed before scoring: **HOLDS** / **GONE** / **INCONCLUSIVE**. |
| Folder | `pronunciation_t3_parler/` |
| Progress | Hindi audio done; Tamil about 14:00. Then scoring and evaluation run automatically, about 20 min. |
| If GONE | The Tamil half of option C rests only on the tie at worst-10%, plus MMS's word ID. |
