# 25 -- Loudness stage on the denoised enrollment (kept)

**In the final pipeline: yes** -- step 1, after the DeepFilterNet 3 denoising (folder 24) and before donor retrieval
(final module: the loudness stage of the final pipeline -- phrase stage, event stage, make-up stage, parameters in its
config). `code/` holds the scripts exactly as run (they read the working folder's sibling directories, so they are
provenance, not runnable here); the final stages reproduce their outputs bit for bit (every stage output, maximum
sample difference 0).

## Why
The 24 Hindi / English dev enrollments all peak at exactly 0.9 (peak-normalised upstream) yet differ widely in
integrated loudness, and output loudness follows the enrollment's (correlation 0.94 across enrollees). Inside an
enrollment some phrases and short events are much louder than the rest, and denoising lowers the overall level.

## What was tried (2026-12-01; experiment log E1-E10 in `EXPERIMENT_LOG.md`)
- E1-E3: measurements (loudness across and inside enrollments, sudden loud events).
- E4: phrase-level limiter against the median of long phrases (it had to skip files without enough long phrases;
  10 ms look-ahead reached only 27 % of the planned reduction at the onset, 75 ms look-ahead 97 % -> 75 ms).
- E6: 50 ms event stage using local context (it catches short events inside phrases, the phrase stage's blind
  spot).
- E7: both stages referenced to the median of the WHOLE file (team's request): no file skipped.
- E8: phrase cap at the median (T = 0 dB) -- the final phrase setting (smaller reductions, T = 2-3 dB, were barely audible).
- E9: make-up stage: one constant gain so the integrated loudness is >= the original's, then a look-ahead peak limiter at
  0.9 -- final.
- E10: WavLM-SV similarity of every processed version to the original enrollment (kept close to the original).

Final settings: phrase = speech runs separated by >= 150 ms pauses, reference = median BS.1770 momentary loudness of the
whole file, hard cap T = 0 dB, look-ahead 75 ms, attack 25 ms, release 250 ms; event = 50 ms window >= 10 dB above the
whole-file median, capped at median + 7 dB (pad 20 ms, look-ahead 25 ms, attack 8 ms, release 100 ms); make-up =
smallest constant gain to reach the original's integrated loudness, limiter ceiling 0.9, look-ahead 5 ms, release 50 ms.

## Limits
Not run through the cascade before it was added to the final pipeline: the v4b evaluation of the final pipeline (folder
28) was generated WITHOUT the loudness stage. The only quality measure is WavLM-SV between original and processed
enrollments, which is compressed near 1. Release spill: part of a phrase's reduction carries into the next phrase.
Sample: 24 enrollments.
