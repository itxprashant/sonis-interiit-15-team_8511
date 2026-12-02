# 16 — Adapter blend-back (LoRA scale beta < 1)

## What was tried
Inference pilot B (bars fixed before running; `../15_separate_guidance/code/decide.py`). The trained adapter raised
predicted MOS and lowered CER but pulled the voice away from the enrollee. Blend-back scales the LoRA by beta before
merging (0 = base OmniVoice, 1 = the trained adapter); the deep language prompts' additive terms (layers >= 1) are
scaled by beta too, their layer-0 embeddings kept; at beta 0 the prompts are off (exactly the base model). Code:
`load_model_beta` in `../15_separate_guidance/code/guide.py`.
- dev24 (480 items), A-nn model with blend 0.5 inference, beta in {0, 0.25, 0.5, 0.75} vs 1. Bar (fixed before
  running): Part 4 speaker similarity (hi+ta) gain >= +0.24 and Part 4 naturalness >= -0.03; winner = the largest
  passing beta (keeps most of the training).
- v4b confirmation (720 items) of beta 0.75 on the A-nn, GOP-loss and codebook-independent models.
- Round 3 (folder 18): three continuation checkpoints were also evaluated at beta 1.0 (`_b1`) next to 0.75.

## Outcome
- dev24: beta 0.75 passed (Part 4 speaker similarity +0.391 against the +0.24 bar); beta 0.5 and lower failed the
  naturalness bar.
- v4b: the speaker-similarity gain of beta 0.75 held on every trained model, with CER not significantly different.
- Round 3: beta 1.0 was below the round-2 reference at 0.75 on speaker similarity for all three checkpoints tried
  (e.g. c4 55k: Part 4 speaker similarity hi -0.347, ta -0.463), confirming 0.75.

## In the final pipeline?
Yes: blend-back 0.75 (`src/inference`, final adapter loaded with beta 0.75).

## Files
`code/` = the original code, copied with paths replaced by `${P2_WORK_DIR}` / `${P2_ROOT}` (it refers to the original project layout and does not run inside this repository).
