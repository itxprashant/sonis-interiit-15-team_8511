# 13 — Guidance blend of two prompts vs one joined prompt (round 2)

## What was tried
Round 1's cascade gave OmniVoice ONE joined prompt: enrollment + 0.3 s + the Seed-VC-converted native donor clips.
Following the closed-loop dual-reference guidance of arXiv 2610.29351, the "blend" decodes two branches together on
OmniVoice's masked iterative decoder: branch A = enrollment prompt, branch B = converted-donor prompt ("anchor"); each
step log p = (1 - lambda) * logsoftmax(CFG_A) + lambda * logsoftmax(CFG_B) (OmniVoice's own CFG, scale 2, shared
unconditional row), and the chosen tokens are written into both branches (`code/blend_listen.py: dual_generate`).

1. Listening comparison on base models (base OmniVoice, base Seed-VC, nearest bank donor), 60 v4b items (5 per
   enrollment -> target direction, 15 per target language): zero-shot, joined, blend lambda 0.33 (the paper's value),
   0.5, and anchor alone (lambda 1).
2. On the strength of (1), the team switched the cascade to blend 0.5 on 2026-11-28, BEFORE OmniVoice round-2 training;
   the training pairs then showed single-prompt layouts only (converted donor alone 0.40, converted other-language donor
   0.25, the speaker's real clip 0.20, no prompt 0.15; round 1's joined layout dropped).
3. Controlled comparisons on v4b (720 items): base models blend vs joined (S2b vs S2) and the trained A-nn system
   blend vs joined (S7 vs S7j).

## Outcome
The blend lowered CER, with no WavLM-SV change, but on the trained model it moved the voice away from the enrollee
compared with the joined prompt (ECAPA -0.026; Part 4 speaker similarity hi -0.36, ta -0.53). Blend 0.5 was the
inference of the round-2 systems and (with separate guidance, folder 15) of the frozen-candidate system of 2026-11-29.
On 2026-11-30 the team, after listening, chose the joined prompt for the final pipeline (each part cut to <= 7.5 s at
a word); that decision is described in `23_joined_prompt_vs_blend/` and `28_final_pipeline_v4b_evaluation/`.

## In the final pipeline?
No: the final pipeline uses the joined prompt (`src/inference`). Note: the final OmniVoice adapter's lineage was trained
on the blend-era single-prompt pair layouts.

## Files
`code/` = the original code, copied with paths replaced by `${P2_WORK_DIR}` / `${P2_ROOT}` (it refers to the original project layout and does not run inside this repository).
