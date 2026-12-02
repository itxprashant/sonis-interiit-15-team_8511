# 07 — Codebook-independent OmniVoice training (bank applied at inference only)

**Status: rejected** (not in the final pipeline; the final OmniVoice is trained with retrieved bank donors).

## What was tried

Round 2 trained OmniVoice with donors retrieved from the fixed bank (each training speaker's native-donor prompt =
a random pick among its 5 nearest bank speakers, converted by the trained Seed-VC). This experiment asks whether that
bank-specific training matters: the same recipe exactly (from base OmniVoice; LoRA r 32 / alpha 64 + 4 per-language
soft prompts x 32 tokens; 30k steps; batch 16,384 tokens; lr 1e-4 / prompts 1e-3; warmup 1000; prompt weight decay
0.01; seed 42; prompt layouts converted donor 0.40 / converted other-language donor 0.25 / real clip 0.20 / no prompt
0.15; script switch 0.5; English x4) **except the donors**: a random native speaker of the same language and gender
from the whole filtered pool (UTMOSv2 floor + main-ASR CER <= 0.15, built by experiment 08's `pool` stage), with no
bank restriction. Seed-VC = the round-2 B-ws (unchanged; its training never sees a donor).

Evaluation (v4b, 720 items, dual-reference guidance blend 0.5 at inference):
- codebook-independent model + current bank vs the bank-trained proposed model + current bank: does bank-specific
  training matter?
- codebook-independent model + farthest-point bank (experiment 08) vs + current bank: can the bank be swapped without
  retraining?

Code: `code/a_indep.json` (config for the round-2 adapter trainer; the trainer itself is the final one in
`src/training/omnivoice/`). Data inputs (manifests, real clips, target tokens) are those of round 2.

## Outcome

Bank-specific training and bank-independent training ended close to each other on the PS measures, and swapping the
bank without retraining changed nothing significant overall. In the later inference pilots the codebook-independent
model with adapter blend-back 0.75 was roughly equal to the bank-trained and GOP-loss models, and the team continued
with the GOP-loss model, which is trained on retrieved bank donors (see the adapter blend-back experiment). Not in the
final pipeline.
