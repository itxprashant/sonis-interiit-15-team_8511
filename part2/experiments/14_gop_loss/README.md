# 14 — Token-domain GOP (goodness-of-pronunciation) loss for OmniVoice (arm A-gop)

## What was tried and why
OmniVoice predicts discrete codec tokens, so a waveform pronunciation scorer cannot pass gradients into it. The team
added a fourth round-2 OmniVoice run, A-gop = A-nn exactly (same pairs, seed 42, LoRA r 32 + 4 soft prompts from base,
30k steps, warmup 1,000) plus a loss computed in the token domain (`code/configs/a_gop.json`; smoke config
`code/configs/a_gop_smoke.json`):
1. A small CTC letter recogniser that READS CODEC TOKENS (8 codebook embeddings summed, x2 upsampled, 6 Transformer
   layers, d 384; letters of Devanagari / Tamil / Latin + space, PS text normalisation), trained on real target tokens
   of all four languages (60k clips per language, main or alt script at random), then frozen. The recogniser used is
   the second training run (AdamW lr 3e-4, no random-token noise, 51,247 steps / 75 min); a first run (lr 1e-3, 0-30 %
   random-token noise) did not learn and was not used.
2. Inside OmniVoice training the recogniser reads each sample's audio region with OmniVoice's predictions at the masked
   positions, straight-through (argmax forward, softmax backward). Loss per sample = CTC(y)/|y| + mean over 6 sampled
   letters of log(1 + sum over 4 same-script rival letters exp(LL(rival sequence) - LL(y))) (a soft -log sigmoid(GOP),
   clipped at 50). Total = audio cross-entropy + 0.1 x GOP loss, from step 1,000.
Risk stated before the run: the model can learn to please the recogniser rather than to sound right; the independent
checks are Whisper / main-ASR CER and the Part 4 pronunciation scorer.

## Outcome
- Against A-nn under the same inference (blend 0.5, nearest donor; v4b, 720 items) the GOP loss had no measurable
  overall effect; the Part 1 language gained in intelligibility (Bhojpuri main-ASR CER -0.004 [-0.007, -0.001]).
- **The recogniser reads codec tokens**: its held-out greedy CER on unseen speakers (PS normalisation, main or alt
  script at random) is 0.20-0.40 across the four languages. So the GOP term carries a letter-level signal; its small
  overall effect is a property of this form and weight of the loss, not of a broken judge.
- The team's rule was to prefer the GOP-loss model if it was not clearly worse; it became the base of the
  2026-11-29 frozen candidate and of the round-3 continuation runs (folder 18). Its checkpoint 30000 is the shipped
  final OmniVoice adapter. Round 3 also had a no-GOP run (c6; folder 18).

## In the final pipeline?
Yes in training (the final adapter is A-gop checkpoint 30000, with the 0.1 x GOP term; code in `src/training/omnivoice`,
recogniser weights `weights/gop_recognizer` (large-files folder) = the recogniser above), although the GOP term had no measurable effect.

## Files
`code/` = the original code, copied with paths replaced by `${P2_WORK_DIR}` / `${P2_ROOT}` (it refers to the original project layout and does not run inside this repository).
