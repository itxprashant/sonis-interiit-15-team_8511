# 04 — Other TTS models as the cloning stage: IndicF5, Dhee-IndicF5, SPRING_F5 (and EZ-VC as converter)

**Status: rejected** — OmniVoice stays the TTS of the final pipeline.

## What was tried

The round-1 prompt-side cascade with OmniVoice replaced by an F5-TTS-family model, everything else unchanged (same
v4 sentences, seeds, Seed-VC conversions). Nothing trained; each model at its released defaults (32 NFE steps,
CFG 2, sway -1, speed 1).
- IndicF5 (`ai4bharat/IndicF5`): 11 Indian languages, **no English**.
- Dhee-IndicF5 (`dheeyantra/dhee-indic-f5` @ b169ad1a, CC-BY-NC-4.0): an IndicF5 fine-tune that adds Indian English.
- SPRING_F5 (`SPRINGLab/SPRING_F5` @ 898dd2a5, Apache-2.0, own F5-TTS v1 code; its 12 s reference clip bypassed).
- Converter variants per model: base Seed-VC, the round-1 B-ws / B-it fine-tunes, and EZ-VC (`SPRINGLab/EZ-VC`,
  CC-BY-NC-4.0) as an alternative zero-shot converter.

F5 prompts: enrollment part + 0.3 s + converted native part, each cut to <= 7.5 s at a Whisper-large-v3 word boundary
(the cut text = the Whisper words). This prompt-cutting recipe is the one the final pipeline's joined prompt reuses
(`src/inference/` joined prompt, each part <= 7.5 s at a word). Zero-shot F5 = the whole enrollment, not clipped.

## How it was run

`code/eval_indicf5.py prep | gen | score | page | report [--model indicf5|dhee|spring] [--subset listen|all]`
(prompt cutting and scoring in the OmniVoice environment, generation in a separate F5 environment).
Only the 45-item listening subset of v4 (5 items per direction, 15 per target language) was run.

## Outcome

On the 45 items, IndicF5 and Dhee-IndicF5 have much higher CER than OmniVoice with the same prompts (cascade CER
0.345 / 0.208 vs 0.059), and IndicF5 cannot read English. SPRING_F5 is close to OmniVoice on CER with no better speaker
similarity. EZ-VC was not better than Seed-VC. n = 15 per language: indicative only, so no F5 model justified
switching TTS; OmniVoice and Seed-VC stay.
