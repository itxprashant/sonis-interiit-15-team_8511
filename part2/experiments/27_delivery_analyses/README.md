# 27 -- Delivery analyses: expressive prosody, controllable pace, controllable tone, conversational style

**In the final pipeline: no change** (analysis only; nothing trained). The findings motivated the round-3 training on
more conversational and longer targets (round-3 experiment folder) and are reported as capabilities / limits.

## What was measured (2026-11-29, on the then-final blend-recipe system vs public OmniVoice zero-shot)
`code/delivery.py` (sentences written for the test: `code/expr_sentences.json`):
- **expressive prosody** (Hindi, 8 enrollees x 60 sentences): 30 statement / question pairs with the same words
  (`।` vs `?`), 30 particle / filler sentences. Terminal pitch rise (median pitch of the last 20 % of voiced frames minus
  the rest, semitones), particle / filler hit rate in the Whisper transcript, CER, WavLM-SV.
- **pace** (120 v4b hi / ta items x speed 0.8 / 1.0 / 1.25): articulation-rate ratio, CER, WavLM-SV.
- **tone** (same 120 items x calm / warm / urgent): the bank donor replaced by a held-out Rasa clip of the mapped emotion,
  converted into the enrollee by the trained Seed-VC; emotion2vec-plus-large 3-way accuracy, pitch, loudness, rate.
- **conversational vs read**: a WavLM-feature logistic probe trained on Rasa conversational vs read styles, applied to
  outputs of several systems.
PS Appendix A bootstrap, paired where stated. Predicted measures only.

## Outcome
- Particles / fillers: the system reads them.
- Pace: controllable through OmniVoice's speed setting (speed 0.8 -> articulation-rate ratio 0.865, 1.25 -> 1.174) with
  CER unchanged; this is the `--speed` option of the final inference command (default 1.0).
- Question by pitch alone: not carried by the system (no question rise); reported as a limit.
- Tone: not carried through the cascade; the donor's emotion is weakened by the Seed-VC conversion. Reported as a limit.
- Conversational style: the probe rated the trained cascades as less conversational than zero-shot, matching the
  "call-centre / announcement" impression that led to the round-3 training on conversational and longer targets.
