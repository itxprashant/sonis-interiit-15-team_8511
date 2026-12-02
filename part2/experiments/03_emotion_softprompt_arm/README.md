# 03 — Emotion arm: soft prompts only + emotion-matched native prompts (round 1)

**Status: rejected** (not in the final pipeline). Later emotion work (a teammate's text-router "Joint B1" approach) is
a separate experiment and was also not kept.

## What was tried

OmniVoice with per-language deep soft prompts ONLY (no LoRA; the model and audio embeddings frozen), trained on
prompt-side-cascade prompts whose native part is Rasa speech **in the emotion of the target sentence**, converted into
the training speaker's voice by base Seed-VC. Sentence emotion labels came from an open LLM
(Qwen3-4B-Instruct-2507, text only; 6 Rasa emotions + neutral). English targets keep round-1 prompts (no Rasa English).
Data: all eligible round-1 targets (1,519 h; Rasa removed from targets); 7,005 speakers, 64,540 prompts,
41,556 conversions. Training 72k steps at 16,384 tokens per batch (~14.2 h, resumed once from step 8000).

Evaluation: (1) an emotion showcase of 28 held-out Rasa acted sentences (hi / ta x 7 actor emotions x a female and a
male enrollee) where the label is the actor's own; (2) all 360 items of the v4 set with emotion-matched v4 prompts.
Converters compared: base Seed-VC, B-ws, B-it, EZ-VC.

## Code (`code/`)

`emotion_label.py` (LLM labels), `expand_omni.py` (target set), `build_prompts_emo.py` (emotion-matched prompt plan),
`make_pairs_emo.py`, `a_emo.json` (training config for the round-1 adapter trainer in experiment 02 with
`soft prompts only`), `build_emo_showcase.py` (the 28-item showcase), `report_softprompt_emotion.py` (tables).

## Outcome

Training the soft prompts on emotion-matched prompts did not help intelligibility and pulled the voice away from the
enrollee (ECAPA -0.024 [-0.032, -0.016] on the 360 v4 items). No metric here measures emotion and no human listening
test was run, so the arm had no measurable benefit and was dropped.
