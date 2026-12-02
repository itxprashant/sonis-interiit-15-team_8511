# 01 — Round-1 cascade candidates (untrained models), language-contrastive guidance, voice bank

**Status: superseded.** The idea that survived (a native speaker's clips, converted into the enrolled voice by
Seed-VC, put next to the enrollment as the OmniVoice prompt = the "prompt-side cascade", `pvc_mix`) became the basis
of every later round. The final pipeline keeps it in a different form: a donor retrieved from a bank, converted by a
TRAINED Seed-VC, joined with the enrollment as one prompt for a TRAINED OmniVoice
(`src/inference/` — donor retrieval, voice conversion, joined prompt).

## What was tried

Nothing in this experiment is trained: OmniVoice and Seed-VC (v1) are used as released.

| System | What it is |
|---|---|
| `zeroshot` | OmniVoice cloning the enrollment directly |
| `natzs` | stage 1 alone: OmniVoice cloning the same-gender native IndicTTS artist (native accent, wrong voice) |
| `vc_natzs` | output-side cascade: `natzs` converted into the enrolled voice by Seed-VC |
| `vc_zs` | control: the zero-shot output passed through the converter (what conversion alone does) |
| `pvc_nat` | prompt-side cascade: native clips converted into the enrolled voice become the OmniVoice prompt |
| `pvc_mix` | prompt-side cascade: enrollment + 0.3 s + <= 10 s of converted native clips as one prompt |

Two side studies with code in this folder:
- **Language-contrastive guidance** (`pipeline/lcg.py`, `experiments/lcg_sweep.py`): during OmniVoice decoding,
  push the prediction away from the enrollment-language condition with strength lambda. The sweep was written and
  self-tested but **no scored sweep exists in the project record**; the idea was replaced by dual-reference guidance
  in round 2 (see the later experiments on guidance blend vs joined prompt).
- **Voice bank on one enrollee** (`experiments/voicebank.py`, `experiments/one_speaker_pvc.py`): one English
  enrollee, 10 Hindi sentences; the native part of `pvc_mix` taken from IndicVoices-R Hindi speakers ranked by ECAPA
  similarity to the enrollment (nearest, second, median, farthest) vs the IndicTTS artist. Run on the original
  cloud VM before this cluster; its outputs are not in the project record.
  This pilot motivated the codebook bank (experiment 06). In `one_speaker_pvc.py` the enrollee's own name in two
  test sentences was replaced by a placeholder name for this copy.

## How it was run

Evaluation set "v3": 3 held-out speakers enrolled in English, Gujarati or Bengali, 150 items (hi / ta / en targets),
fixed per-item seed `sha1("42|<item key>")`. Scores: Whisper-large-v3 CER (PS normalisation), WavLM-base-plus-sv
cosine to the enrollment (the PS speaker metric), ECAPA cosine to the enrollment, ECAPA cosine to the native reference
voice (leakage of the donor voice; lower is better). The v3 scores were computed on the original VM (L4 GPU); the
cluster re-scoring code peak-normalises audio first, so small differences between the two are not comparable.

Code (`code/`, copied, paths replaced by environment variables): `common.py` (paths, PS normalisation, CER, seeds),
`pipeline/` (native references, stage 1 generation, Seed-VC v1 and EZ-VC wrappers, language-contrastive guidance),
`scoring/` (Whisper, WavLM-SV, ECAPA, MMS-LID), `experiments/`, `analysis/stats.py`.
Entry points: `python pipeline/gen_native.py`, `python pipeline/seedvc.py jobs <json>`,
`python scoring/score_cascade.py`, `python experiments/lcg_sweep.py <stage>`.

## Outcome

On the 120 Hindi / Tamil target items, the prompt-side cascade with the enrollment in the prompt (`pvc_mix`) kept the
enrolled voice better than the converted native clips alone (`pvc_nat`; ECAPA to the enrollment 0.765 vs 0.703) and
far better than the output-side cascade's donor stage, so it was chosen as the round-1 design. Putting the enrollment
next to the converted donor clips in one prompt is the idea the final joined prompt keeps. **Not in the final
pipeline as is** (replaced by the trained, retrieved-donor, joined-prompt cascade).
