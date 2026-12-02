# 05 — Round-1 models continued with Bhojpuri (Part 1 baseline manifest)

**Status: superseded.** It was the first time Bhojpuri (the Part 1 language) entered Part 2 training. Round 2
retrained both models with Bhojpuri from the start and the final training uses the full Part 1 pipeline manifest
(the Part 1 baseline manifest is used only by the voice-gain baseline). The audio-recovery-by-hash idea
(`recover_audio.py`) survives in the final data code: Part 1 manifest rows are matched to the pinned Vaani parquet
(revision 9e6ed4f94f7060e633cbc500480623ae7521522c) by the SHA-256 of the raw audio bytes.

## What was tried

- Data: `baseline_pipeline_manifest.csv` (the PS 7-step transcript recipe on the Vaani Bhojpuri pool; 14,249 clips,
  24.25 h). Audio recovered byte-identical from the pinned Vaani parquet by hash (14,249 / 14,249 found). Speaker key
  derived from the Vaani file name (`<State>_<District>_<token>`), because Vaani's speaker id is empty for 62 % of
  these rows; checked one-to-one against the speaker id where it exists. Same filters as round 1: OmniVoice 2-15 s,
  <= 150 clips / speaker; Seed-VC 1.5-15 s, <= 100 / speaker; 50 dev speakers held out. Bhojpuri upsampled x4 and
  mixed with round 1's hi / ta / en shards.
- OmniVoice: round-1 A-full checkpoint-40000 weights (LoRA + hi / ta / en prompts; a fresh `bho` soft prompt),
  10k more steps, fresh optimizer, warmup 500 + cosine from round 1's peak lr (1e-4, prompts 1e-3).
- Seed-VC: round-1 B-it checkpoint-40000 (weights + EMA) continued 10k steps (lr 5e-5) on round-1 data + Bhojpuri x4.
- Bhojpuri evaluation: Whisper-large-v3 forced to Hindi against the all-Devanagari transcript (Whisper has no
  Bhojpuri), indic-transcribe-core (`bho`) CER, Vaani-LID P(Bhojpuri), WavLM-SV.

Code (`code/`): `recover_audio.py` (scan / merge), `bho_manifest.py` (census-schema manifests, re-hash check of 200
rows), `configs/a_full_bho.json` (OmniVoice continuation; round-1 adapter trainer of experiment 02),
`configs/b_it_bho.yml` (Seed-VC continuation; round-1 Seed-VC trainer).

## Outcome

Scored later on the 720-item v4b set (with the round-2 evaluation code) against the round-1 system it was continued
from, the continuation brought no measurable gain on Bhojpuri. The round-2 recipe (retrieved donors, trained from base
OmniVoice with the full Part 1 pipeline manifest from the start) did clearly better on Bhojpuri: main-ASR CER
-0.0084 [-0.0125, -0.0049] and Vaani-LID P(Bhojpuri) +0.204 [+0.176, +0.233] against this continuation. That recipe is
the one the final training follows. Not in the final pipeline.
