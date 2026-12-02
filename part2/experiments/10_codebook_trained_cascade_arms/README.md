# 10 — Round 2: cascade trained with retrieved ("codebook") donors, and its controls

## What was tried and why
Round 1 used a fixed native donor (an IndicTTS artist) for the cascade. A zero-shot study then showed that retrieving
the donor from a bank of native speakers by speaker similarity helps a little (+0.0044 WavLM-SV over a random bank
donor). Round 2 TRAINED both cascade models so that training matches that inference, added Bhojpuri (the Part 1
language).

- Seed-VC trained first, independently of the donors (arms in `12_seedvc_round2_arms/`); the chosen arm (B-ws) converts
  every OmniVoice training prompt.
- OmniVoice, from base, fresh LoRA (r 32, alpha 64) + 4 language soft prompts (hi, ta, en, bho), 30k steps, seed 42,
  16,384 tokens per batch, warmup 1,000 (`code/configs/`):
  - **A-nn**: each training speaker's donor = a random pick among its 5 nearest bank speakers (centred ECAPA, same
    language and gender, same-person guard), converted into the speaker by the new Seed-VC;
  - **A-rand** (control): a random same-language same-gender donor; everything else identical.
- Bank: 1,000 speakers per language (500 per gender; English 536), worst 30 % by UTMOSv2 (predicted MOS) dropped,
  then k-medoids on centred ECAPA per language x gender.
- Evaluation set v4b: 720 items = v4 (12 held-out enrollees enrolled in hi / ta / en x 3 target languages x 10
  sentences = 360) + the same 12 enrollees x 30 held-out Bhojpuri sentences (360). One output per item, fixed
  per-item seed. Scoring and tables: `code/eval_cbt.py` (stages build / picks / prep / mix / gen / score / score_bho /
  table), headline layout `code/quick_summary.py`; systems and comparisons in `code/systems.json`.
- Pre-registered bar (fixed before the run): A-nn vs A-rand, both with nearest-donor prompts, all items: WavLM-SV paired
  difference CI entirely above 0 AND Whisper CER difference CI upper end <= +0.005.

## Systems (names used in `code/`)
| code | system |
|---|---|
| S0_zs | zero-shot OmniVoice (no cascade) — the declared public Part 2 baseline |
| S1_indictts | untrained cascade, IndicTTS artist donor (Bhojpuri: random bank donor), joined prompt |
| S2_cb_base | untrained cascade, nearest bank donor, joined prompt |
| S2b_cb_base_blend | as S2 with the guidance blend 0.5 (see `13_guidance_blend_vs_joined_prompt/`) |
| S3_svc_new | untrained OmniVoice + round-2 trained Seed-VC, nearest donor, blend |
| S4_rand_rand / S5_rand_nn | A-rand OmniVoice, random / nearest donor at inference, blend |
| S6_nn_rand / S7_nn_nn | A-nn OmniVoice, random / nearest donor at inference, blend (S7 = the round-2 proposed system) |
| S7j_nn_nn_join | S7 with the joined prompt |
| S8_nov11 | an earlier Bhojpuri continuation of the round-1 models |
| S9_gop_nn | A-nn + GOP loss (see `14_gop_loss/`) |
| S10_r1_full | round-1 trained cascade |
| VG | voice-gain baseline (Bhojpuri data from the Part 1 baseline manifest) |

## Outcome
- The pre-registered bar was not met: training with nearest donors (A-nn) and with random donors (A-rand) gave no
  significant WavLM-SV difference.
- Retrieval at inference helped: nearest vs random donor on the same A-nn model (S7 vs S6), WavLM-SV +0.0017
  [+0.0002, +0.0034].
- The team kept the A-nn training pairs and nearest-donor retrieval: the GOP-loss run (`14_gop_loss/`) and every later
  model were trained on the A-nn pairs, and the final pipeline retrieves the nearest donor
  (`src/inference` donor retrieval). Blend inference was later replaced by the joined prompt.

## In the final pipeline?
Partly: nearest-donor retrieval and the A-nn training pairs (lineage of the final OmniVoice adapter); A-rand, the blend
inference and the S-systems as such are not.

## Files
`code/` (copied, paths replaced by `${P2_WORK_DIR}` / `${P2_ROOT}`; it refers to the original project's layout and
does not run inside this repository). Superseded by: `src/evaluation/` (evaluation), `src/training/` (training).
