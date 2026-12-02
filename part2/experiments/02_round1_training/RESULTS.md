# 02 — Results (predicted metrics only; no human listening test)

Aggregates in `results/`: `v3_omnivoice_summary_<system>.csv`, `v3_omnivoice_paired_round1.csv`,
`seedvc_conversion_summary_<arm>.csv`, `train_curves.csv` (2k-step means), `v4_listen_subset_cascade_*.csv`,
`v4b_round1_trained_vs_zero_shot_means.csv`. CIs are 95 % bootstrap over items as reported in the sources.

## OmniVoice on v3 (Hindi + Tamil targets, means, n = 120 per row)

| System | CER | ECAPA to enrollment | ECAPA to native | MMS-LID P(target) | WavLM-SV |
|---|---|---|---|---|---|
| base, zero-shot prompt | 0.0495 | 0.795 | 0.314 | 0.950 | 0.972 |
| base, pvc_mix | 0.0572 | 0.759 | 0.345 | 0.958 | 0.966 |
| A-full, zero-shot prompt | 0.0454 | 0.721 | 0.321 | 0.948 | 0.966 |
| A-full, pvc_mix | 0.0476 | 0.706 | 0.340 | 0.959 | 0.963 |
| A-cp0, zero-shot prompt | 0.0474 | 0.753 | 0.312 | 0.922 | 0.968 |
| A-cp0, pvc_mix | 0.0541 | 0.741 | 0.325 | 0.918 | 0.964 |

Pre-registered bar, A-full vs base (both pvc_mix), paired, n = 120:
CER -0.0096 [-0.0207, -0.0014] pass; ECAPA -0.053 [-0.069, -0.039] (hi -0.008, ta -0.098) **fail**;
ECAPA to native -0.004 [-0.017, +0.009] pass; LID +0.001 [-0.024, +0.029] pass (within noise).

PS-valid items only (English enrollment, n = 60): A-full vs base (pvc_mix) CER -0.0055 [-0.0194, +0.0047] (n.s.),
ECAPA -0.042 [-0.060, -0.025] -> fails the bar. A-full vs A-cp0 (pvc_mix): MMS-LID +0.047 [+0.015, +0.083],
CER -0.0099 [-0.0247, +0.0008], ECAPA -0.017 [-0.032, -0.004].

Training curves: OmniVoice loss 4.81 -> ~4.40 by 3k steps, flat at 4.33-4.34 through the second epoch (the second
epoch added nothing measurable); soft-prompt norm 16 -> 134 (prompt lr 1e-3, no weight decay). Seed-VC still
improving at 40k (B-ws 0.573 -> 0.542, B-it 0.62 -> 0.569).

Limits: A-full is diluted — only 2,500 of 7,735 speakers had converted prompts (63 % of converted-prompt requests fell
back to real prompts); 3 held-out speakers, one seed.

## Seed-VC conversion set (real held-out recordings into other held-out voices, n = 102: en 40, hi 31, ta 31)

| Target | System | CER | ECAPA to target | WavLM-SV | ECAPA to source (leak) |
|---|---|---|---|---|---|
| Hindi | base | 0.238 | 0.659 | 0.915 | 0.224 |
| | B-ws | 0.196 | 0.691 | 0.925 | 0.275 |
| | B-it | 0.297 | 0.691 | 0.922 | 0.230 |
| Tamil | base | 0.491 | 0.662 | 0.921 | 0.211 |
| | B-ws | 0.601 | 0.681 | 0.919 | 0.253 |
| | B-it | 0.541 | 0.710 | 0.920 | 0.215 |
| English | base | 0.096 | 0.739 | 0.954 | 0.245 |
| | B-ws | 0.106 | 0.763 | 0.957 | 0.253 |
| | B-it | 0.291 | 0.738 | 0.950 | 0.199 |

Paired vs base: B-ws ECAPA +0.025 [+0.013, +0.036], Hindi CER -0.042 [-0.092, -0.003], leakage +0.031
[+0.019, +0.044] (worse); B-it ECAPA +0.024 [+0.008, +0.039], leakage -0.015 [-0.029, -0.002] (better), CER +0.110
[+0.067, +0.149] (worse; English +0.195 [+0.136, +0.252]). Absolute CER is high because the sources are
spontaneous, crowd-transcribed recordings; only paired differences are meaningful.

## v4 cascade ablation (listening subset only: 6 items per target language, 18 per system)

Table `results/v4_listen_subset_cascade_table.csv`, paired vs the untrained cascade
`results/v4_listen_subset_cascade_paired.csv`. Every paired CI on 18 items spans 0 except B-ws Seed-VC alone
(CER +0.027 [+0.004, +0.060], worse) and zero-shot's lower donor leakage (-0.050). Indicative only.

## Round-1 trained cascade on v4b (720 items; scored later with the round-2 evaluation)

`results/v4b_round1_trained_vs_zero_shot_means.csv`: round-1 trained cascade (A-full checkpoint-40000 + B-it) vs
zero-shot OmniVoice, all 720 items: WavLM-SV 0.9578 vs 0.9580, Whisper CER 0.1435 vs 0.1527, main-ASR CER 0.0889 vs
0.0999, UTMOSv2 (predicted MOS) 2.642 vs 2.627. Bhojpuri (360 items): Whisper CER (forced Hindi) 0.200 vs 0.222,
main-ASR CER (indic-transcribe-core) 0.145 vs 0.163. Means only; no paired CI for this pair in the source.
