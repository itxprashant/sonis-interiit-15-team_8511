# 18 — Round 3: continuation training on more conversational and longer targets (runs c1-c6)

## What was tried and why
The round-2 outputs sounded natural but call-centre / announcement-like, and the model had never seen targets longer
than ~15 s (round-1 cap). Round 3 trained six OmniVoice adapters (configs in `code/configs/`), ~20-24 h:

| run | data (pair variant) | start | what it isolates |
|---|---|---|---|
| c1_conv | conversational re-weighting only, clips <= 15 s | warm start from the GOP-loss model (30k) | the style mix |
| c2_conv_long | conversational + 35 % of target hours from LONG targets (15-40 s) | warm start | main candidate |
| c3_strong_long | stronger conversational (no read speech) + 50 % long | warm start | stronger style + length |
| c4_orig_long | round-2 mix + 35 % long | warm start | the length effect |
| c5_conv_long_base | as c2 | base OmniVoice, LR 1e-4, 60k steps | the warm start |
| c6_conv_long_nogop | as c2 without the GOP loss | warm start | the GOP loss |

Warm-started runs: fresh optimizer, LR 5e-5 (prompts 5e-4), warmup 500, 55k steps, GOP loss 0.1 as A-gop (except c6).
Data: style labels for all 728,610 targets (IndicVoices scenario: Extempore / Conversation / Read); 165k long targets,
1,139 h: 15-30 s IndicVoices Extempore / Conversation clips that round 1 dropped (hi 148 h, ta 145 h) plus same-speaker
consecutive clips joined to 18-40 s (hi 288 h, ta 275 h, Bhojpuri 282 h from the Part 1 pipeline manifest only, en
0.4 h); dev and evaluation speakers excluded. Pair weights (conv): IndicVoices Extempore 1, Conversation 0.3, Read 0.25,
IndicVoices-R 1.5, Kathbath 0.25, Vaani hi/ta 2, Rasa 1, Svarah 6, IndicTTS-English 1; "strong": Read / Kathbath 0,
Conversation 0.1, Vaani hi/ta 3, Svarah 8, IndicTTS-English 0.3. (The data builders are part of the final training code:
`src/training`.) c2 / c3 / c5 were stopped by the team at checkpoint 50k; c1 / c4 / c6 finished at 55k (c2 and c5 had
crashed with out-of-memory from fragmentation and were resumed with expandable segments).

Evaluation (`code/r3_report.py`, `code/r3_per_pair.py`): every 25k and final checkpoint under the then-final inference
recipe (blend-back 0.75, separate guidance voice 3 / donor 0.5, long-text chunking) on v4b (720 items) and on the gold
long sentences (digit recall), paired against the round-2 final (GOP model + blend-back 0.75 + guidance). The per-pair
rule was fixed before looking: a candidate qualifies for a cell if significantly better on >= 1 main measure (WavLM-SV,
Whisper CER, Part 4 naturalness, Part 4 pronunciation; Bhojpuri also main-ASR CER) and significantly worse on none.

## Outcome
- Per (enrollment, output) pair, only 6 of 72 candidate-cells qualified on one measure each, about the chance rate, so
  the team kept one model for every pair (no per-pair checkpoints).
- c3 strong-conversational + long, checkpoint 50k was not significantly different from the round-2 final on any of the
  19 language x measure cells, while trained on the more conversational and longer targets the team wanted, and
  was briefly the final OmniVoice adapter (2026-12-01); after listening the team kept the round-2 GOP-loss adapter
  (checkpoint 30000) as the final one.
- GOP ablation: c6 (no GOP) and c2 (same data with GOP) stopped at different steps (55k vs 50k) and were not compared
  paired with each other; round 3 shows no measurable GOP effect either (see also `14_gop_loss/`).

## In the final pipeline?
No. The shipped final adapter is the round-2 GOP-loss run, checkpoint 30000 (folder 14); c1-c6 are not shipped.

## Files
`code/` = the original code, copied with paths replaced by `${P2_WORK_DIR}` / `${P2_ROOT}` (it refers to the original project layout and does not run inside this repository).
