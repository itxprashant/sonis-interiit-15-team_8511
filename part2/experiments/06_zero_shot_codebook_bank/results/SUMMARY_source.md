# part2_codebook — summary (zero-shot, v4, 2026-11-03)

Pvc_mix native donor retrieved from a native-speaker bank (hi 3192 / ta 2769 / en 767) by centred ECAPA (lowest
EER, 3.4 %), base OmniVoice + base Seed-VC, 360 v4 items, paired 95 % bootstrap CIs. Predicted metrics only; no human
listening test. Source: results/eval_v4/base/{table.md, paired.csv, means.csv}; full tables in RESULTS.md.

- **Retrieval works, a little (nearest vs random bank donor, hi + ta targets, n = 240):** WavLM-SV +0.0044
  [+0.0018, +0.0071] (Hindi +0.0062), ECAPA +0.0050 [−0.0019, +0.0124], CER +0.0015 [−0.016, +0.018] (unchanged),
  MMS-LID p(target) +0.024 [−0.009, +0.058]. English targets: no change.
- **Against the current IndicTTS donor, the bank costs intelligibility:** nearest donor, hi + ta: WavLM-SV +0.0065
  [+0.0035, +0.0093], but CER +0.030 [+0.014, +0.047] (Hindi +0.041). The random bank donor has the same CER cost
  (+0.029), so it comes from the bank's recordings, not from retrieval: random donors' Tamil CER is 0.206 with
  IndicVoices donors vs 0.133 with IndicVoices-R donors (IndicTTS 0.145).
- **Best of top-5 after conversion:** ECAPA +0.0099 over random (all items) but WavLM-SV no better than nearest and
  lower MMS-LID (hi + ta −0.038 vs IndicTTS). The rerank uses ECAPA, so its ECAPA gain is partly selection; WavLM-SV,
  the independent metric, does not confirm it.
- Leakage: ECAPA to the donor doubles (0.49 vs 0.23) because the donor is chosen to resemble the enrollee; the excess
  over the enrollee's own similarity to that donor is negative (−0.07).
- Compute: ~1.4 GPU-h (A100-80GB; embed 0.3, prompts 2 x 0.12, evals 2 x 0.46), plus CPU jobs for the bank.
