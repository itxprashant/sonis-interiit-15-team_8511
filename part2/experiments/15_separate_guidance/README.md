# 15 — Inference pilots: separate guidance per reference, dev set "dev24", and the v4b confirmation

## What was tried
The trained round-2 cascade lost speaker similarity against the untrained one (folder 10). Three inference-only fixes
were piloted with bars fixed before running (`code/decide.py`), tuned on a separate dev set and confirmed once on v4b:
- **A. Separate guidance ("guide4", `code/guide.py: quad_generate`)**: four rows decoded together on OmniVoice's
  masked decoder sharing one target: E = enrollment prompt + text, D = converted-donor prompt + text, X = text only,
  U = unconditional; log p = U + w_text (X - U) + w_voice (E - X) + w_donor (D - X). w_text 3 / w_voice 3 / w_donor 0
  equals OmniVoice's own CFG on the enrollment (zero-shot); 3 / 1.5 / 1.5 equals the blend 0.5. Grid: w_voice 2 or 3,
  w_donor 0 / 0.5 / 1, and donor guidance only in the first half of the steps; on untrained and trained OmniVoice.
- B. Adapter blend-back -> folder 16. C. Best-of-8 -> folder 17.

Dev set dev24 (`code/build_dev.py`): 24 new held-out enrollees (8 per enrollment language, 4 f + 4 m), 5 sentences per
target language incl. Bhojpuri, 480 items, disjoint from v4b. Bar A (vs the same model's blend 0.5): Part 4 speaker
similarity (hi+ta) >= +0.15, Part 4 pronunciation >= -0.01, Bhojpuri Whisper CER <= +0.005, Bhojpuri WavLM-SV >= -0.002.
Systems: `code/systems_pilot.json`. v4b confirmation report: `code/confirm_report.py`.

## Outcome
- On dev24 no guidance setting passed the bar (every setting that raised speaker similarity by >= 0.15 also raised
  Bhojpuri CER by > 0.005).
- The team nevertheless tested "blend-back 0.75 + guidance (voice 3, donor 0.5)" on v4b and, on 2026-11-29, chose it as
  the frozen candidate (GOP-loss model + blend-back 0.75 + guidance); against the same model without guidance it cost
  Bhojpuri intelligibility (Whisper CER +0.011 [+0.005, +0.018]).
- Superseded on 2026-11-30 when the team chose the joined prompt after listening (folders 23 and 28).

## In the final pipeline?
No (separate guidance is not used; the final pipeline generates with one joined prompt). `load_model_beta` from
`code/guide.py` (blend-back) IS in the final pipeline (folder 16).

## Files
`code/` = the original code, copied with paths replaced by `${P2_WORK_DIR}` / `${P2_ROOT}` (it refers to the original project layout and does not run inside this repository).

## System codes used in `code/systems_pilot.json`
| code | meaning |
|---|---|
| P_zs / S0_zs | zero-shot OmniVoice |
| P_u_* / P_t_* | untrained / trained (A-nn) OmniVoice; `blend` = blend 0.5, `g_v<w_voice>_d<w_donor>` = separate guidance |
| P_B_beta<b> | A-nn adapter with blend-back beta b (075 = 0.75) |
| P_I_* / I1_indep_cur | sibling adapter trained without retrieved donors ("codebook-independent") |
| P_G_* | GOP-loss adapter (A-gop); suffix `_g` = + separate guidance (voice 3, donor 0.5); `_lf` = + long-text chunking |
| P_C_best8 | best-of-8 (folder 17) |
| S7_nn_nn / S9_gop_nn | round-2 A-nn / A-gop systems with blend 0.5 (folder 10) |
| R3_* | round-3 checkpoints (folder 18); `_b1` = blend-back 1.0, `_J` = joined prompt |
| P_J_lf, P_JD_lf, P_JD3_lf | joined-prompt systems of 2026-11-30 / 12-01 (folders 23 and 28) |
