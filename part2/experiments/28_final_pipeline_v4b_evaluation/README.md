# 28 -- The final pipeline on the v4b evaluation set vs the previous (blend) final system

**Later:** the round-3 c3 adapter evaluated here as final was replaced by the round-2 GOP-loss adapter (checkpoint 30000) after listening on 2026-12-01 (experiment 18); `results/v4b_submitted/` evaluates the shipped system.

**What this is:** the evaluation, on 2026-12-01, of the pipeline fixed as final on 2026-11-30 (step-0 denoised enrollment
-> nearest bank donor + trained Seed-VC from the denoised enrollment -> cut joined prompt -> round-3 OmniVoice "c3
strong-conversational + long" checkpoint 50000 with adapter blend-back 0.75 -> long-text bridge), against the earlier
final system (original enrollment, separate-guidance blend of enrollment and converted donor, round-2 GOP-loss OmniVoice
checkpoint 30000, blend-back 0.75), plus an intermediate run with the old round-2 weights but the new prompt and step 0.
The final evaluation code is `src/evaluation/`; `code/` holds the as-run per-pair report script.

| code in the files | meaning |
|---|---|
| P_JD3_lf | **final pipeline** as of 2026-12-01 (its c3 adapter was later replaced, see "Later" above): denoised enrollment + joined prompt + round-3 c3 checkpoint 50000 |
| P_JD_lf | denoised enrollment + joined prompt + round-2 GOP model checkpoint 30000 (old weights) |
| P_G_beta075_g ("current final" in the reports) | previous final: original enrollment + guidance blend + round-2 GOP model |

v4b = 720 items: 12 held-out enrollees (4 per enrollment language hi / ta / en) x 10 sentences per target language hi /
ta / en (360) + the same 12 enrollees x 30 held-out Bhojpuri sentences (360). Speaker similarity is always to the ORIGINAL
enrollment. Not included: the loudness stage (folder 25), which was added after this run, and the smooth join (v4b
outputs are scored as generated).

## Outcome
The intermediate run with the old round-2 weights behaved like the final pipeline on speaker similarity, so the
differences to the previous final come from the prompt / step-0 change rather than from the round-3 model. The
automatic speaker-similarity measures favoured the previous final system; the two ablations that would separate the
prompt from step 0 were not run before the freeze. The team kept the joined prompt and step 0 on the strength of
listening.

CIs in this run: percentile bootstrap over items, 2,000 resamples, numpy seed 0 (`code/r3_per_pair.py`), not the PS
Appendix A hash bootstrap of `src/evaluation/`. A cell "qualifies" if significantly better on >= 1 main measure and worse
on none (rule fixed before looking, for the round-3 per-language choice).

## Files
`code/r3_per_pair.py` (run with `PP_REF=P_G_beta075_g PP_CANDS=P_JD3_lf PP_OUT=final_jd3`, and `P_JD_lf` -> final_jd).
Part 4 evaluator columns come from the team's Part 4 code, which is not part of Part 2.
