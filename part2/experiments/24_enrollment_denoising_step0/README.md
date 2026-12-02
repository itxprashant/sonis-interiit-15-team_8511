# 24 -- Step 0: DeepFilterNet 3 denoising of the enrollment (kept), and denoising the output (not adopted)

**In the final pipeline: yes, enrollment denoising** (final module: step 0 of the inference package, DeepFilterNet 3,
deepfilternet 0.5.6, full suppression `atten_lim_db=None`, resample to the model rate and back, same length, PCM16 at the
input rate; own Python 3.10 environment with a stub `git` on PATH). Speaker similarity of the outputs is always scored
against the ORIGINAL enrollment. Denoising the generated OUTPUT was tried as a side variant and not adopted.

## What was tried
A team member's benchmark (2026-11-30): every item run twice through the then-final system (nearest bank donor, trained
Seed-VC, GOP-loss OmniVoice with blend-back 0.75 and guidance, long-text bridge), once from the original enrollment
(arm "noisy", the control) and once from the denoised enrollment (arm "clean"); same sentence and seed. 1,200 items
(v4b + dev24 sets), 36 enrollees. Confidence intervals: bootstrap over ENROLLEES (5,000 resamples, seed 0), because items
of one enrollee share its voice, donor and prompt (`code/analyze.py`). Also: enrollment self-similarity original vs
denoised and 630 different-speaker pairs for scale (`code/sim_enroll.py`), enrollment noise statistics, and a
reproduction check of the cluster's step 0 against the shipped denoised files (`code/check_stage0_repro.py`).

Side variant (a team member's local analysis, `code/denoise_dfn.py`): DeepFilterNet 3 on the bridged OUTPUT (after
smooth join), full or limited to 15 dB.

## Outcome
- Denoising raised the enrollments' median speech-to-noise ratio from 28.1 to 37.2 dB (36 enrollments).
- Speaker similarity of the outputs depends on which enrollment it is measured against: the clean arm is closer to the
  denoised enrollment and the noisy arm to the original one. The speaker models partly treat noise / channel as identity,
  so this benchmark cannot separate a change of the clone from the metric rewarding a matching noise floor. CER did not
  differ significantly.
- The team kept step 0 after listening (A/B folders with both enrollments and both outputs).
- Reproduction: the cluster's step 0 reproduces the shipped denoised enrollments (36 files, difference re signal at most
  -89.9 dB).
- Output denoising: not adopted (the enrollment-side step and the smooth join's room tone were chosen instead).

## Files
`code/stage0_denoise_enroll.py` (step 0 as run), `code/job_stage0_cluster.sh`, `code/stage_a.py` (donor retrieval from
the denoised enrollment), `code/stage_c.py` (blend-recipe generation + scoring of both arms), `code/make_manifest.py`,
`code/make_eval_manifest.py`, `code/job_denoise_pipeline.sh`, `code/analyze.py`, `code/sim_enroll.py`,
`code/check_stage0_repro.py`, `code/denoise_dfn.py`, `code/denoise_one.py`.
