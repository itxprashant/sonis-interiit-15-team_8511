# Pronunciation submission log

> **Historical document**, written during the work and kept as it was. Folder names such as `pronunciation_phase2_dump/` refer to `experiments/pronunciation/<folder>/` in this repo; `TTSCOMP/` is the repo root. The story in one place: [README.md](README.md).


**Files**
- Plan: `roadmap.md`.
- Latest results: `overnight_results_28nov.md`.
- Full history up to 28 Nov morning: `history_to_28nov.md`.
- Code: `TTSCOMP/pronunciation/` (the scorer), `TTSCOMP/baselines/`, `TTSCOMP/scoring/` (PS scoring).

## Decision (28 Nov, morning): option C

| Part | Before | Now |
|---|---|---|
| Clip score | mean of the worst 10% of sounds | **the single worst sound** |
| Hindi ear | xnpx phonemes | **IndicConformer** |
| Tamil ear | MMS-1b letters | **MMS-1b letters** (unchanged) |

**Why** (details in `overnight_results_28nov.md`):
- Worst sound: +0.15 to +0.22 on text-error tests, never worse.
- IndicConformer is at least as good as xnpx on every Hindi test.
- MMS beats IndicConformer on Tamil spoken errors at the new recipe: +0.070 [+0.017, +0.119]. That comparison was post-hoc, and the test audio is MMS-TTS; T3 checks this.

**Open risk:** a one-sound score versus listener 1–5 ratings is untested.

## Where we are (roadmap phases)

| Phase | What | Status |
|---|---|---|
| 0 | Mispronounced-audio test (T2) | ✅ IndicConformer's text-error lead disappears on spoken errors |
| 1 | Dev and test data | ✅ D1, D2, D3, T4, T5. ▶ T3 (Parler) running. ⬜ OmniVoice clones (dropped unless time) |
| 2 | Score every ear once, store every sound | ✅ 05:25, 28 Nov |
| 3 | Studies: ear, %, categories, controls, speed | ✅ Only "minus PS-contrast rivals" (3d) not done: it needs a re-run |
| 4 | Remove IndicConformer's subword text prior | ⬜ Now applies (IC is the Hindi ear). Optional, 2 h, keep only if D2 improves |
| 5 | Learned layer | ⬜ Optional; skip unless time |
| 6 | Explanations measured | ✅ 3–5× chance. ⬜ Optional: per-ear flag threshold on dev |
| 7 | Put the winner into the package | ▶ **now**: option C |
| 8 | Freeze (`freeze.txt`, hashes, commands) | ⬜ after 7 |
| 9 | Package and write (code.zip, evaluation.zip, data manifest, report text) | ⬜ |
| 10 | After the organisers release the answers | ⬜ |

**Still open from the gap list:**
- agreement with 1–5 ratings (needs dev listener ratings);
- hard-coded `/Users/...` paths;
- `data_manifest.csv`;
- the τ=0 reason in the report.

The teammate branch `part4/final-best` and `part_4_pronunciation_pipe/` still hold the *old* scorer. Both are updated after phase 7 passes, and the branch push needs your OK.

## Running now
- **T3 Indic Parler spoken errors** (`pronunciation_t3_parler/`).
  - Hindi audio done; Tamil audio about 14:00.
  - Then 6 scoring runs and `evaluate.py` start automatically (about 20 min).
  - Verdict rule fixed before scoring: HOLDS / GONE / INCONCLUSIVE for MMS vs IndicConformer in Tamil.

## Log (newest first)
- **28 Nov, morning:** option C chosen. `overnight_results_28nov.md` written. Log cleaned up; the old log is archived.
- **28 Nov, 06:45:** T3 started.
- **28 Nov, 06:40:** phase 6 explanations measured (`pronunciation_phase6_explain/`).
- **28 Nov, 06:17:** phase 3e timing (`pronunciation_phase3e_timing/`).
- **28 Nov, 06:05:** phase 3 final for both languages. Post-hoc ear comparison: `pronunciation_phase3_studies/posthoc.py`.
- **28 Nov, 05:25:** phase 2 dump finished; all self-checks OK.
- **28 Nov, 00:20:** teammate branch `part4/final-best` updated (3 commits: scorer, report, README) and verified on a fresh clone. The teammate must `git pull`.
- **27 Nov, 23:55:** `part_4_pronunciation_pipe/` built for the team lead (old scorer).
- **27 Nov, 20:35:** T2 result. On spoken errors, the old system and IndicConformer tie (Hindi 0.550 vs 0.581, Tamil 0.565 vs 0.542).
- **27 Nov:** baselines built and run on unseen audio. PS scoring code built. Scorer package built; regression, stress and 27 tests pass. Midterm baseline bug fixed. Details in the archive.
