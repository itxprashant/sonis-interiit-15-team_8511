# Appendix A confidence intervals for the Part 4 naturalness and speaker results

Part 4 reports every measure with a 95% bootstrap interval. The end-term protocol (Appendix A) fixes how: SHA-256
draws, 1,000 replicates, interval endpoints at zero-based positions 24 and 974 of the sorted replicate values, items
taken in ascending UTF-8 id order. `pronunciation/appendixA/` already redid the pronunciation intervals. This folder
redoes the naturalness and speaker intervals that did not conform (list and verdicts: `conformance.md`).

Everything is table arithmetic on stored scores: no audio, no model, no network. The draws are
`naturalness.common.bootstrap_draws` and `ci_from_replicates`, reused unchanged (seed 0; the `measure` argument is
the selection string, declared per measure in the docstring of `appendixA_ci.py` before any number is computed).

## Run

    python scoring/appendixA/appendixA_ci.py      # about 15 minutes on 8 cores, deterministic

It checks that every point estimate reproduces the published one (tolerance 6e-4 for sources stored with rounding)
and writes `results/*.csv`; an estimate that does not reproduce gets no interval and is listed in
`results/reproduction_failures.txt` (empty in the committed run). Set `TTSCOMP_ROOT` if the script is run from
outside the repository.

## Files

| Path | Content |
|---|---|
| `appendixA_ci.py` | the recomputation; units and selection strings in the docstring |
| `export_inputs.py` | how `inputs/` was produced from the full working tree (needs data that is not in the repository; not needed to run the script) |
| `inputs/` | the stored scores the script reads (about 7 MB): per-clip SSL-AASIST and UTMOS22 scores, the Blizzard per-system score tables, speaker trial-score matrices (upper triangle, float32, `spk_*_scores.npz`) with clip metadata, and copies of the published tables used as the "old" columns (`published_*.csv`) |
| `results/naturalness_appendixA.csv` | block, model, measure, unit, n, estimate, Appendix A lo/hi, old lo/hi and source, status |
| `results/speaker_appendixA.csv` | per pool and system: estimate, item interval (query clip for top-1, verification trial for EER), speaker-cluster interval, published interval, `spk_matches_published` |
| `results/speaker_paired_appendixA.csv` | paired differences versus `campp+ecapa` on the same draws, item and speaker-cluster |
| `results/headline.csv` | the numbers quoted in the report |
| `conformance.md` | the audit table, updated |

## Choices (why)

* Real-vs-TTS AUC: item = scored clip; real clips and TTS clips are separate populations with separate draws, as the
  Appendix A scripts for AUC-type measures (`exp_e38_tiered.py`, `exp_e52_principled.py`) do.
* Blizzard system correlations: item = TTS system (the unit all of E33, E34, E40 and E52 resample); natural-vs-TTS AUC
  uses clips. The mean over the six tests uses the same replicate index in each test.
* Speaker top-1: item = query clip. EER: item = verification trial, all trials of the evaluated set as one population.
  The guideline says "items", so the item interval is the headline; the speaker-cluster interval (the unit of the
  original scripts, reproduced exactly) is kept next to it because it answers the question about unseen speakers and
  is the wider, more cautious one. Trials of one speaker or one clip are correlated, so the item interval is
  narrower and should not be read as uncertainty about new speakers.
* For the 280,000 EER trials the draws are produced by `sha_int` in worker processes (the cached
  `bootstrap_draws` would need a 2 GB array); the script asserts that this gives the same values as
  `bootstrap_draws` on a small population.

## What could not be recomputed

Per-clip scores of the e31_raw and E52 scorers, and of the E18 to E37 model variants, are not stored (only their input
features and fitted heads); recomputing them means re-running the scorers, which this task excludes. Their intervals
are listed in `conformance.md` with what is missing. The S7 clone diagnostic and the DEV-role speaker intervals were
not exported.
