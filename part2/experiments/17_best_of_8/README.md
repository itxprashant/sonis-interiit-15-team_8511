# 17 — Best-of-8 selection with non-judge scorers (inference pilot C) — dropped

## What was tried
For each item, 8 candidates of the beta-0.75 A-nn system (blend 0.5, `nbest` 8; candidate 0 = the item's standard
seed, i.e. the single-sample output) were scored by scorers that are NOT the PS judges (`code/bestofn.py`):
intelligibility = CER against the item text with indic-transcribe-flex (hi, ta), indic-transcribe-core (bho, vs the
all-Devanagari text) and MMS-1b-all (en, greedy CTC); voice = cosine to the enrollment with Seed-VC's own CAM++
(not the Part 4 judge's CAM++, not ECAPA / WavLM-SV). Rule: keep candidates whose CER <= best CER + 0.02, take the
one with the highest CAM++ cosine. Bar (fixed before running, vs candidate 0 under the PS / Part 4 measures): Part 4
speaker similarity (hi+ta) >= +0.10 and Bhojpuri Whisper CER <= -0.005.

## Outcome
Unfinished and dropped. The first selection run crashed on empty candidates (fixed with a length guard); selection then
finished on 360 of the 480 dev24 items (3 of the shards), but the selected outputs were never scored with the PS /
Part 4 measures, so the bar was never evaluated. The team dropped best-of-8 on 2026-11-29 for time, also because the
end-term guidelines ("do not pick between several generations") leave in-system reranking unclear.

## In the final pipeline?
No: the final system generates exactly one output per input.

## Files
`code/` = the original code, copied with paths replaced by `${P2_WORK_DIR}` / `${P2_ROOT}` (it refers to the original project layout and does not run inside this repository).
