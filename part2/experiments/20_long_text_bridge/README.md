# 20 -- Long-text bridge: one call vs phrase chunks, code floor, chunk length, pause length

**In the final pipeline: yes** (phrase chunks <= 10 s at punctuation, pauses 0.25 / 0.15 / 0.075 s; final module:
the long-text chunking of the inference package, `src/inference/`).

## Why
The OmniVoice adapters were trained on clips of at most ~15-20 s, and outputs of long agent replies (40-50 s) skipped
words and degraded. The fix is inference-only: nothing is retrained.

## What was tried (2026-11-29 / 30)
| version | what it does |
|---|---|
| v1 one call | the whole text in one OmniVoice call (the earlier behaviour) |
| **v2 phrase chunks** | texts estimated > 10 s (weight rule of the team's Part 3 bridge: Latin letter 1.0, Indic letter 1.8, combining mark 0, punctuation 0.5, space 0.2, x 0.062 s) are cut at `। . ? !` (major) and `, ; :` (minor) into chunks <= 10 s, packed greedily; each chunk generated separately with seed = item seed + i; joined with silences 0.50 / 0.30 / 0.15 s (major / minor / between words) |
| v3 chunks + code floor | v2, plus speed 0.8 on code-heavy chunks (digits / IDs) |
| v4 shorter chunks | v2 with 6 s or 4 s chunks |
| pause halving | v2 with pauses 0.25 / 0.15 / 0.075 s (ratios kept), chosen by listening |

Measured on the gold Part 3 sentences (normalised text), 4 dev-set enrollees per sentence: spelled-digit recall in the
Whisper-large-v3 transcript (Whisper writes "seven nine one" as "791", which inflates CER; digit recall does not) and CER.
Paired PS Appendix A bootstrap. Predicted measures only; no human listening test beyond the team's own listening.

## Outcome
- v2 vs v1: no significant difference on digit recall or long-set CER; v2 was frozen because it removes the long-reply
  degradation heard by the team at no measurable cost.
- v3 (code floor) is worse than v2: digit recall -0.034 [-0.069, -0.003], long-set CER +0.041 [+0.018, +0.065] -> dropped.
- 6 s / 4 s chunks: no gain over 10 s -> 10 s kept.
- Pauses halved after listening (the 0.50 s full-stop pause sounded too long); every chunked clip was regenerated.
- A side finding of the test-set run: the Whisper scorer saw only the first 30 s of a clip, so test-set scoring cuts
  clips > 28 s at silences for every ASR (kept in the final evaluation, `src/evaluation/`).
- Actual chunk lengths run longer than the estimate (a team member's analysis of the bridged outputs); the estimate was
  not retuned.

## Files
- `code/longform.py` (the bridge as run; the final pipeline's version lives in `src/inference/`), `code/skip_compare.py`,
  `code/skip_diag.py` (per-chunk skip diagnosis of one item), `code/gold_listen.py` (gold-sentence listening set),
  `code/repause_archive.py` (moved clips to archive before regenerating with halved pauses), `code/mark_breaks.py`
  (writes the break times into listening folders).
