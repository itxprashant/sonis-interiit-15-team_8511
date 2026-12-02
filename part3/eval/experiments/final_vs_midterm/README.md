# final_vs_midterm: the final system against the mid-term submission

**Question.** How does the final system (final_v7 `B_s4` tagger + span renderer, `spans@e2e`) compare with the mid-term
submission (V2 tagger + regex readers, run `v7_rules`) and the sarvam-m baseline?

**Why two parts.** The eval set changed after the mid-term (75d5812 -> now): clean test 519 -> 511 replies (8 dropped,
none added), facts changed on 46 rows (865 -> 850 facts), validation facts changed on 125 rows. The handwritten 100 did
not change. So a single "same eval, rerun" comparison is not possible.

- **(a) Mid-term eval data, mid-term results as stored** (`MODE=a`). Copy the stored mid-term runs
  (`$W/holy_out/v7_rules` = clean test 519, `$W/holy_out/v10_hw` = handwritten 100) with their items, traces, clips and
  transcripts. Only the final system is run: `tag` (B_s4) + `xlit e2e` + `run spans decode|e2e`, TTS (OmniVoice, the
  same FLEURS reference clips; unchanged texts reuse their mid-term clip) + core ASR for the new texts, then one `score`
  for every system. The mid-term pipeline and the baseline are NOT rerun. Check: today's scorer gives the stored
  regex@e2e heard reply score (91.2 on clean test).
- **(b) The new eval set, everything rerun** (`MODE=b`). Clean test 511, fresh folder, no seeded clips or LLM cache:
  final system (spans decode/e2e), the mid-term pipeline from the mid-term code (`$W/rime_mid` at 75d5812: V2 tagger,
  regex decode/e2e, rules e2e), sarvam-m baseline (vLLM, Appendix C), oracle; TTS -> core ASR -> score. Handwritten is
  unchanged, so (a)'s handwritten run is also (b)'s.

**Criterion.** Descriptive (test is read once already for B_s4; nothing is chosen on these numbers). Report facts
(strict, written), heard reply score (core ASR) with the bootstrap CI, per pair.

**Run.** `submit -v MODE=a,RIME=$W/rime_v5r eval/experiments/final_vs_midterm/job.sh` (and `MODE=b`); smoke: add
`N_ITEMS=1` and `-q debug -l walltime=00:30:00`. Outputs: `$W/final_vs_mid/{a_clean_test,a_handwritten,b_clean_test}/`.
