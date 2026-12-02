# midterm_vs_now: how far the Part 3 frontend has come since the mid-term (12 Nov 2026)

**Question.** On every existing eval set, how does today's frontend compare with the system the mid-term report measured?
Descriptive, no gate: nothing is tuned or promoted from these numbers.

**Systems** (each in its own run folder, all scored by today's scorer, `eval/runner/score.py`, so only the systems differ):
| name | code | tagger | frontend |
|---|---|---|---|
| `mid` | commit `75d5812` (the mid-term, 12 Nov), synced to `$W/rime_mid` | V2 (`V2_s1234`) | regex + IndicXlit + MuRIL picker |
| `now_v2` | today | V2 | regex (today's renderer): isolates renderer changes |
| `now` | today | L_final = B0 `e2_v5_plus_v1` labels + v6 attributes (`RIME_ATTRS=1`, the default) | regex (today's default path) and `plan` (P1 planner, opt-in) |
| `sarvam` | stored mid-term outputs (`holy_out/v7_rules`, `v10_hw`) | none | sarvam-m, PS Appendix C prompt (test and handwritten only) |
`@decode` rows give each renderer the gold tags (renderer alone).

**Sets** and how clean each is (none is fully clean; read the numbers with this column):
| set | rows | exposure |
|---|---|---|
| `clean:test` | 519 | the mid-term benchmark. Parsers were fixed on its misses on 7 Nov (before the mid-term, so both systems); read twice since (tagger sprint M8, error analysis that chose work): mild advantage to `now` |
| `handwritten` | 100 | the PS hand-written slice; mid-term numbers exist; not used for tuning since, as far as the LOGBOOK shows |
| `clean:validation` | 1,187 | tuned on by both systems (heavily since the mid-term): favours `now` |
| `devr:tune` | 923 | `now`'s renderer and planner were tuned here: favours `now` strongly |
| `devr:hold` | 389 | never tuned on, read at the P1 / P2 gates; built from the same meaning catalogue as tune: favours `now` |
dev-S is a sense-only probe (no spoken output), so it is not in this comparison.

**Metrics.** Text (strict, Appendix B accepted readings): facts, names, others, reply score. Heard (TTS -> ASR, core_native,
test and handwritten only): facts and reply score; the mid-term's headline "facts and names" is the heard reply score. dev-R adds
the meaning verdict (`eval/scoring/devr_meaning.py`).

**Run.** (frozen: its job ran the `regex` and `plan` frontends, removed 2026-11-29; the job is in git at `a1e529e0`, `eval/experiments/midterm_vs_now/job.sh`.)
Pulled `$W/mid_vs_now/` went to `outputs/mid_vs_now/`, read with `python -m eval.experiments.midterm_vs_now.compare outputs/mid_vs_now`.
Sanity check: `mid`'s outputs on test must equal the mid-term run's (`holy_out/v7_rules/trace_regex@e2e.jsonl`).

**Result (22 Nov, jobs 195391-95, code 60cb080 vs 75d5812).** Full tables: `results/compare.md`. Check: the mid-term code reproduces the
stored mid-term outputs exactly (test 519/519, handwritten 100/100), and its rescored heard reply score is the submitted one (94.4 / 87.7).

| set (exposure) | PS measure: reply score, mid-term -> now (regex) | paired diff [95%] | others (text), mid -> now | dev-R meaning, mid -> now -> now+P1 |
|---|---|---|---|---|
| test, heard | 91.2 -> 91.7 (hi 94.4 -> 94.2, ta 87.7 -> 89.0) | +0.5 [-1.4, +2.6] | 64.0 -> 85.0 | |
| handwritten, heard | 82.6 -> 85.4 (hi 82.8 -> 86.8, ta 82.4 -> 83.9) | +2.8 [+0.2, +5.4] | 73.4 -> 77.0 | |
| validation (tuned), text | 92.7 -> 94.5 | +1.8 [+0.9, +2.7] | 66.5 -> 88.7 | |
| dev-R hold, text | 87.8 -> 88.5 | +0.8 [-1.5, +3.0] | 49.5 -> 64.1 (P1 78.9) | 71.5 -> 80.8 -> 94.1 |
| dev-R tune (tuned), text | 86.5 -> 86.0 | -0.5 [-1.6, +0.5] | 49.7 -> 61.1 (P1 80.2) | 71.5 -> 77.1 -> 93.3 |

Reading:
- The PS measure (facts + names per reply) barely moves on test: the mid-term system was already near its tagger + TTS ceiling there
  (gold text heard: 95.9). The real gains since the mid-term are in what that measure does not count: the `others` (ordinals,
  fractions, measures, abbreviations: +21 points on test) and reading ambiguous items with the right meaning (dev-R +22 with P1).
- Tagger vs renderer (V2 + today's renderer row): on facts the tagger is the gain (handwritten 82.8 -> 85.6, test 93.5 -> 94.6);
  today's renderer alone is flat to slightly down on facts and far up on others.
- The fact loss under gold tags (test 96.6 -> 96.0, dev-R tune 87.0 -> 85.7) is almost all MONEY with a bare scale word (`10 L`,
  `7 lakh`, `3Crs`): since `660583d` (19 Nov) the renderer no longer adds "rupees" that the reply did not write, and Gemma's gold
  readings include it. A wording policy, not a misreading; the strict verdict counts it wrong.
- The planner P1 changes nothing on the PS measure (it rewrites `others`-type spans: Dr, St, min, x), and is the whole dev-R meaning gain.
