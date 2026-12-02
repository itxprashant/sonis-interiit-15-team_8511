# Tagger v5 sprint (18–19 Nov 2026): report

Branch `tagger-v5-sprint`. Plan `docs/archive/plans/tagger_two_level_sprint.md`, live state `docs/archive/plans/sprint_state_v5.md`, dated entries in `docs/LOGBOOK.md`.
All tuning on eval `validation` (1,187 replies); the `test` split was run once at the end (§7).

## 1. Summary

- **Why the tagger failed:** its training labels followed a different definition from the eval's (prompt v3e vs the NORMALISE gold: ranges,
  short forms, titles). Relabelling the same 58k real rows with an eval-aligned prompt (v5a, 16 tags) is worth +8.3 e2e others points on its own.
  Gemma-written synthetic rows with confusers add about 3 more. Past ~10k aligned rows, volume does not matter.
- **The schema questions came out flat:** a two-level (family, then leaf) head and range-as-composition score like a flat 16-tag CRF, within
  seed noise (3 seeds). The chosen tagger is the flat v16 CRF `e2_v5_plus_v1` (v5_train + 100k gemma_v1 rows moved to v16 by rule).
- **Test split (once):** e2e facts 94.2 -> 94.9, others 83.2 -> 85.0, reply 93.5 -> 94.6 (same renderer). Names unchanged (91.6). Facts lost
  to the tagger 2.3% -> 1.4%. Validation: 94.5 / 90.6 / 86.6 -> 95.4 / 90.6 / 88.7. Against pre-sprint main (V2, old renderer; validation e2e
  93.9 / 90.6 / 64.2) the renderer v5 work moved others more than the tagger did.
- **Judge v2** agrees with a hand read on 94.9% of weighted spans (judge v1 85.5%, strict 87.9%).
- **Next:** the renderer and its accepted lists (83 of 103 validation fact misses are on gold tags), names inside email handles (caps
  names for every tagger), judge v2 as the second metric. The tagger work is done unless a new language needs it.

## 2. Why the tagger failed (M1)

`docs/archive/reports/tagger_failure_dossier.md`. Short form: the tagger cost 1.7 facts points e2e, and most of that is a **definition mismatch**: gemma_v1 was
labelled with prompt v3e, while the eval gold follows the NORMALISE prompt. Word-joined ranges (`5 se 7`) were three spans in training and one RANGE in
the gold (131 validation spans, 15 tagged RANGE). Short forms (`A/c`, `Opp.`) were PLAIN in training (288 spans, 1 tagged). Labelling the validation
replies with the aligned prompt v5a raises the labels' own tag_ok from 93.4 to 99.0 (facts) and 63.2 to 78.6 (others).
What is left after that is structural (names inside email tokens, fractions before units, product names that the gold calls ID).

## 3. Schema v5 (M2)

`docs/components/tags_v5.md`: 16 leaf tags (v4a + TITLE / SHORT split of ABBREVIATION + SCORE), four families (NUM, CODE, ABBR, NAME) for the two-level tagger,
and RANGE as composition (ends + JOIN) as an alternative scheme.

| oracle labels (validation, e2e, renderer v5) | facts | names | others |
|---|---|---|---|
| V2 tagger | 93.9 | 90.6 | 75.3 |
| gold 14-class | 95.5 | 90.6 | 88.8 |
| gold v16 | 95.5 | 90.6 | 89.6 |
| Gemma v5a labels | 95.2 | 90.4 | 86.4 |

## 4. Data v5 (M3)

Gemma 4 31B with prompt v5a labelled 60,000 gemma_v1 rows ("real": harvested agent-style text, 1 failure) and 59,993 of its own synthetic
replies (`dataset_generation/data/tagging_v5/write.py`: 12,000 briefs x 5 replies, each brief names target classes and confusers).
`build_data.py` (on the cluster, `jobs/build.sh`) drops any row that shares an 8-gram with eval clean + hand-written text or contains an eval
PHONE / EMAIL / ID value: real 173 + synthetic 676 rows (626 of them synthetic codes that hit an eval value). Result
(`tagger/experiments/two_level/results/build_report.md`):

| file | rows | note |
|---|---|---|
| v5_real_train | 58,554 | real rows, v5a labels (19.6% span-free) |
| v5_synth_train | 57,080 | synthetic, v5a labels (0.9% span-free) |
| v5_train | 115,634 | both |
| v5_dev | 3,509 | held-out real + synthetic |
| v1sub_rule16 | 58,554 | the same real rows, v3e labels moved to v16 by rule (control for "LLM relabel vs rule") |
| gemma_v1_rule16 | 296,335 | the rest of gemma_v1 train, rule-moved to v16 |

The synthetic rows carry what the real ones lack: SCORE 3,544 vs 522 spans, FRACTION 1,619 vs 34, RANGE 13,669 vs 2,625, SHORT 12,552 vs 3,883.
The rule relabel agrees with Gemma's v5a labels on the head classes but finds far fewer SCORE (69 vs 522) and SHORT (2,408 vs 3,883) spans.

## 5. Experiments (M4, M5)

All arms: MuRIL base + CRF, bs 32, lr 5e-5, seed 4 unless noted; e2e on validation with the renderer of 660583d (all arms comparable);
strict facts / names / others. Full table with dev span F1 and tag_ok: `tagger/experiments/two_level/results/arms_val.md`.

### E1 ladder (what each change is worth)

| step | arm | facts | names | others |
|---|---|---|---|---|
| today's tagger | V2_s1234 (gemma_v1 v3e incl. claude_synth, ~33k steps) | 93.9 | 90.6 | 75.3 |
| same recipe, sprint trainer, open-model data only | e1_v14_v1_30k | 93.2 | 90.8 | 75.0 |
| 58k real rows, v3e labels moved to v16 by rule | e2_rule_real | 93.6 | 90.6 | 73.6 |
| **the same 58k rows relabelled with prompt v5a** | e1_v16_real | 94.3 | 90.6 | **81.9** |
| + 57k Gemma synthetic rows with confusers | e1_v16_v5 | 94.5 | 90.6 | 84.9 |
| + 100k gemma_v1 rows moved to v16 by rule | e2_v5_plus_v1 | **94.9** | 90.6 | 86.1 |

Output scheme on the same 115k rows (3 seeds, mean): v16 94.7 / 90.6 / 85.7, two-level 94.8 / 90.5 / 85.6, range as composition
94.5 / 90.7 / 86.2. With the v1 mix: v16 94.9 / 90.6 / 85.9, comp 94.8 / 90.6 / 86.1, two 94.8 / 90.6 / 86.4. Seed spread is up to
1.7 points of others, as large as any scheme effect, so the two-level and composition outputs are not promoted.

### E2 data mix and scaling

| arm | rows | facts | names | others |
|---|---|---|---|---|
| synthetic only | 57k | 94.6 | 90.1 | 84.1 |
| real + 6k / 18k synthetic | 65k / 77k | 94.7 / 94.5 | 90.6 | 85.1 / 85.3 |
| first 5k / 10k / 25k / 50k of v5_train | | 94.4 / 94.5 / 94.7 / 94.5 | 90.3-90.6 | 84.2 / 86.3 / 86.1 / 85.6 |
| unsure-token weight 0.5 / 0.3 (v5_train) | 115k | 94.6 / 94.7 | 90.6 / 90.3 | 85.1 / 85.6 |
| v5 + v1, 30k steps | 215k | 94.7 | 90.8 | 85.4 |

The curve is flat after ~10k rows: 5,000 rows labelled with the right definitions beat 355k rows labelled with the old ones (94.4 / 84.2
vs 93.2 / 75.0). Synthetic rows matter for the classes real text rarely has (SCORE, FRACTION, RANGE); alone they cost names.

### Ablations (§5b)

- **Plain fixes** (Member C; short forms only on ABBREVIATION, units only inside MEASURE): with V2 tags they cost 10 e2e others; with the
  v5 tagger still 1.6 (87.8 vs 86.2), all 31 changed replies better or equal without them. The short-form half is reverted
  (`RIME_PLAIN_SHORT`, default on), the unit guard kept (`frontend/experiments/plain_fixes_ablation/README.md`).
- **source_reader MONEY** (Member C's literal reader): 13 spans change, no score moves; kept opt-in (`RIME_SOURCE_READER=1`).
- **Same-word role confusers / editor operation inventory**: used as recipes in the synthetic writer briefs (`dataset_generation/data/tagging_v5/`).

## 6. Renderer v5 and judge v2 (M6, M7)

Renderer v5 (`c62f74e`, `frontend/experiments/renderer_v5/README.md`): validation others decode 66.7 -> 88.7, e2e (V2 tags) 64.2 -> 75.3.
Judge v2 (`fe0da32`, `eval/experiments/judge_v2/README.md`): out-of-pair span verdict; reply `misread` (non-gating) vs `rewritten`.
On 160 hand-read spans (weighted to 3,706) it agrees with the hand verdict 94.9% of the time, against 85.5% for judge v1 and 87.9% for the
strict accepted-list check; facts e2e strict / v1 / v2: hi-en 96.5 / 86.7 / 94.9, ta-en 90.8 / 88.0 / 95.4. Weak spots: PHONE, PLAIN.

After E3 two more renderer passes used the chosen tagger's validation errors (`tagger/experiments/two_level/results/error_analysis_val.md`):
plain short forms back on (66a8441, §5b), no lone `)` (8a025f2), and round 2 (a4d8de3: Tamil numeric dates, decimal lakh/crore, carat,
Roman numerals, head word + code, dotted versions, `#N`, ratios, day ranges, model-tail IDs). 73 changed decode segments read by hand:
~66 better, 0 worse.

Final validation, renderer at HEAD (strict; reply = reply score):

| system | tag_ok facts / names / others | decode facts / names / others | e2e facts / names / others | e2e reply |
|---|---|---|---|---|
| V2 tagger (before the sprint) | 92.4 / 86.2 / 61.8 | 96.2 / 90.8 / 90.5 | 94.5 / 90.6 / 86.6 | 93.0 (91.8–94.1) |
| **e2_v5_plus_v1** (chosen) | 98.7 / 85.7 / 76.8 | 96.2 / 90.8 / 90.5 | **95.4 / 90.6 / 88.7** | **94.5 (93.4–95.4)** |

(Pre-sprint main, V2 tags and the old renderer: e2e 93.9 / 90.6 / 64.2.) The decode column is identical: it uses gold tags, so it measures
the renderer alone. The tagger's share of the e2e loss fell from 1.7 to 0.8 facts points and from 3.9 to 1.8 others points. v5 tag_ok is
scored after projecting TITLE / SHORT -> ABBREVIATION and SCORE -> CARDINAL (`schemes.TO14`); the runner's tagger column counts the raw v16
tags as misses (55.1 others before the projection), so re-score a v16 labels file projected to 14 classes before reading that column.

## 7. Test split (once)

Job 190940 (code 9fbe862, 19 Nov 06:10), `tagger/experiments/two_level/jobs/test.sh`, eval clean `test` (519 replies, 865 fact spans).
Both rows use the same renderer, so decode is identical and only the tagger differs. Reports: the cluster `workdir/member_a/holy_out/v5_test_{e2_v5_plus_v1,V2}/REPORT.md`.

| tagger | tag_ok facts / names / others | e2e facts | names | others | reply (95% CI) | facts lost to the tagger |
|---|---|---|---|---|---|---|
| V2 (before) | 92.0 / 87.0 / 63.5 | 94.2 | 91.6 | 83.2 | 93.5 (91.7–95.0) | 2.3% |
| **e2_v5_plus_v1** | 97.5 / 87.0 / 78.4 | **94.9** | 91.6 | **85.0** | **94.6 (93.0–95.9)** | 1.4% |
| gold tags (decode) | | 96.0 | 92.0 | 87.9 | 95.4 (93.9–96.6) | 0 |

By pair (e2e facts / names / reply): hi-en 96.0 / 92.4 / 95.3 for both taggers; ta-en V2 92.1 / 90.8 / 91.4 -> v5 93.6 / 90.8 / 93.8.
The gain is all in Tamil-English, where V2 lost the most. The gap from e2e to decode (gold tags) closes from 1.9 to 0.8 reply points.

The validation gains hold in direction and roughly in size for facts (+0.9 val, +0.7 test) and reply (+1.5, +1.1); others gain less on test
(+2.1 val, +1.8 test). Decode others is lower on test than on validation (87.9 vs 90.5): the renderer rounds were fitted to validation misses,
so part of that gain does not carry over.

## 8. What did not work, and what next

**Did not pay off (within seed noise, kept as code, not promoted):** the two-level (family + leaf) head and range-as-composition (ends + JOIN)
scored like a flat 16-tag CRF on the same data (3 seeds each, §5). More data past ~10k aligned rows, 30k steps, and down-weighting tokens
Gemma was unsure of did not help either. The tagger is no longer the bottleneck on facts: on validation it causes 7 of 103 e2e fact misses.

**Next, in order of expected value:**
1. **Renderer, then accepted lists.** 83 of the 103 e2e fact misses and 155 of the 209 others misses happen on gold tags. Open cases are in
   `docs/wrong_cases.md` (WC-S6, S8, S11, S12). A part of the strict misses are list gaps where the reading is right (e.g. a Tamil date before
   தேதியில, read year-first so தேதி is said once): add those forms to `patches.jsonl` with a reviewer, or score with judge v2.
2. **Names inside email / UPI handles** cap names at 90.6 for every tagger (46 of 56 name misses): the gold tags the whole handle EMAIL, and
   the renderer spells it. Reading the name part of a handle as a name (inside the EMAIL reader) is a renderer change, not a tagger one.
3. **Judge v2 as the second metric** in every run (`eval/jobs/run.sh judge`), PHONE and PLAIN prompts first, since it agrees with hand
   reading 95% of the time against 88% for strict.
4. **Tagger:** only if a new language or domain needs it. The recipe is fixed: a few thousand rows labelled with the prompt that matches the
   eval definitions (v5a), plus Gemma synthetic rows with confusers for the rare classes. Do not tune the scheme further.
