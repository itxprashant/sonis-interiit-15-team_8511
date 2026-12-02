# two_level: tagger v5 sprint experiments (2026-11-18/19)

Plan: `docs/archive/plans/tagger_two_level_sprint.md`. Schema: `docs/components/tags_v5.md`. Dossier: `docs/archive/reports/tagger_failure_dossier.md`.

**Question.** Does a tagger trained on labels that follow the eval definitions (prompt v5a, 16 classes), on denser data (Gemma synthetic replies
with confusers), and/or with a two-level or range-as-composition output, raise e2e facts / names / others on eval **validation**
over today's V2 tagger, and by how much for each change?

**Inputs.** gemma_v1 (`$A/rime-train/out/train/gemma_v1.jsonl.gz`, claude_synth dropped); gemma_v5 = Gemma 4 31B labels with prompt v5a on
60k gemma_v1 rows (`rows_v1sub`) and on Gemma's own synthetic replies (`dataset_generation/data/tagging_v5/write.py`). Files are built by
`build_data.py` (decontaminated against eval clean + hand-written). The eval items are `W/holy_out/v5_val_base/items.json`.

**Criterion.** Per arm: dev span F1 (exact extent, per class) on `v5_dev`; e2e on validation with the regex renderer (strict facts / names /
others, then judge), against V2_s1234 = 93.9 / 90.6 / 75.3 (renderer v5). An arm wins if facts and others rise and names do not fall beyond the CI.
The test split is run once, at the end, for the chosen arm only.

**Files.**
- `p1/`: definition diff (eval gold vs v3e vs v4a vs renderer), meta-pattern sweep.
- `schemes.py`: the label schemes v14 / v16 / comp / two and their projections (torch-free).
- `train.py`: MuRIL + CRF trainer, one arm per call; writes `labels_tagger.json` for the eval runner.
- `arms.tsv`: every arm (E1 ladder, E2 scaling and mix); `jobs/train.sh` trains a `+`-joined list of arms, then runs xlit / regex / score.
- `build_data.py`: training files from the Gemma labels, plus the rule relabel `rule16` of gemma_v1 (on the cluster: `jobs/build.sh`).
- `collect.py`: the results table from the train logs (`results/arms_val.md`); `accept.py`: prompt acceptance (`results/accept_v5a_val.md`).
- `jobs/test.sh`: the one test-split run: `train.py --load <arm dir>` labels the test items, then xlit / regex / score.

## Results

(validation, regex renderer after `c62f74e`, e2e on the V2 run's xlit cache; strict facts / names / others; LOGBOOK has the dated entries)

**E0 oracle (2026-11-19 00:38 IST).** Labels given to the renderer in place of a tagger's:

| labels | facts | names | others |
|---|---|---|---|
| V2 tagger (today) | 93.9 | 90.6 | 75.3 |
| gold 14-class | 95.5 | 90.6 | 88.8 |
| gold moved to v16 (ABBREVIATION -> TITLE before a NAME else SHORT; score-shaped gold CARDINAL -> SCORE, 32 spans) | 95.5 | 90.6 | 89.6 |
| Gemma 4 31B with prompt v5a (what a tagger that learns v5a perfectly would give) | 95.2 | 90.4 | 86.4 |

So the room a better tagger has is +1.6 facts / +13.5 others (V2 -> gold), and +1.3 / +11.1 of it is reachable from v5a labels. The SCORE
split itself is worth +0.8 others (the `x:y` ratios, `178/6`, `3 × 10`). The renderer was tuned on these validation rows (renderer agent), so the
test split is the honest check. Prompt acceptance: `results/accept_v5a_val.md`.

**E1 / E2 (2026-11-19 04:12 IST).** All arms: seed 4, MuRIL + CRF, bs 32, lr 5e-5, renderer at `660583d` (before the plain short-form
default), e2e on the V2 run's xlit cache. Full table (incl. dev span F1 and tag_ok): `results/arms_val.md` (`collect.py`).

| arm | what changes | e2e facts | names | others |
|---|---|---|---|---|
| V2_s1234 | today's tagger (gemma_v1 v3e incl. claude_synth, ~33k steps) | 93.9 | 90.6 | 75.3 |
| e1_v14_v1_15k / _30k | same recipe, sprint trainer, no claude_synth | 93.1 / 93.2 | 90.8 / 90.8 | 73.8 / 75.0 |
| e2_rule_real | 58k real rows, v3e labels moved to v16 by rule | 93.6 | 90.6 | 73.6 |
| e1_v16_real | the same 58k rows relabelled by Gemma with prompt v5a | 94.3 | 90.6 | 81.9 |
| e2_synth_only | 57k Gemma synthetic rows only | 94.6 | 90.1 | 84.1 |
| e2_real_synth10 / 25 | real + 6k / 18k synthetic | 94.7 / 94.5 | 90.6 / 90.6 | 85.1 / 85.3 |
| e1_v16_v5 | real + synthetic (115k), v16 | 94.5 | 90.6 | 84.9 |
| e1_v14_v5 / e1_two_v5 / e1_comp_v5 | same data, scheme v14 / two-level / range as composition | 94.7 / 94.5 / 94.4 | 90.6 | 85.0 / 85.6 / 86.1 |
| e1_v16_v5_a05 / e2_a03 | unsure-token weight 0.5 / 0.3 | 94.6 / 94.7 | 90.6 / 90.3 | 85.1 / 85.6 |
| e2_n5k / 10k / 25k / 50k | scaling: first N rows of v5_train (4k-15k steps) | 94.4 / 94.5 / 94.7 / 94.5 | 90.3-90.6 | 84.2 / 86.3 / 86.1 / 85.6 |
| e2_v5_plus_v1 | v5_train + 100k gemma_v1 rows moved to v16 by rule, 20k steps | **94.9** | 90.6 | 86.1 |

Reading. (1) The labels, not the model: on the same real rows, prompt v5a labels beat rule-moved v3e labels by +0.7 facts / +8.3 others
(e2_rule_real vs e1_v16_real). (2) Gemma's synthetic rows add ~3 others on top of real rows (they carry the SCORE / FRACTION / RANGE /
SHORT spans real text lacks); alone they cost 0.5 names. (3) Scaling is flat after ~10k rows: definitions, not volume. (4) The output
scheme (v14 / v16 / two-level / comp) moves others by about 1 point, inside seed noise (E3 has seeds 5 and 6). (5) Names do not move
(90.6 = the gold-tag oracle): the name gap is in transliteration, not tagging. Every v5 arm beats V2 on facts and others.

**E3: seeds (2026-11-19 05:31 IST).** Seeds 4 / 5 / 6, e2e mean (min-max), same renderer as E1/E2:

| data x scheme | facts | names | others |
|---|---|---|---|
| v5_train, v16 | 94.7 (94.5-94.8) | 90.6 | 85.7 (84.9-86.6) |
| v5_train, two-level | 94.8 (94.5-95.0) | 90.5 | 85.6 (85.0-86.1) |
| v5_train, comp | 94.5 (94.4-94.6) | 90.7 | 86.2 (86.0-86.6) |
| v5 + 100k gemma_v1 rule16, v16 | **94.9 (94.9-95.0)** | 90.6 | 85.9 (85.4-86.1) |
| v5 + 100k gemma_v1 rule16, comp | 94.8 (94.6-94.9) | 90.6 | 86.1 (85.7-86.4) |
| v5 + 100k gemma_v1 rule16, two-level | 94.8 (94.6-95.0) | 90.6 | 86.4 (86.1-86.8) |
| v5 + v1, v16, 30k steps (seed 4) | 94.7 | 90.8 | 85.4 |

Seed spread (up to 1.7 others) is as large as any scheme or mix effect. **Choice: `e2_v5_plus_v1`** (v16 CRF, v5_train + 100k
rule-moved gemma_v1 rows, 20k steps, seed 4): best and tightest facts, the simplest head (one CRF, the 16 tags the renderer reads). The two-level
and range-as-composition outputs are kept as code but not promoted: no gain beyond noise. Test split: `jobs/test.sh`, once (report §7).
