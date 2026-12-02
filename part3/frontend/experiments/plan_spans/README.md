# plan_spans: does the P1 planner still help in front of the span renderer?

**Question.** The P1 planner (`frontend/planner/`, rules; LOGBOOK 2026-11-20) decides what an ambiguous span means (D13 short
forms Dr / St / Dt / min, D12 `25m` / `5k`, D9 `x/y`, D7 clock-shaped durations) and rewrites it before the renderer. It lifted
dev-R hold meaning 80.7 -> 96.2 (decode) in front of the regex renderer. The span renderer (`frontend/renderer/`) took over
some of these choices itself (`short_sense` reader, `MEASURE.glued` / `SCORE.relation` attributes) and never called the
planner; no run measured the two together. Does planner + span renderer beat the span renderer alone, with the final tagger?

**Systems.** `spans` (the final system) vs `plan` (planner -> span renderer), bench frontends in `eval/runner/frontends.py`.
Same tags (final_v7 B_s4, ckpt 30000), same transliteration, seed 4.

**Adaptation made before the hold read (29 Nov).** The planner wrote its rewrites for the regex renderer. One change, found
on the planner's own hand-written unit cases (not dev-R or eval rows): a D9 slash rewrite (`140/90` -> `140 by 90`) was one
CARDINAL span, which the span renderer spells letter by letter (`B Y`). Now each number is its own CARDINAL span and the
joining words are plain words. Nothing else in the planner changed (cues, margins, deciders).

**Development read (dev-R tune, gold labels, decode, identity transliteration; 29 Nov):** meaning verdict all
`spans` 97.2, `plan` 98.8 (+1.6; debit 77.3 -> 100, minimum 80 -> 100, duration 66.7 -> 87.5, marks 84.6 -> 100, district
92.3 -> 100, street 96.7 -> 100; no meaning lower). P1's cues were written on tune, so this is optimistic.

**Inputs for the decision.** B_s4's labels and transliteration from the pick and validation runs on the cluster
(`$W/final_v7/pick_B/B_s4_hold`, `$W/final_v7/val/B_s4_validation`: `items.json`, `labels_tagger.json`, `xlit_e2e.json`),
rendered locally with this branch's code (rendering is CPU only). Test is not read.

**Criterion (written before the hold and validation reads).** Promote `plan` to the default (`build_frontend`, holy.sh
stages) only if all hold:
1. dev-R **hold**, e2e, meaning verdict (`eval/scoring/devr_meaning.py`), all rows: `plan` - `spans` >= +1.0.
2. no dev-R hold meaning family with n >= 10 drops by more than 5 points.
3. eval **validation**, e2e, strict facts: `plan` >= `spans` - 0.3, and replies that lose a fact <= replies that gain one.
4. 0 render errors.
Reported, not gating: dev-R hold at decode, validation `others` and per class.
If it passes, the heard (TTS -> ASR) check runs before the freeze; if it fails, the planner stays opt-in (`plan`) and is not removed.

## Results (29 Nov, read once)

Rendered locally from B_s4's cluster labels and transliteration (`~/projects/cluster_pull/plan_spans/`, outside the repo). The local
`spans@e2e` text equals the cluster's on 1,186 of 1,187 validation replies; on the one left (`sangraha_ta:0deaea7ed884`) the cluster's trace
kept the raw input (a render error in the older code), here it renders.

| criterion | spans | plan | verdict |
|---|---|---|---|
| 1. dev-R hold e2e meaning, all (522 checks) | 93.9 | **95.8** (+1.9) | pass |
| 2. hold families n >= 10 down > 5 points | | none | pass |
| 3. validation e2e strict facts | 95.2 | 95.2 (0 replies lose a fact, 0 gain) | pass |
| 4. render errors | 0 | 0 | pass |

Reported: dev-R hold decode (gold labels, identity transliteration) 96.4 -> 97.3; hold e2e hi-en 95.1 -> 95.9, ta-en 92.8 -> 95.7;
gains in debit 88.9 -> 100, district 84.6 -> 92.3, drive 87.5 -> 100, minimum 50 -> 75 (n 4), duration 40 -> 80.
Validation: the planner changes 8 of 1,187 replies; `others` 89.1 -> 89.0. ABBREVIATION 90.8 -> 91.3 (`min.` read `minimum`, not
`minutes`, twice). CARDINAL 90.9 -> 88.4, three slash spans (D9): Tamil `720/720` `எழுநூற்று இருபதுக்கு எழுநூற்று இருபது` -> `... out of
...`; Hindi `BP 130/85` `बाय` -> Roman `by` (the inserted word has no transliteration); `BP 150/100` `one fifty by` -> `one hundred
fifty by`. D9 gained nothing on hold (bp, marks, cricket 100 both ways); it is the planner's weak part next to the span renderer's
own `SCORE.relation` reading. Not changed after this read; a fix (drop D9, or give the inserted word the reply's script) needs
its own check on unread rows.

**Decision: promoted.** Bench `spans` and `build_frontend` now run the planner first; the old path is bench frontend
`spans_noplan`. Next: the heard check (holy, TTS -> ASR) before the freeze.

## Trim (29 Nov, after the promotion): which deciders still earn their place?

Question (Member A): the three validation losses come from D9; does the final tagger make any decider redundant? Leave-one-out
(`ablate.py`, traces `trace_abl-<config>@<level>.jsonl`) on every set already read above; no new data, test not read.

| meaning verdict, all | no planner | full | no D7 | no D9 | no D12 | no D13 |
|---|---|---|---|---|---|---|
| dev-R tune, gold labels, decode | 97.2 | 98.8 | 98.4 | 98.5 | 98.8 | 97.9 |
| dev-R hold, gold labels, decode | 96.4 | 97.3 | 97.1 | 97.3 | 97.3 | 96.6 |
| dev-R hold, B_s4, e2e | 93.9 | 95.8 | 95.0 | **95.8** | 95.6 | 94.8 |

- **D9 (slash) removed.** With B_s4 tags every slash score is a SCORE span with a relation (hold: 16 en / 4 hi / 7 ta) and the
  renderer reads it; D9's rewrites on hold e2e and validation change only wording, and for the worse (Roman `by` in a Hindi reply
  for `बाय`, English `out of` for the Tamil dative `இருபதுக்கு`, `one hundred forty two` for `one forty two`). Its tune gain (marks
  84.6 -> 100, 4 rows) is gold labels only: the gold set has no SCORE leaf, so `5/10` arrives as CARDINAL without a
  relation and Hindi reads it `पाँच बटा दस`, which the marks check rejects.
- **D12 cut to the race distance.** Its `m` paths (metre / minutes / million) fired 38 times on tune and 10 on hold and never
  changed an output (MEASURE.glued); `thousand` never fired. The one output it changes is `5k` near `run` / `race` -> km (hold
  e2e k_run 87.5 -> 100: the tagger had called `5k` MONEY). Kept as `_race_k`.
- **D7 and D13 kept** (each worth 0.8-1.0 points on hold e2e; D13 also the two validation `min.` gains).
- Also removed: the sense-resolver hooks (`skip`, `extra`), the unused `attrs` argument, seven cue sets (BP, MARKS, CRICKET,
  ADDRESS_NUMBER, TIME_VERB, DISTANCE, MONEY). plan.py 357 -> 281 lines, cues.py 97 -> 82.

Check: the trimmed planner's text equals the leave-one-out "no D9" text on all four sets (0 rows differ). Result:

| | spans_noplan | full (promoted) | trimmed |
|---|---|---|---|
| dev-R hold e2e meaning | 93.9 | 95.8 | **95.8** |
| validation facts | 95.2 | 95.2 | **95.2** |
| validation others (CARDINAL / ABBREVIATION) | 89.1 (90.9 / 90.8) | 89.0 (88.4 / 91.3) | **89.3 (90.9 / 91.3)** |

Caveat: hold and validation were read once for the promotion; the trim is a removal measured on them, not a tuned change.

Open (not the planner's): the Hindi rule book joins `out_of` with `बटा` (`frontend/common/reading/rules/hi/SCORE.star`), which
reads as a fraction; B_s4 gave no `SCORE.hi~out_of` on hold or validation (marks come as `SCORE.en`), so no shipped reply hits it.
Finding more planner cases needs B_s4 tags on dev-R tune (a cluster tag + xlit run), not more reads of hold.
