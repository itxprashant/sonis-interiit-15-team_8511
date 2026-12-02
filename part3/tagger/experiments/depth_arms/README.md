# depth_arms: how much of train_v7 does the final tagger need?

**Question.** The final tagger B_s4 trained on all of `train_v7` (127,947 rows). How do its scores fall with 1/8, 1/4 and 1/2 of
those rows, everything else fixed? This is the data-size curve the end-term report asks for (an ablation, not a pick).

**Inputs.**
- Training rows: `$W/final_v7/data/train_v7.jsonl` (the same file B_s4 read). An arm reads `train_v7.jsonl:N`, which `train.py`'s
  `load_rows` turns into the first N rows after one shuffle by `rng_for("final_v7_train", "rows")`. The shuffle does not depend on N,
  so the arms are nested: the 1/8 rows are inside the 1/4 rows, which are inside the 1/2 rows.
- Arms: `depth_8` N = 15,993; `depth_4` N = 31,986; `depth_2` N = 63,973. The full point is the existing B_s4 run.
- Fixed: variant B, seed 4, 30k steps, batch 32, dev `v5dev.jsonl`, `final_v7/jobs/train.sh` unchanged. At a fixed step count the
  small arms see their rows more often; that is the curve as run, not an epoch-matched one.

**Read.** Per arm, the checkpoint with the best v5dev macro-F1 (the B_s4 rule, `final_v7/jobs/pick.sh`), then:
dev-R tune + hold, validation and test, each as tagger span F1 and spans@e2e facts (per pair).

**Criterion.** None: descriptive, nothing is promoted. Noise floor: the B seeds 4 / 5 / 6 at full data spread 0.42 points on dev-R
pooled facts (`final_v7/STATE.md` step 9); a gap smaller than that is reported as no difference.

**Run.** `tagger/experiments/depth_arms/submit.sh smoke|train|read` (`CLUSTER_REMOTE` must be set; code synced to
`$W/rime_endterm` first). Results: `RESULTS.md` here, LOGBOOK.
