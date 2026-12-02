# depth_arms results (29 Nov 2026)

Code: one snapshot in `$W/rime_endterm`, synced from `endterm` @ a1e529e0 before the cleanup. The arms' reads and the B_s4 re-read (jobs
217899 / 217900 / 217901) all ran from it: fallback not wired in, sanitizer on, P1 planner on. B_s4's test row is therefore a re-read on
this snapshot (facts 95.1), not the 29 Nov read-once number (95.4) of the older code.

Checkpoints (the B_s4 rule: best v5dev macro-F1, `final_v7/jobs/pick.sh`):

| arm | rows | picked step | v5dev macro-F1 |
|---|---|---|---|
| depth_8 | 15,993 | 8,000 | 0.963 |
| depth_4 | 31,986 | 20,000 | 0.9602 |
| depth_2 | 63,973 | 26,000 | 0.963 |
| B_s4 (full) | 127,947 | 30,000 | 0.9672 |

Columns:
- `tagger facts`: the tagger gives the fact a span of its class;
- `facts`: spans@e2e, the strict verdict, with per pair;
- `names`;
- `reply score`: Appendix A hash bootstrap over replies, seed 4, key `depth_arms/<set>/<arm>`;
- `reply − full`: paired over the same replies, identical draws, key `depth_arms/<set>`.

Numbers: `eval.scoring.appendix_a` over each run's `rows/{spans,replies,tagger}.csv`.


### tune (facts n=1497)

| arm | tagger facts | facts | hi-en | ta-en | names | reply score (CI) | reply − full (paired CI) |
|---|---|---|---|---|---|---|---|
| depth_8 | 96.8 | 92.3 | 94.6 | 90.1 | 95.0 | 93.1 (91.8–94.4) | -0.1 (-0.6 to +0.6) |
| depth_4 | 97.2 | 92.5 | 95.4 | 90.0 | 95.5 | 93.2 (92.0–94.4) | +0.0 (-0.6 to +0.7) |
| depth_2 | 97.7 | 92.9 | 95.8 | 90.3 | 95.5 | 93.6 (92.2–94.8) | +0.4 (-0.2 to +0.9) |
| B_s4 | 97.3 | 92.4 | 95.2 | 89.8 | 95.7 | 93.2 (91.9–94.5) | — |

### hold (facts n=651)

| arm | tagger facts | facts | hi-en | ta-en | names | reply score (CI) | reply − full (paired CI) |
|---|---|---|---|---|---|---|---|
| depth_8 | 95.9 | 92.9 | 94.5 | 91.5 | 97.2 | 92.8 (90.7–94.8) | -1.2 (-2.5 to +0.2) |
| depth_4 | 96.8 | 92.6 | 94.5 | 90.9 | 97.2 | 92.7 (90.5–94.6) | -1.3 (-2.8 to +0.2) |
| depth_2 | 97.2 | 93.5 | 95.5 | 91.8 | 97.2 | 93.7 (91.6–95.6) | -0.3 (-1.7 to +1.0) |
| B_s4 | 97.5 | 93.5 | 95.8 | 91.5 | 97.2 | 94.0 (92.1–95.9) | — |

### pooled (facts n=2148)

| arm | tagger facts | facts | hi-en | ta-en | names | reply score (CI) | reply − full (paired CI) |
|---|---|---|---|---|---|---|---|
| depth_8 | 96.5 | 92.5 | 94.6 | 90.5 | 95.6 | 93.0 (91.9–94.2) | -0.4 (-1.0 to +0.2) |
| depth_4 | 97.1 | 92.6 | 95.1 | 90.2 | 96.0 | 93.1 (91.9–94.1) | -0.4 (-1.0 to +0.3) |
| depth_2 | 97.5 | 93.1 | 95.7 | 90.8 | 96.0 | 93.6 (92.6–94.6) | +0.2 (-0.4 to +0.7) |
| B_s4 | 97.4 | 92.7 | 95.4 | 90.3 | 96.1 | 93.4 (92.4–94.5) | — |

### validation (facts n=1994)

| arm | tagger facts | facts | hi-en | ta-en | names | reply score (CI) | reply − full (paired CI) |
|---|---|---|---|---|---|---|---|
| depth_8 | 96.4 | 95.7 | 96.9 | 94.3 | 90.4 | 94.8 (93.8–95.8) | -0.1 (-0.6 to +0.3) |
| depth_4 | 96.7 | 95.6 | 97.0 | 94.0 | 90.8 | 94.9 (94.0–95.8) | +0.0 (-0.3 to +0.3) |
| depth_2 | 98.7 | 96.0 | 97.4 | 94.5 | 90.6 | 95.2 (94.2–96.0) | +0.3 (-0.0 to +0.7) |
| B_s4 | 97.9 | 95.7 | 97.0 | 94.2 | 90.6 | 94.9 (93.9–95.8) | — |

### test (facts n=850)

| arm | tagger facts | facts | hi-en | ta-en | names | reply score (CI) | reply − full (paired CI) |
|---|---|---|---|---|---|---|---|
| depth_8 | 95.1 | 94.5 | 95.9 | 92.8 | 90.4 | 94.0 (92.5–95.5) | -0.5 (-1.2 to +0.2) |
| depth_4 | 94.9 | 94.5 | 96.3 | 92.3 | 91.2 | 94.0 (92.3–95.4) | -0.5 (-1.3 to +0.1) |
| depth_2 | 98.2 | 95.2 | 96.5 | 93.6 | 91.5 | 94.6 (93.1–95.9) | +0.1 (-0.5 to +0.7) |
| B_s4 | 96.8 | 95.1 | 96.5 | 93.3 | 91.2 | 94.5 (93.0–95.9) | — |

## Reading

- **The curve is flat.** Every arm is within the B seed spread (0.42 points on dev-R pooled) of the full run on dev-R pooled, validation
  and test facts. Every paired reply-score CI against the full run contains 0.
- **dev-R hold is the closest call.** 1/8 and 1/4 sit 1.2–1.3 points under full on reply score (CIs −2.5 to +0.2 and −2.8 to +0.2).
  1/2 is level.
- **Tamil stays about 3–5 points behind Hindi in every arm.** More of the same data does not close the gap (`tagger/experiments/audit_v7/`
  has the causes).
- **Where the losses are.** The tagger gives 96–98 % of facts the right span at every size, while the read text gets 92–96 %. The
  facts lost sit mostly after the tagger, in the renderer and transliteration. That matches `lost_at` in the bench.
- **For the report.** From about 16k rows on, `train_v7`'s size is not what limits the system. The data-size ablation shows saturation,
  not a trend to extrapolate. Steps were fixed at 30k, so the small arms saw their rows more often (picked at 8k / 20k / 26k steps);
  this is the curve as run, not an epoch-matched one.
