# Sprint state (live; read this first after any compaction)

Plan: `docs/plans/tagger_two_level_sprint.md`. Branch: `tagger-v5-sprint`. Deadline 2026-11-19 14:30 IST (no new experiments after 13:15).

## Now
- Phase: done (M0-M8, 06:20 IST 19 Nov). Log of the night below.
- 02:05 Background `scratchpad/ladder.sh`: waits for the 6 label jobs (ETA ~03:05), fetches labels, build_data locally -> `outputs/tagger_v5/data_v5`,
  uploads, submits J1-J6 (E1+E2 arms, logs `logs/tr_J*.out`). Parity arms 190855/56 (v14 gemma_v1 15k/30k) queued. Judge v2 = 190807 (user).
  MONEY currency agent running (doubled / invented currency words).
- 03:10 Labels all done (v1sub 29919+30080, synth 15k x4, 1 bad). scp too slow (130 kB/s) -> ladder.sh stopped; build on the cluster: build 190871 (debug)
  -> J1-J6 190872-77 (afterok). Parity arms done: v14 gemma_v1 15k 93.1/90.8/73.8, 30k 93.2/90.8/75.0 e2e (V2 93.9/90.6/75.3): trainer ~ V2.
  Judge v2 190807 (user) stalled (17 calls in 2 h, vLLM idle; flash I/O?), left to expire; rerun 190878 under user -> holy_out/v5_val_base_judge_v2b.
  MONEY currency fix committed 660583d (reply +0.1, no other change).
- 03:50 E1/E2 first results (e2e facts/names/others, validation; V2 93.9/90.6/75.3; v14 gemma_v1 15k 93.1/90.8/73.8):
  v16_v5 94.5/90.6/84.9, two_v5 94.5/90.6/85.6, comp_v5 94.4/90.6/86.1, v16_real 94.3/90.6/81.9, synth_only 94.6/90.1/84.1,
  n5k 94.4/90.3/84.2, n10k 94.5/90.3/86.3, n25k 94.7/90.4/86.1, v5_plus_v1 94.9/90.6/86.1. Rest of J2-J6 running.
  E3 submitted 190900-04 (K1-K5: seeds 5/6 of leaders, comp/two on v5+v1, v5+v1 30k). Table: `collect.py` over logs.
  §5b re-run with e2_v5_plus_v1 labels running locally (outputs/tagger_v5/ablate_v5plusv1).
- 04:15 E1/E2 done (README two_level). E3 K1-K5 running (~05:15). Do NOT sync until K jobs end (renderer changed: 66a8441 plain short
  forms, 8a025f2 brackets) -> arms stay comparable; re-render the chosen arm locally with HEAD. Judge v2 190878 running.
- 05:31 E3 done: all scheme x mix within seed noise; chosen e2_v5_plus_v1. Renderer round 2 committed (a4d8de3): e2e 95.4/90.6/88.7.
  Test base 190907 done (items + V2 tags + xlit on test). Test run test.sh ARMS=e2_v5_plus_v1+V2 being submitted (sync stalling).
- 06:10 Sync of 9fbe862 copied the tree (rsync code 24 = a local file vanished; key files md5-checked equal) but no .synced_sha (the dir
  belongs to the sync account; user cannot write it). Test run 190940 (ARMS=e2_v5_plus_v1+V2) queued. Report §5/§6/§8 and AGENTS.md done.
- 06:20 Test 190940 done; M8 done. Sprint goal met (M0-M8).
- Next actions: none; the sprint is closed. Follow-ups are in the report §8.
## Milestones
| M | What | Status | Commit |
|---|---|---|---|
| M0 | setup + validation tagger run | done 23:50 | 18a8b14 |
| M1 | failure dossier | done 01:00 | (this commit) |
| M2 | schema v5 + oracle E0 | done 00:38 (E0: gold16 95.5/90.6/89.6, v5a-labels 95.2/90.4/86.4 e2e) | f0746e6, E0 commit |
| M3 | data v5 (prompt accepted, Gemma jobs done) | done 03:11: v5_real_train 58,554 / v5_synth_train 57,080 / v5_dev 3,509 (build 190871) | (this commit) |
| M4 | E1 ladder | done 04:12 (seeds in E3) | 9c9c614 |
| M5 | E2 mix + scaling | done 04:12 (flat after 10k; relabel +8.3 others) | 9c9c614 |
| M6 | judge v2 | done 04:15: judge v2 = hand 94.9% (v1 85.5%, strict 87.9%), run 190878 | fe0da32, (this commit) |
| M7 | renderer v5 + e2e | done 05:31: v5 tagger + renderer e2e 95.4/90.6/88.7 (V2+renderer v5: 93.9/90.6/75.3) | c62f74e, 66a8441, a4d8de3 |
| M8 | test run, report, docs | done 06:20: test e2e 94.9/91.6/85.0 reply 94.6 (V2 94.2/91.6/83.2, 93.5); report, LOGBOOK, AGENTS.md | (this commit) |

## Running jobs
| Job id | Queue | What | Submitted | Expected end | Output |
|---|---|---|---|---|---|
| 190727 | standard | V2 tagger + xlit + regex decode/e2e on `validation` (TAG v5_val_base) | 23:38 | DONE | `outputs/holy/v5_val_base` (local) |
| 190738 | standard | LLM judge on v5_val_base | 23:55 | ~01:00 | `W/holy_out/v5_val_base_judge`, log `W/logs/judge.out` |
| 190739 | debug | writer smoke N=40 briefs | 23:50 | DONE: 200/200 ok, 20 words avg; moved to `W/tagger_v5/data/synth_smoke.jsonl` | |
| 190750 | standard | write N=12000 briefs x5 + synthrows + label synth (v5a) | 23:56 | ~03:00? | `W/tagger_v5/data/{synth_raw,rows_synth,labels_synth}.jsonl`, log `logs/write.out` |
| 190753 | standard | label val (acceptance, unsharded) + v1sub shard 0/2 | 23:58 | ~02:30? | `labels_val.jsonl`, `labels_v1sub_0.jsonl`, log `logs/lab0.out` |
| 190752 | standard | label v1sub shard 1/2 | 23:56 | ~02:30? | `labels_v1sub_1.jsonl`, log `logs/lab1.out` |
| 190786-89 | standard | label synth shards 0-3/4 (waitrows+label); 190750 is jobcancel'd at its label step | 00:42 | ~02:15 | `labels_synth_{0..3}.jsonl`, logs `labsyn*.out` |
| 190759 | debug | trainer smoke: smoke_v14+smoke_two+smoke_comp, DEV=v1_dev.jsonl | 00:04 | running 00:38; v14 0.128 s/step bs32 | `W/tagger_v5/runs/smoke_*`, log `logs/train_smoke.out` |

## Decisions (with why)
- 2026-11-18 23:4x (user): branch `tagger-v5-sprint` = local main + WIP commit of every dirty file (except `.claude/`) + merge of origin/main
  (`f993015`; LOGBOOK keeps both blocks, AGENTS.md keeps explainer.md + spelling_ranker + wrong_cases lines). Never commit/push/rebase onto
  `member_c-retrieval-research` (a parallel agent works there): copy files instead. Never touch Member C's cluster jobs or `member_a/member_c_part3_research/`.
- (user) GPU: no hard cap, but do not abuse. Smoke tests may be light, or skipped when the queue is long and the job is certain to work.
- (user) Data: anything trained on at large scale is generated by open models (Gemma 31B). Claude may write templates, rules and
  actor-critic loops (e.g. Claude as critic of Gemma output) as long as Claude-written text is not itself trained on. `claude_synth` rows dropped.
- Take from Member C's work: plan §5b (plain fixes measured with v5 tagger; editor operation inventory as NUM sub-tags; same-word role
  interventions as confuser recipe; source_reader MONEY as an ablation row; judge ideas into G7).

## Results so far (number, file)
- 01:20 first arms (6k steps, lr 3e-5; e2e facts/names/others, renderer v5): V2 93.9/90.6/75.3; e1_v14_v1 90.7/91.3/73.5 (trainer under-trained:
  V2 = 33k steps lr 5e-5 incl. claude_synth); rule16 v16 90.4/91.9/76.5, two 90.7/91.6/76.4, comp 91.1/91.8/77.8. Budgets now 15k steps lr 5e-5.
- §5b: plain fixes cost e2e others 10 pts with V2 tags (85.3 vs 75.3); decide with v5 tagger (`frontend/experiments/plain_fixes_ablation/run_table.py --labels`).
  source_reader: no score change.
- Validation baseline (V2 tagger, `outputs/holy/v5_val_base/REPORT.md`): tag_ok facts 92.4 / names 86.2 / others 61.8;
  regex@decode facts 95.6, reply 94.9; regex@e2e facts 93.9, reply 92.7. So the tagger costs about 1.7 facts points, 21 of them word-joined RANGE.
- Dossier tables `outputs/tagger_v5/dossier_val/tables.md`: short forms 288 spans, 1 tagged ABBREVIATION, gold-tag ok only 94 (renderer gap);
  word-joined RANGE 131, 15 tagged RANGE; names inside email/UPI 69, 0 tagged NAME.
- P1: `tagger/experiments/two_level/p1/definition_diff.md` (top 10 disagreements), `meta_patterns.md` (FRACTION 60 train vs 133 val spans;
  49.7% train rows span-free vs 0% val; ID-vs-PHONE split inconsistent).

## Open questions / parked
- 01:00 `eval/jobs/run.sh` submits as `CLUSTER_REMOTE` (default `user@cluster...`), not the `cluster` alias (user): the judge v2 run went
  out as job 190807 under user (same sandbox and output `holy_out/v5_val_base_judge_v2`). My duplicate 190806 was jobcancel'd; 190807 left running.
  Tell the user. From now on: submit with `ssh cluster ... submit` only, never run.sh.
- 01:05 the cluster flash: `tagger_v5/data` and `tagger_v5/runs` hang on stat/ls (I/O stall); `synthrows` in 190750 hung on it (jobcancel'd).
  rows_synth.jsonl was built locally (59,993 rows, 2,260 dev) and uploaded as `.tmp`; it still needs `mv` to `rows_synth.jsonl` when the FS is back.
- M0 test baseline DONE (23:50): sprint = main. run_all 399/0 vs 397/0, same single DIFF line on both. pytest (ignore the plain
  scripts `frontend/regex_based/tests/test_render_v2.py`, `test_render_v2_cases.py`, `frontend/common/tests/test_short_forms.py`):
  sprint 2 failed / 1148 passed, main 2 / 1135. Common failures: `test_wfst.py::test_cardinal_matches_reference[ta]`,
  `test_synth_v4.py::test_labels_follow_v3e_rules` (needs the ignored gemma_v1 file). No regression from the merge.
- Pytest/python: use `.venv/bin/python` (no system pytest).
- The cluster batch: binaries now at `/opt/batch/2026.0.0/bin`; run `ssh cluster 'bash -lc "jobstatus -u user"'`. Never tail holy.out raw
  (progress bars); use `grep -E '^====|!!!!|failed stages'`.
