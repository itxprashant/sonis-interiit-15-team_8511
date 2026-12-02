# Compute, data and Pareto evidence for Part 4

This page is the evidence for the report's "Compute and data" part, Part 4 only (naturalness, speaker similarity,
pronunciation). Every number below is read from a file named next to it; where nothing was recorded the text says
`not recorded` or `not measured`. The data behind the figures is `docs/figures/pareto_data.csv` and the figures are
drawn by `docs/figures/make_pareto_figures.py` (reads that CSV only).

## 1. GPU and CPU time

Source: `logs/runs.csv` (238 rows, one per job; columns date, run, device, gpu_hours, wall_minutes, status) and the
`Compute` lines of `DECISIONS.md` (E41, S7, SER1, T1). Groups are assigned from the run name (names starting `exp_e`,
`naturalness`, `e41_remote` are naturalness; `spk_` speaker; `pron_` pronunciation; `emotion_`, `SER`, `T1`, `V3B` are
Part 2 emotion, shown for completeness).

| Group | GPU type (as recorded) | GPU-hours | of which failed / artefact | Laptop CPU wall-hours | Cluster CPU hours (log row time) | Cluster CPU node-hours quoted in DECISIONS.md |
|---|---|---|---|---|---|---|
| Naturalness | A100-80GB (E41: UTMOSv2 2.50 + GRM 3.55 = 6.05) | 6.05 | 0.06 (GRM run that produced 0 judgements, script bug) | 40.3 | 2.25 | about 2.3 (E41) |
| Speaker similarity | none (S7 states 0 GPU hours) | 0 | 0 | 10.1 | 4.4 | about 4.4 (S7) |
| Pronunciation | A100-SXM4-80GB (three cluster jobs on 2026-11-30, added from the cluster scheduler; see below) | 0.38 | 0 | 12.6 | 0.24 | not quoted |
| Final-system checks, all three criteria (2026-12-01, four runs, added from the cluster scheduler; see below) | none | 0 | 0 | 0 | 1.21 | not quoted |
| Part 2 emotion (not Part 4) | A100-80GB (T1) | 3.64 | 0.27 (sarvam-m run flagged `artefact`) | 4.9 | 28.0 | about 17 (SER1) + about 8 (T1) |
| **Total, all groups** | A100-80GB | **10.07** | 0.33 | 67.8 | 36.1 | 31.7 (sum of the quoted values) |
| **Total, Part 4 groups only** | A100-80GB | **6.43** | 0.06 | 62.9 | 8.1 | about 6.7 |

How to read the table.

- GPU hours are exactly the `gpu_hours` column summed over rows whose device names an A100; the log gives no other GPU
  type, and none is assumed. The log total for T1 is 3.64 h; DECISIONS.md says about 3.4 h (it appears to leave out one
  0.27 h post hoc rescoring). The larger value is used.
- Failed and killed rows. GPU: rows `e41_remote_grm readiness check` (two, 0.00 h) and `e41_remote_grm (0 judgements...)`
  (0.06 h), and the T1 `artefact` row (0.27 h). Laptop CPU: three rows, 50 minutes in all (two `spk_s6_fill` runs killed
  for memory, one `spk_s6_eval` failed). Cluster CPU: `e41_remote_utmos2 smoke` failed (2.5 min), the conf_ta weight
  fetch failed (4 min), and two UTMOSv2 shards were killed at the one-hour wall limit after saving 400 clips each
  (partial, 120.8 min together).
- Baselines. No row says "baseline" in its run text or status, so no baseline hours can be separated by the rule given.
  By their description in `data_manifest.csv` two laptop CPU rows are baseline runs: `naturalness/run_mango mms-300m
  wavlm-base-plus` (1,062.5 min, the first naturalness baseline) and `naturalness/run_indicmos` (87.0 min, the IndicMOS
  baseline). They used no GPU. Their 19.2 h are included in the naturalness laptop CPU figure.
- Cluster CPU "log row time" is the row's elapsed minutes; a row that bundles parallel jobs counts once, so it is a
  lower bound on node-hours for those rows. The DECISIONS.md values are the authors' own totals and are shown alongside.
- Transfer time is not compute: the 39.3 min laptop-to-cluster upload of the Tamil IndicConformer weights is excluded.
- CPU-only runs are reported separately from GPU hours throughout. They are not converted to GPU-hours.
- Added from the cluster scheduler's records on 2026-12-01 (these runs are not in `logs/runs.csv`). Pronunciation: three jobs
  on 2026-11-30 that timed the Tamil P6 scorer on GPU against CPU (cluster jobs 223314, 223376 and 223434; one
  A100-SXM4-80GB and 8 CPUs each; 6 min 48 s + 2 min 59 s + 13 min 8 s = 22.9 min = 0.38 GPU-hours; none failed).
  Final-system check: one CPU-only job on 2026-12-01 (cluster job 227892; 8 CPUs, no GPU; 11 min 15 s) that scored the
  12-clip `scoring/dev_manifest.csv` twice with `scoring.run_part4` and ran the output check, `pronunciation.freeze --check`
  and the IndicConformer GOP and WavLM-SV baselines. A second CPU-only job the same day (cluster job 228001; 16 CPUs, no
  GPU; 51 min 34 s) ran `scoring.make_part4_outputs` on all 300 clips of `PART_FOUR_DATASET` (the system and the three
  baselines; the reference outputs in `scoring/validation/`). Two more CPU-only jobs that day: cluster job 229364 (4 CPUs,
  1 min 18 s) wrote and checked `pronunciation/freeze.txt`, and cluster job 229849 (16 CPUs, 8 min 27 s) ran
  `jobs/run_outputs.sh` (as a batch job) on the 12-clip `scoring/dev_manifest.csv` (scores equal to `scoring/validation/`).

**Not included (the user must add them).**

- Teammates' runs outside this log (Part 1 to 3 work, including the Part 2 voice-cloning and listener-pack runs done
  on the cluster by others). The log only holds this workspace's runs.
- Four redundant held GPU jobs (T1) that were left in place: DECISIONS.md says they were not deleted but gives no hours.
- Runs after the last log row (2026-11-29) other than the seven added from the scheduler above, and any other run not written to
  `logs/runs.csv`. The scheduler keeps 24 hours of job history; on 2026-12-01 it showed no other Part 4 job for the account that
  ran the seven above.
- SER2 to SER5 cluster node-hours are inside the log row times above but are not quoted in DECISIONS.md.
- Part 4 final-verification runs in the final worktree (for example `pronunciation/validation`: the full-manifest
  Option C run recorded 1,931 s in `optionC_partfour_scores.run_info.json`) are not in `logs/runs.csv`.

## 2. Audio used

Source: `data_manifest.csv` in the final worktree (77 rows), column `hours_used`. Nothing is recomputed from audio. Row
numbers are file line numbers (the header is line 1).

| Purpose | Source (line) | Hours used |
|---|---|---|
| **Listener-rated naturalness data** | Blizzard 2015 Hindi (15) | 0.869 |
| | Blizzard 2015 Tamil (16) | 0.937 |
| | MANGO naturalness (17; 1,100 clips) | 2.545 |
| | SpeechArenaBench, Hindi + Tamil local shards (20) | 8.953 |
| | SOMOS (19) | not measured (118-clip pilot only) |
| | **Subtotal** | **13.304** |
| **Native speech pool** (upper bound) | IndicVoices-R Hindi (5) | 1.840 |
| | IndicVoices-R Tamil (6) | 1.911 |
| | Kathbath Hindi (7) | 1.664 |
| | Kathbath Tamil (8) | 1.019 |
| | LAHAJA (9) | 3.290 |
| | OpenSLR SLR127 Tamil (10; line 11 repeats the same 0.680 h and is not added again) | 0.680 |
| | Vaani Hindi (13) | 17.361 |
| | FLEURS (2; pronunciation dev and test, 1,292 clips) | not measured |
| | **Subtotal** | **27.765** |
| **Emotion speech (Part 2)** | CREMA-D (21) | 4.380 |
| | EmoTa (22) | 0.265 |
| | Rasa samples (23, 24) | 0.352 + 0.217 |
| | RAVDESS (25) | 0.882 |
| | **Subtotal, real emotion speech** | **6.096** |
| | Cascade clone bench, synthetic (37) | 0.765 |
| | Vaani Bhojpuri / Tamil, Svarah, Tamil probe clips, team listener pack (12, 14, 26, 27, 38) | not measured (cluster only) |
| **Test inputs** | Team Part 4 test set, `own_spk` (41) | 0.939 |
| | Rows 39 (0.791 h, 214 TTS clips) and 40 (0.148 h, 36 human clips) | inside row 41, not added |

Cautions, all from the manifest itself.

- The native pool total is an **upper bound**. Kathbath and LAHAJA rows say "upper bound: all fetched clips; per-experiment
  subsets not recorded per clip", and Vaani Hindi is all 10,977 locally fetched clips. The Kathbath pronunciation pools
  (word-ID pools 4.696 h Hindi and 4.848 h Tamil; scoring clips 0.475 and 0.542 h) overlap the rows above and are not
  added.
- MANGO speaker-similarity clips (line 18, 1.829 h) are part of the same MANGO audio and are not added.
- Rows with no measured hours (listed above) mean the true total is higher than the subtotals.
- Model-weight rows (lines 42 to 76) have no audio hours.

## 3. Pareto data

Size is the parameter count read without loading weights: safetensors headers (summed tensor shapes), ONNX
initializer shapes (counts include BatchNorm statistics, so they slightly exceed trainable parameters), or tensor
shapes of `.pt`/`.bin` checkpoints opened with the meta device (no tensor data read). The model sources are the local
Hugging Face and torch caches; for UTMOS22 the checkpoint is in the torch hub cache. Ensemble size is the sum of
members. Compute is CPU seconds per 10 s clip measured on the laptop with one protocol (section 3.4: median of 10 or 20 clips, 4 threads, model loading excluded); a value from an older repo note is quoted only where nothing was measured. All
quality values are held-out TEST values from the cited file. Full per-row sources are in `pareto_data.csv`.

### 3.1 Naturalness (quality: GEN)

| Method | GEN | Params (M) | Seconds per clip | Source |
|---|---|---|---|---|
| UTMOS22 | 0.4123 | 102.8 | 1.13 | `results/exp_e52_test.csv` row 90 |
| e31_raw (deployed default) | 0.7088 | 101.3 (first 7 of 24 MMS-300m layers) | 1.18 (the older 2.6 in `PART4_TECHNICAL_REPORT.md` section 6 is not used) | same file row 42; time: section 3.4 |
| E52 (adopted upgrade) | 0.7207 | at least 307.9 (e31_raw + UTMOS22 + Audiobox Aesthetics; UTMOSv2 size not recorded) | 28.5 (sum of medians: 4.32 for the parts + 24.21 for UTMOSv2 five folds, see 3.4; head arithmetic not timed) | same file row 186 |
| UTMOSv2 | 0.3818 | not recorded | 24.2 (five folds, laptop, 3.4; the older 18 s was an A100 node with 5 repetitions, `results/exp_e41_summary.md`) | same file row 138 |
| E50 (not adopted) | 0.7082 | not recorded | not measured | `results/exp_e50_test.csv` |
| E53 | 0.7143 | not recorded | not measured | `results/exp_e53_test.csv` |
| E54 | 0.7108 | not recorded | not measured | `results/exp_e54_test.csv` |
| e10b_anc0 (previous default) | 0.6765 | 101.3 | not measured | `results/naturalness_scoreboard.csv` |
| e9final (earlier default) | 0.5426 | 418.2 (full MMS-300m 315.4 + UTMOS22 102.8) | not measured | same scoreboard |

Other held-out metrics for the four models in `results/exp_e52_test.csv` (rows in the file): SpeechArena Hindi pairs
0.574 (e31_raw), 0.667 (UTMOS22), 0.574 (UTMOSv2), 0.628 (E52); SpeechArena Tamil 0.642, 0.417, 0.417, 0.617; real
versus TTS mean 0.911, 0.154, 0.155, 0.918. The E52 GEN confidence interval recorded in `DECISIONS.md` is
[0.680, 0.758], so its +0.012 over e31_raw is not distinguishable from noise. E53 and E54 carry `adopt: true` in their
verdict files, but E52 is the version documented as adopted.

![Naturalness quality against size](figures/naturalness_pareto_size.png)

![Naturalness quality against CPU time](figures/naturalness_pareto_compute.png)

Left out of the size plot (no size): UTMOSv2, E50, E53, E54. Left out of the compute plot (no laptop time): E50, E53, E54 (components
not identified), e10b_anc0 and e9final (not timed; e10b_anc0 has the same encoder path as e31_raw).

Reading. On size, the frontier is e31_raw (101 M parameters, GEN 0.709) and E52 (at least 308 M, GEN 0.721): E52 buys
+0.012 GEN, within its interval, for about three times the model. UTMOS22 has the same size as e31_raw but GEN 0.412;
e10b_anc0 has the same encoder and a lower GEN; e9final is four times larger and much worse; all three are dominated.
E53 (0.714) and E54 (0.711) sit between e31_raw and E52 on quality but have no recorded size, so they cannot be placed.
On compute the frontier is UTMOS22 (1.13 s, GEN 0.412), e31_raw (1.18 s, 0.709) and E52 (28.5 s, 0.721). UTMOS22 is
formally on the frontier only because it is 0.05 s faster than e31_raw, which is inside the spread of the runs (10th to 90th
percentile 1.09 to 1.19 s versus 1.14 to 1.23 s); in practice e31_raw gives +0.30 GEN for the same time. E52 costs
about 24 times the time of e31_raw (UTMOSv2 five folds 24.2 s, Audiobox 1.9 s) for +0.012 GEN, which is
within the E52 interval. UTMOSv2 alone (24.2 s, GEN 0.382) is below the frontier: slower than e31_raw and worse.

### 3.2 Speaker similarity (quality: cross-recording top-1, 278 queries, 296 speakers, AS-norm)

| Method | Top-1 | EER all | Params (M) | Seconds per clip | Source |
|---|---|---|---|---|---|
| WavLM-Base-Plus-SV | 0.4281 | 0.0636 | 101.1 | 2.41 | `results/speaker_similarity_s3_wespeaker.csv` row 5 |
| UniSpeech-SAT-Base-Plus-SV | 0.3957 | 0.0731 | 101.1 | 2.14 | same, row 7 |
| ECAPA-TDNN | 0.8345 | 0.0239 | 20.8 | 0.62 | same, row 3 |
| CAM++ | 0.8525 | 0.0189 | 7.2 | 0.18 (CAM++ with AS-norm; the older 0.75 had no clip length) | same, row 9 |
| ResNet34 | 0.8381 | 0.0211 | 6.6 | 0.44 | same, row 11 |
| CAM++ + ECAPA (deployed) | 0.8561 | 0.0194 | 28.0 | 0.81 (older 1.7 not used) | same, row 12 |
| ECAPA + ReDimNet2-B6 (not adopted) | 0.8525 | 0.0167 | 33.3 | not measured (ReDimNet2 alone: 1.73 s per 8.1 s clip, `results/exp_s6_summary.md`) | `results/exp_s6_test.csv` |
| ResNet293, DEV only | 0.773 (DEV) | 0.0153 (DEV) | 28.6 | about 9 (clip length not stated, `DECISIONS.md` S3) | `results/exp_s7_summary.md` DEV table |
| WavLM-Large + ECAPA SV, DEV only | 0.8106 (DEV) | 0.0141 (DEV) | not recorded (weights not in the local cache) | not measured on the laptop (0.33 to 0.46 s on 32 cluster threads) | `results/exp_s7_dev.csv` row 3 |

The last two rows were run on DEV only (S7), so they are listed but not plotted. ResNet293 and WavLM-Large were never
run alone on TEST. Top-1 differences among the top four rows are far inside the confidence intervals recorded in S7
(deployed pair 0.856, interval 0.761 to 0.933).

![Speaker similarity quality against size](figures/speaker_similarity_pareto_size.png)

![Speaker similarity quality against CPU time](figures/speaker_similarity_pareto_compute.png)

Each time is the scoring of one 10 s clip against one 10 s reference (two forward passes, AS-norm for the CAM++ rows).
Left out of the compute plot: ECAPA + ReDimNet2-B6 (not timed) and the two DEV-only rows.

Reading. On size the frontier is ResNet34 (6.6 M, 0.838), CAM++ (7.2 M, 0.853) and CAM++ + ECAPA (28.0 M, 0.856). The
fourth encoder family, ECAPA alone, is dominated by CAM++ (3 times smaller and better), as is ECAPA + ReDimNet2-B6
(larger, not better top-1); WavLM-SV and UniSpeech-SV are 14 times the size of CAM++ with half its top-1. The step from
CAM++ to the deployed pair is +0.004 top-1 for about four times the parameters, which is not significant; the pair was
chosen for lower EER and robustness on never-seen corpora (`PROGRESS_SUMMARY.md` section 2). On time the frontier is CAM++ (0.18 s, 0.853) and CAM++ + ECAPA (0.81 s, 0.856): ResNet34 (0.44 s) and ECAPA
(0.62 s) are dominated, and WavLM-SV and UniSpeech-SV take 2.1 to 2.4 s (12 to 14 times CAM++) for half the top-1.
The deployed pair costs 4.6 times CAM++ for +0.004 top-1, the same not-significant step as on size.

### 3.3 Pronunciation (quality: one-error AUC on Kathbath TEST, 210 clips per language)

Final routing: Hindi Option C (IndicConformer alone), Tamil P6 clip score with Tamil word ID from the `mms_tam` rule
(`pronunciation/SUMMARY.md`). Word-ID accuracy is shown beside each row; it is not the plotted quality.

Hindi.

| Method | One-error AUC | Word ID | Params (M) | Seconds per 10 s of audio | Source |
|---|---|---|---|---|---|
| xnpx IPA phoneme CTC, old clip score (the earlier current scorer) | 0.7379 | 0.8953 | 315.5 | 2.89 | `pronunciation/appendixA/results/p6_appendixA_ci.csv` rows 2, 11 |
| xnpx with P6 clip score, no IndicConformer | 0.922 | not recorded | 315.5 | not measured | `pronunciation_p6/METHOD.md` section 3 |
| IndicConformer-600m alone, Option C (deployed Hindi) | 0.9818 | 0.9396 | 613.5 (encoder + shared CTC head) | 0.77 (older 0.5 not used) | same csv rows 4, 13; time: section 3.4 |
| P6 ensemble (xnpx + IndicConformer) | 0.9623 | 0.9219 | 929.0 | not measured (the Hindi ensemble code is not in this tree) | same csv rows 3, 12 |

Tamil.

| Method | One-error AUC | Word ID | Params (M) | Seconds per 10 s of audio | Source |
|---|---|---|---|---|---|
| MMS-1b-all Tamil, old clip score (the earlier current scorer) | 0.6656 | 0.8406 | 964.8 | 7.14 (older 1.7 not used) | csv rows 29, 38; time: section 3.4 |
| MMS-1b-all alone with P6 clip score | 0.871 | not recorded | 964.8 | 7.28 | `pronunciation_p6/METHOD.md` section 4 ablation |
| w2v-BERT Tamil alone with P6 clip score | 0.884 | not recorded | 605.7 | 5.14 | `pronunciation_p6/METHOD.md` section 4; `results/p6_choice_ta_noconf.json` |
| IndicConformer-600m alone, Option C Tamil | 0.8679 | 0.8406 (the `mms_tam` rule) | 613.5 | 0.76 (the P6 member: forward pass + rival table) | csv rows 31, 40 |
| P6 ensemble (MMS-1b-all + w2v-BERT + IndicConformer) | 0.9283 | 0.8319 | 2,184.1 | 13.17 (sum of the three members; 10th to 90th percentile 12.5 to 26.0) | csv rows 30, 39 |

An unrelated figure also appears in `PART4_TECHNICAL_REPORT.md` section 6: 14.5 s per 10 s clip for an earlier
all-MMS-1b-all scorer; it is a different configuration and is not used here. The P6 method note says only that P6 adds
"about one extra forward pass per clip"; the measured Tamil ensemble is the sum of its three forward passes.

![Pronunciation quality against size](figures/pronunciation_pareto_size.png)

![Pronunciation quality against CPU time](figures/pronunciation_pareto_compute.png)

Left out of the compute plots: Hindi xnpx with the P6 clip score and the Hindi P6 ensemble (not timed: the old xnpx scorer
uses the same forward pass, 2.9 s, but its P6 scoring was not run here).

Reading. Hindi, size frontier: xnpx with the P6 clip score (315 M, 0.922) and IndicConformer alone (614 M, 0.982; the single-worst-sound score, not the shipped mean-GOP score).
The P6 ensemble (929 M, 0.962) is larger and worse than IndicConformer alone, and the old xnpx scorer is dominated by
the same model with the new clip score. Tamil, size frontier: w2v-BERT alone with the P6 clip score (606 M, 0.884) and
the three-model P6 ensemble (2,184 M, 0.928). Dominated: the old MMS scorer (965 M, 0.666), MMS alone with the new clip
score (0.871), and IndicConformer Option C (0.868, about the same size as w2v-BERT and lower). The ensemble costs
3.6 times the smallest frontier point for +0.044 AUC. Caveats: the `w2v-BERT alone` row is a DEV-chosen configuration
and the intervals in `p6_appendixA_ci.csv` (for example 0.904 to 0.952 for the Tamil ensemble) are wide enough that
the two Tamil frontier points are separated by about 0.04 only. The routing in `pronunciation/SUMMARY.md` was chosen per
language from these same Kathbath TEST results, so the TEST ordering is not fully independent.

Compute readings. Hindi: IndicConformer alone (0.77 s, 0.982 with the single-worst-sound score) is the only timed point that is both fast and good; the old xnpx
scorer takes 3.8 times as long for 0.738, so it is dominated; the two Hindi rows that would sit between them are untimed.
Tamil, frontier: IndicConformer Option C (0.76 s, 0.868), w2v-BERT with the P6 clip score (5.14 s, 0.884) and the P6 ensemble
(13.2 s, 0.928). MMS-1b-all, with either clip score (7.1 to 7.3 s), is dominated by w2v-BERT, which is faster and at least as good.
The ensemble takes 2.6 times the time of w2v-BERT for +0.044 AUC, and 17 times the time of IndicConformer alone for +0.060.
MMS-1b-all (7.3 s) and w2v-BERT (5.1 s) account for 94 % of the ensemble's time.

### 3.4 Timing protocol and measured times

The protocol was fixed before the runs and is written in the docstring of `docs/figures/time_models.py`; raw per-clip
seconds are in `docs/figures/timing_results.csv` (model, language, clip, seconds, run id), load time, peak RAM and the state
of the machine during each run in `docs/figures/timing_load.csv`, the statistics in `docs/figures/timing_summary.csv`, and
the clip list (source recordings, lengths) in `docs/figures/timing_clip_set.csv`.

- Hardware: Qualcomm Snapdragon X Plus (X1P42100, Oryon, ARM64), 8 logical cores (8 physical), 15.6 GB RAM, Windows 11,
  Python 3.14, PyTorch 2.14 CPU (the Audiobox part ran in a separate environment, PyTorch 2.11 CPU). CPU only, no GPU.
- Threads: 4 for every model (OMP and MKL threads, `torch.set_num_threads(4)`, and the 4 intra-op threads the ONNX
  sessions already use), batch size 1.
- Clips: per language, 10 timed clips of 9.5 to 10.5 s (median 10.26 s) plus one warm-up clip (not counted) and one
  reference clip; each clip joins two whole public Kathbath recordings (0.1 s of silence between them) and its text is the two
  texts joined. Naturalness and speaker similarity use both languages (20 timed clips), pronunciation the language of the
  model (10 timed clips). No private recording is used.
- What is timed: the scorer's own function on a decoded 16 kHz waveform (pronunciation: the call that reads the file, runs
  the network and scores, plus the decision between the text and one rival text, as the CLI does for a minimal-pair clip).
  Speaker similarity is one clip against one 10 s reference, both embedded afresh (two forward passes); the CAM++ and
  CAM++ + ECAPA rows are the CLI's own pair function with AS-norm. Model loading is reported separately. Statistics: median
  and 10th/90th percentile of the per-clip seconds (each clip timed once).
- Machine state: before each batch the script waited for total CPU use below 30 % (at most 2 minutes), and recorded the
  CPU share used by other processes during the batch (2.5 to 24 % for the runs used, in `timing_load.csv`). Other agents' jobs
  kept the laptop busy for hours, so the thresholds were relaxed during the work (first 12 %/10 %, then 30 %/25 %); the first
  UTMOS22 run (47 % foreign CPU) was discarded and repeated (run r2, 11 %). The e52_dsp run had 24 % foreign CPU (just under
  the 25 % limit). The medians come from runs under these loads and are not from an idle machine. Windows has no load average.
- These times are not comparable with the older numbers quoted in the repo (for example 2.6 s for e31_raw, 1.7 s for CAM++ +
  ECAPA, 0.5 s for IndicConformer on Hindi, 1.7 s for MMS-1b-all on Tamil): their hardware, thread count and what was timed
  are not all stated. They differ in both directions (e31_raw and the CAM++ pair are faster here; IndicConformer and MMS are
  slower), so no correction factor is applied; only the new values are used in the tables and plots.

| Model (what was timed) | Median s per ~10 s clip | 10th to 90th percentile | Load s | Peak RAM MB |
|---|---|---|---|---|
| UTMOS22 | 1.13 | 1.09 to 1.19 | 2.2 | 1,187 |
| e31_raw | 1.18 | 1.14 to 1.23 | 19.5 | 1,299 |
| E52 part: signal statistics | 0.009 | 0.008 to 0.018 | 0.0 | 345 |
| E52 part: DSP vector | 0.071 | 0.066 to 0.073 | 0.0 | 476 |
| E52 part: Audiobox Aesthetics (separate environment) | 1.93 | 1.01 to 1.98 | 2.3 | 1,334 |
| E52, sum of the parts above plus e31_raw and UTMOS22 (without UTMOSv2) | 4.32 | 3.34 to 4.43 | not summed | not summed |
| UTMOSv2, five folds of fusion_stage3 (separate environment, as E52 uses it) | 24.21 (Hindi 19.4, Tamil 25.2) | 16.3 to 30.8 | 23.2 | 4,524 |
| E52 total, 4.32 + 24.21 (sum of medians) | 28.54 | 19.7 to 35.2 (sums of the parts' percentiles) | not summed | not summed |
| WavLM-SV (pair) | 2.41 | 2.35 to 2.48 | 6.4 | 1,237 |
| UniSpeech-SV (pair) | 2.14 | 2.09 to 3.68 | 6.2 | 1,222 |
| ECAPA alone (pair) | 0.62 | 0.56 to 0.65 | 0.7 | 668 |
| CAM++ alone, AS-norm (pair) | 0.18 | 0.16 to 0.19 | 1.9 | 505 |
| ResNet34 (pair) | 0.44 | 0.44 to 0.45 | 0.5 | 502 |
| CAM++ + ECAPA, deployed (pair) | 0.81 | 0.78 to 0.85 | 2.3 | 808 |
| xnpx IPA phonemes, Hindi (score + decision) | 2.89 | 2.71 to 2.96 | 10.2 | 2,112 |
| IndicConformer, Hindi (Option C) | 0.77 | 0.72 to 0.78 | 9.6 | 2,819 |
| MMS-1b-all, Tamil letters (Option C scorer) | 7.14 | 6.87 to 9.00 | 11.7 | 4,606 |
| P6 member MMS-1b-all (forward + rival table + decision) | 7.28 | 6.88 to 10.86 | 13.0 | 4,606 (process peak) |
| P6 member w2v-BERT Tamil | 5.14 | 4.81 to 8.82 | 2.9 | process peak |
| P6 member IndicConformer, Tamil head | 0.76 | 0.73 to 0.79 | 9.4 | process peak |
| P6 ensemble arithmetic | 0.001 | 0.001 | not applicable | not applicable |
| P6 Tamil ensemble, sum per clip | 13.17 | 12.5 to 26.0 | about 25 (sum of the three) | 4,606 (the models are loaded one at a time) |

Notes. The Audiobox values split into two groups (about 1.0 s and about 2.0 s per clip) that follow the two languages
only partly; the cause was not investigated. Peak RAM is the peak working set of the process after its timed batch; the three
P6 members share one process, so only the first row is theirs. The E52 total still leaves out the head arithmetic (not timed, negligible by construction). UTMOSv2 ran with 15.9 % foreign CPU (run r1) and Tamil clips were slower than Hindi ones, cause not investigated.

## 4. Honest gaps

Still missing after the timing runs of section 3.4:

- Laptop seconds per clip for: the E52 head arithmetic (not timed; negligible by construction, but not measured);
  E50, E53, E54 (components not identified); e10b_anc0 and e9final (not requested; e10b_anc0 shares the e31_raw encoder
  path); ECAPA + ReDimNet2-B6, ResNet293, WavLM-Large + ECAPA SV (not requested; the last two are DEV-only);
  the Hindi P6 ensemble and xnpx with the P6 clip score (the Hindi P6 code is not in this tree, so the ensemble could not be
  run here; the xnpx forward pass alone is the 2.9 s measured).
- Each clip was timed once, so there are no repeated runs of the same clip; the spread reported is across clips. Hardware
  is one laptop under a shared load (section 3.4), and the older repo timings are on unstated or different conditions.
- Parameter counts for UTMOSv2, E50, E53 and E54 components, and WavLM-Large + ECAPA SV.
- The E52 size is a lower bound (UTMOSv2 excluded). ONNX counts include normalisation statistics. The CAM++ ONNX count
  (7.24 M) agrees with the "about 7 M" in the repo report.
- Clip length of the ResNet293 9 s figure (DEV-only row) is not stated; it is not plotted.
- DEV-only rows (ResNet293, WavLM-Large SV) cannot be placed on the TEST frontier.
- Audio hours with no measured value: FLEURS, SOMOS, Vaani Bhojpuri and Tamil, Svarah, the Tamil probe clips and the
  team listener pack. Native-pool hours are an upper bound.
- GPU totals exclude teammates' runs and the four redundant held T1 GPU jobs. No GPU type other than A100-80GB is
  recorded; if teammates used other hardware, its type and hours must be added by them.

## 5. Files

- `docs/compute_and_pareto.md` (this page)
- `docs/figures/pareto_data.csv` (criterion, method, quality, quality_metric, params, seconds_per_clip, sources, plus
  group, clip_basis, notes, and the new seconds_p10, seconds_p90, load_s)
- `docs/figures/time_models.py` (timing protocol and script), `docs/figures/timing_results.csv`, `timing_load.csv`,
  `timing_summary.csv`, `timing_clip_set.csv`
- `docs/figures/make_pareto_figures.py`
- `docs/figures/{naturalness,speaker_similarity,pronunciation}_pareto_{size,compute}.{png,pdf}`
