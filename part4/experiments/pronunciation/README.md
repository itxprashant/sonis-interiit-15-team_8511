# Pronunciation research scripts (Part 4)

> **How this folder relates to the submitted scorer.**
> - These scripts selected and validated **Option C**: IndicConformer, worst checked sound for Hindi; MMS-1b-all letters, worst checked sound for Tamil.
> - In the submitted package, **Hindi runs Option C**. **Tamil runs P6 by default** (`pronunciation/p6_tamil.py`), and Option C Tamil is `--tamil_method optionc`.
> - P6's selection and bootstrap code is in `pronunciation/appendixA/`, not here. P6 was chosen on Kathbath text-error tests and has not been run on the spoken-error set T2 below (see `docs/PART4_FINAL_METHODS.md` §5).
> - The scripts in `pronunciation_phase7_validate/` that call the package now pass `--tamil_method optionc`, so they run the system that produced the stored numbers. Since then the package has also gained input guards (silence, very short or flat audio), which can reject a clip that the 28 Nov runs scored.

These scripts produced every pronunciation number in `PART4_TECHNICAL_REPORT.md` §5.4: the data sets, the one-time scoring of every candidate model, the model choice, the aggregation sweep, the error categories, the speed measurements, and the explanation checks. The frozen scorer itself is `pronunciation/` (see `pronunciation/README.md` and `pronunciation/freeze.txt`).

The scripts are unchanged from the runs that produced the reported numbers, which were last regenerated end to end on 28 Nov 2026. All 8 reproduction checks matched.

## Setup and the full chain

```sh
python3.11 -m venv pronunciation/.venv
pronunciation/.venv/bin/pip install -r pronunciation/requirements.txt -r experiments/pronunciation/requirements-experiments.txt
sh experiments/pronunciation/setup.sh       # links, FLEURS and Kathbath at pinned revisions, output folders
sh experiments/pronunciation/run_all.sh     # everything below, in order (CPU, about 6 h)
```

**Headline result, one command:** `sh experiments/pronunciation/pronunciation_phase7_validate/run_b4.sh`. It runs the frozen package on T2, the 900 MMS-TTS clips with spoken errors, and prints the one-error AUC: Hindi 0.589, Tamil 0.619. T2 must be built first: run the first three steps of `run_all.sh`.

`run_all.sh` needs two things that a download cannot supply:
- `PART_4_DS_full/`, the full Part 4 set from this repository's main branch. It provides the T1 human rows.
- The Part 4 test set `PART_FOUR_DATASET/` at the repo root. It is already in this branch.

## Sets (manifests in each `data/` folder fix the exact items and their order)

| Set | Role | Built by | Manifest |
|---|---|---|---|
| D1 | dev | `pronunciation_data_v2/build.py`: FLEURS validation, errors written into the text (k0 / k1 / k3) | `d1_manifest.csv` |
| D2 | dev | `build.py` texts + `synth.py`: MMS-TTS speaks the correct and erroneous texts | `d2_sentences.csv`, `d2_manifest.csv` |
| D3 | dev | `build.py`: our `PART_FOUR_DATASET` | `d3_manifest.csv` |
| T1 | test | `pronunciation_baseline_unseen/prepare.py` (Hindi) and `pronunciation_phoneme_tamil_v2/prepare.py` (Tamil): FLEURS test + our own speakers, errors written into the text | `manifest.csv`, `manifest_e1e2.csv` |
| T2 | test | `pronunciation_audio_errors/synth.py`: MMS-TTS speaks 150 FLEURS test sentences per language, correct / 1 / 3 errors | `manifest.csv` |
| T4 | test | `build.py` + `synth.py`: synthetic word ID on real minimal pairs | `t4_items.csv`, `t4_manifest.csv` |
| T5 | test | `build.py`: Tamil Kathbath word ID | `t5_clips.csv`, `t5_items.csv` |
| KH | test | `pronunciation_wordid_kathbath/build_items.py`: Hindi Kathbath word ID. Its `items.csv` (15 MB) is rebuilt deterministically and is not stored | `clips.csv` |

**Seeds and order.**
- Set membership is decided by the SHA-256 of the item id.
- Error injection uses `random.Random(0)`, as does the per-word-pair sampling (≤ 20 per pair).
- MMS-TTS noise seed: the first 8 hex digits of the SHA-256 of the sentence id. The correct and erroneous versions of a sentence use the same seed.
- Bootstrap CIs use 1,000 resamples over sentences or speakers, seed 0.
- Scoring is deterministic: `torch.manual_seed(0)`, deterministic algorithms, CPU, batch size 1, manifest order.

## Steps

| Folder | What it does | Output |
|---|---|---|
| `pronunciation_phase2_dump/dump.py` | Each candidate model (IndicConformer, Vakyansh, `xnpx`, MMS-1b) scores every set once and stores the GOP of every checked sound. A self-check against the package's own score runs before anything is written | `results/<model>_<lang>_{rows,sounds,wordid}.csv` |
| `pronunciation_phase3_studies/studies.py` | Model choice by the pre-written dev rule, aggregation sweep (worst sound, worst 5–50%, mean), test-set report, error categories; 8 reproduction checks against earlier runs | `results/summary.txt`, `sweep.csv`, `ear_choice.csv`, `categories.csv` |
| `figure.py`, `posthoc.py` | Sweep figure; post-hoc model comparison at the chosen aggregation | `results/sweep.png`, `posthoc.txt` |
| `pronunciation_phase3e_timing/timing.py` | Compute per 10 s of audio, peak memory, parameters | `results/timing.jsonl` |
| `pronunciation_phase6_explain/explain.py` | Does the top flagged sound land in the mispronounced word (Hit@1 against chance); false flags on clean clips | `results/summary.txt`, `per_clip.csv` |
| `pronunciation_phase9_final_vs_baseline/final_vs_baseline.py` | Final system against the declared IndicConformer baseline on every set, with CIs, plus the controlled comparisons (aggregation alone; for Tamil, model alone). Added after the freeze; it re-reports and chooses nothing | `results/final_vs_baseline.{txt,csv}` |
| `pronunciation_phase9_four_way/` | Post-freeze: frozen system vs earlier system vs both baselines on every set (`transcribe.py` runs the MMS round trip once per clip; `compare.py` builds the table) | `results/four_way.{txt,csv}` |
| `pronunciation_phase9_hindi_t4/` | Post-freeze: why Hindi word ID is weak on TTS audio (by contrast and by what the TTS said; does the margin move?) | `results/summary.txt` |
| `pronunciation_phase7_validate/` | Checks on the frozen package: IndicConformer engine equals the declared baseline (`equiv_ic_p4.py`); old settings reproduce stored outputs (`regress_vs_stored.py`); T2 end to end (`run_b4.sh`) | `results/` |
| `pronunciation_gop_kathbath/`, `pronunciation_wordid_kathbath/` | Earlier Kathbath studies (report §5.2) and the KH word-ID set | |
| `pronunciation_phoneme_tamil_v2/` | Rejected experiment (team-trained Tamil phoneme model). Kept because its `prepare.py` builds the Tamil T1 rows | |
