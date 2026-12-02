# Run the transcript-LID pipeline

Run from the project root:

```bash
.venv/bin/python -m src_pipeline_text_lid.orchestrator \
  --audio-dir /path/to/audio \
  --metadata-csv /path/to/metadata.csv \
  --run-dir /path/to/new_run \
  --asr-model /path/to/indic-transcribe-core \
  --num-clips 2000 --num-beams 10 --asr-workers 2 --top-fraction 0.8
```

Omit `--num-clips` to process all eligible metadata rows. Both transcribed and
untranscribed clips count. Metadata needs `audio_path`, `out_path` or `file`;
relative paths resolve inside `--audio-dir`. `split`/`idx` identify clips. An
optional `reference` or `transcript` is cleaned as before and used only for
scoring. Keep `--run-dir` outside the input audio directory. Repeat the exact
command to resume; changed settings require a new run directory.

For embedded Vaani Parquet audio, prepare the input first:

```bash
.venv/bin/python -m src_pipeline_text_lid.prepare_vaani_parquet \
  --parquet-dir /path/to/Bhojpuri --output-dir /path/to/prepared
```

Use `/path/to/prepared/audio` and `/path/to/prepared/metadata.csv` in the first
command. This preparer intentionally leaves references blank. It does not read
source transcripts.

## Model locations

| Component | Default location under the project root | Override |
|---|---|---|
| ASR | `model_final/asr/indic-transcribe-core/` | `--asr-model` |
| Trained IndicBERT transcript LID | `model_final/text_lid_indicbert/` | `--text-lid-model` |
| ByT5 | `model_final/byt5/byt5_best/` | `--byt5-model` |
| Frozen conventions and cap | `model_final/byt5/artifacts/conv3a.json`, `cap.json` | `--byt5-artifacts` |
| Evaluation sentence BERT | `model_final/bert/indic-sentence-similarity-sbert/` | `--bert-model` |

IndicBERT needs `best.pt`, `config.json`, `artifact.json`, `encoder_config/`,
and `tokenizer/`. This trained model has been exported locally. Its code is
contained in this pipeline; the runtime does not import training code or load
the separate base MLM checkpoint. ASR is not currently installed at its local
default path: supply its actual checkpoint location. Sentence BERT is needed
only when retained clips have usable references; evaluation otherwise skips.
Use `--skip-bert` to compute WER/CER without the optional cosine model.
Install dependencies from this directory's `requirements.txt` in your chosen
environment. All model loading is offline.

## Stages and retention

1. Existing amplitude amplification and amplitude/clipping gates.
2. Existing active-duration gate: same 25 ms frames, 10 ms hop, 35 dB relative
   activity range; require active speech over 2 seconds by default.
3. IndicTranscribe Core, ten beams by default, fixed `bho` language prompt as
   before. Pick the returned candidate maximizing **raw log probability divided
   by scored generated-token count**. Sentence length means ASR tokens,
   including EOS, excluding prompt and padded score positions; it is not words
   or characters. Ties favor the lower original beam rank. This does not claim
   a global optimum outside the returned candidates.
4. IndicBERT reads **raw ASR `hypothesis`**, before any spelling rules or ByT5,
   and never reads references.
   Retain `ceil(0.8 * successful_ASR_clip_count)` clips with lowest P(Hindi).
   `--top-fraction` controls this quota; `--text-lid-batch` defaults to 16.
   Ties use input order, so the quota is met even when probabilities tie. Empty
   texts are marked unclear with neutral ranking priority 0.5. Kept rows retain
   original ASR order. Retention is per clip, not duration, and is measured after
   pre-ASR gates, not against the original dataset size.
5. Existing spelling rules and ByT5 with the saved change cap process only the
   retained clips. `--postprocess-mode odd` uses `asr_input_position_1based` from
   before filtering, so a retained clip's odd/even status does not change.
6. Existing light WER/CER and sentence-BERT evaluation, only for usable references.

The pre-ASR audio-LID gate and its encoder/classifier dependencies are removed.
There is no SNR/denoising stage and no additional ASR-confidence selection gate.
The language quota replaces the original final confidence filter, rather than
applying two successive 80% filters. Retaining uncertain speech does not change
its predicted language to Bhojpuri. Hindi probabilities are uncalibrated; this
experiment is not evidence of improved WER/CER.

Final output: `post_asr/selected.csv`. Corrected retained rows are in
`post_asr/results.csv`; `post_asr/text_lid/selected.csv` is the retained raw ASR
input to correction. All LID predictions and rejections are in
`post_asr/text_lid/`. `asr/results.csv` keeps all beams and
`asr/selected_max_mean_log_probability.csv` keeps the chosen beam per clip.
`pre_asr/selected_input.csv`, amplitude/duration reports, journals and run
configurations preserve provenance and support restarts. Do not reuse an old
pipeline's run directory.

The original `src_pipeline_final` remains unchanged. Optional deployment
scripts target a separate `vaani_transcribed_text_lid` deployment and require
`TEXT_LID_MODELS_READY.json` (the cluster job files are not included).

For the scheduled transcribed-only the cluster experiment, `prepare_transcribed.py`
requires both the source Yes transcription flag and nonempty transcript text.
It reuses the existing raw audio and preserves global source IDs. The prepared
manifest has 15,368 clips (26.60 hours), including 14,249 usable references.
The cluster job (not included) used one GPU, 16 CPUs and 96 GB
RAM for up to 12 hours. It runs a real 32-clip smoke test before the full subset,
with eight ASR workers, ten beams, 80% text-LID retention and odd-position ByT5.
WER/CER runs with `--skip-bert` because the cosine checkpoint is absent.
`summary.json` records stage and total wall times;
ASR worker timing files also record inference time separately from model load.

## Smoke test

```bash
.venv/bin/python -m src_pipeline_text_lid.smoke_test --device cuda
```

This uses the real IndicBERT checkpoint, synthetic WAVs, and stubbed ASR/ByT5
neural inference. It checks amplitude/duration wiring, normalized beam choice,
raw-text-only LID, 80% quota/ties, odd/even postprocessing, checkpoint resumption
and skipped evaluation without references. It does not measure ASR quality or
run the real ASR/ByT5 models.
