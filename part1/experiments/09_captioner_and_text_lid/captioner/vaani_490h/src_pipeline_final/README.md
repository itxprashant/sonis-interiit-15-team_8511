# Run the pipeline

From the repository root:

```bash
python -m pip install -r src_pipeline_final/requirements.txt
python -m src_pipeline_final.orchestrator \
  --audio-dir /path/to/audio \
  --metadata-csv /path/to/metadata.csv \
  --run-dir /path/to/new_run \
  --num-clips 2000 \
  --num-beams 10 \
  --asr-workers 2 \
  --top-fraction 0.8
```

`--num-clips` is optional; it counts both transcribed and untranscribed rows.
Omit it to process all eligible rows.

Post-ASR defaults to `--postprocess-mode odd`: successful ASR rows at 1-based
positions 1, 3, 5, ... receive both spelling rules and ByT5; positions 2, 4, 6,
... retain their exact ASR hypothesis. These are positions in the ordered ASR
output after filtering, not the original dataset idx. Both groups continue to
confidence selection. `postprocess_position_1based` and `postprocess_applied`
record the assignment in output CSVs. For an odd number of clips, the processed
group has one extra clip. Use `--postprocess-mode all` to process every row.

For Vaani Parquet shards containing embedded WAVs, prepare audio and metadata first:

```bash
python -m src_pipeline_final.prepare_vaani_parquet \
  --parquet-dir /path/to/Bhojpuri --output-dir /path/to/prepared
```

Then use `--audio-dir /path/to/prepared/audio` and
`--metadata-csv /path/to/prepared/metadata.csv`. Preparation deliberately leaves
references blank, so WER/CER and BERT evaluation skip automatically. The metadata
preserves original filenames and source shard/row mappings. Add `--num-clips N`
to preparation for a limited run; use a separate preparation directory for it.

Restart an interrupted pipeline with the same arguments and run directory.
Preprocessing, LID, duration filtering and ASR retain completed rows in JSONL
checkpoints and retry errors; final CSVs are written atomically. ByT5 resumes
completed chunks. Do not run two processes against the same run directory or
change settings between retries. Keep input audio and model assets unchanged.

On the cluster (the cluster job files are not included), a calibration job run
from the deployment root containing both `src_pipeline_final/` and `model_final/`
compares 2/4/8 workers. The full job runs after calibration succeeds; it uses the
measured worker count, first validates a 64-clip pipeline run, then processes
the full dataset. The full job can be rerun with the same workspace
if its 96-hour allocation expires.

The multi-GPU ASR comparison job, run from the same deployment root, uses four
GPUs and compares 16 and 32 workers on 128 clips. ASR workers
are assigned round-robin across the scheduler-visible GPUs; each worker sees
only its assigned GPU. Worker counts and manifests must remain fixed when
resuming an existing ASR run directory.

## Note that ensure that all model files are kept in model_final directory - else use the overrides

## Required locations

| Input or model | Default location or argument                        | Required contents                                                                                            |
| -------------- | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| Audio          | `--audio-dir`                                       | Audio files named by the metadata CSV.                                                                       |
| Metadata       | `--metadata-csv`                                    | CSV with `file`, `audio_path`, or `out_path`; `reference`/`transcript` is optional per row.                  |
| Output         | `--run-dir`                                         | New run directory for manifests, audio, transcripts, and scores.                                             |
| LID classifier | `model_final/lid/classifier.joblib`                 | Trained Hindi/Bhojpuri classifier; override with `--lid-checkpoint`.                                         |
| LID encoder    | `model_final/lid/clsril23-hf/`                      | `config.json` and `pytorch_model.bin`; override with `--lid-encoder`.                                        |
| ASR            | `model_final/asr/indic-transcribe-core/`            | Complete IndicTranscribe Core checkpoint, including its model code and weights; override with `--asr-model`. |
| ByT5           | `model_final/byt5/byt5_best/`                       | `config.json` and model weights; override with `--byt5-model`.                                               |
| Post-ASR rules | `model_final/byt5/artifacts/`                       | `conv3a.json` and `cap.json`; override with `--byt5-artifacts`.                                              |
| SBERT          | `model_final/bert/indic-sentence-similarity-sbert/` | Complete sentence model; required when selected clips have usable references. Override with `--bert-model`.  |

The LID and ByT5 assets are present locally. The ASR and SBERT checkpoints
still need to be placed at their default paths or supplied with the listed
arguments.
