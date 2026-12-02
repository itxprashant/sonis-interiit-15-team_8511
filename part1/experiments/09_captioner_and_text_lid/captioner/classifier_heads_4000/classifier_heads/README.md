# First-4000 classifier experiment

Run from a deployment root containing `classifier_heads/`. The first 4,000 rows
are ordered by sorted Vaani Parquet filename, then row within shard. All clips
are used, without transcript or ASR filtering. No source transcripts are read.

The fixed BF16 Captioner provides conversational/read, perceived male/female
voice presentation, and neutral/happy/sad/angry emotion pseudo-labels. The exact
prompt is in `prompt.txt`; raw answers, confidence and evidence are retained.
This does not fine-tune the captioner. Unclear/invalid labels are masked per task.

`train.py` freezes IndicTranscribe and pools its valid encoder frames using mean
and standard deviation (2048 features). It trains independent linear heads with
2, 2 and 4 outputs, train-only standardization, weighted cross-entropy, AdamW,
validation macro-F1 selection and early stopping. Emotion training is skipped
and reported if the training set lacks any required emotion class.

The seeded speaker-disjoint split targets 70/15/15. Groups use source speaker
image hash/ID, with filename identity as fallback. Ratios may differ because
groups are indivisible. Actual assignments and class counts are saved. Validation
and test scores measure agreement with the captioner, not human label accuracy.

On the cluster, from the deployment root, the captioning job runs first and the
head-training job runs after it finishes (the cluster job files are not included).

The environment is `<python_env>
Both model directories are supplied explicitly in the scripts under
`<models>/`. No model weights are copied.

Outputs: `data/manifest.csv`, `labels.jsonl`, `training/split.csv`,
`training/features/`, `training/linear_heads.pt`, `training/metrics.json`,
and per-task validation/test prediction CSVs. Re-run the same scripts to resume
extraction/captioning/features. Head training restarts deterministically from
cached features. Changes to input, prompt or settings require a new directory.
