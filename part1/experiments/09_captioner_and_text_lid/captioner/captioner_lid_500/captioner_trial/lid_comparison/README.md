# Captioner vs production Hindi/Bhojpuri LID

Compare Qwen3-Omni BF16 audio judgments with the **src_pipeline_final** whole-clip
CLSRIL-23 + logistic gate's saved predictions, not the lid_2 lexical experiment.

Sampling is uniform, seed 42, 500 successful LID rows from the entire report
before Hindi filtering. Both kept/Bhojpuri and removed/Hindi clips are eligible;
the sample is not forced to be class-balanced. Audio is the identical processed
WAV supplied to LID, verified against the amplitude stage's stored SHA256.
No ASR, transcripts, word lexicons, dataset language claims or LID labels are
included in the captioner's input. Exact prompt: `prompt.txt`.

The captioner reports predominant Hindi/Bhojpuri, or unclear/other/no_speech,
plus a separate mixed-language indicator. Unclear results are never silently
dropped: reports include binary coverage, binary agreement and the complete
cross-tabulation. These are model agreements, not verified language accuracy,
switch timestamps, or Hindi/Bhojpuri word/time percentages.

the cluster deployment root:
`<earlier_run>/captioner_lid_500`.
Python: `<python_env>
Captioner weights: `<models>/qwen3-omni-30b-a3b-captioner`.
No checkpoint copying or re-training of the production LID is needed.

From a deployment root containing `captioner_trial/lid_comparison/`, one cluster
job runs preparation -> captioning -> comparison (the cluster job files are not
included). Captioning resumes from
complete JSONL records, repairs an incomplete trailing line, checks prompt/config
and input identities, and verifies WAV hashes. Invalid generated JSON gets one
retry, then remains an explicit parse-error/unclear record. A shared job lock
prevents duplicate inference.

Artifacts:

- `data/manifest.csv`, `data/config.json`, `data/summary.json`: sampled IDs, source
  audio filenames/paths, LID labels/probabilities, model provenance and hashes.
- `outputs/labels.jsonl`, `outputs/run_config.json`: captioner answers/raw output,
  prompt and deterministic generation settings.
- `outputs/timing.json`: total per-clip inference and invocation timing.
- `outputs/comparison.csv`, `outputs/disagreements.csv`: joined predictions and
  evidence with stable original clip IDs and audio paths.
- `outputs/comparison_summary.json`, `outputs/REPORT.md`: counts and agreement.

Output/model confidence values are not calibrated percentages of the spoken
languages. Changes to inputs, seed, prompt or settings require a new directory.
