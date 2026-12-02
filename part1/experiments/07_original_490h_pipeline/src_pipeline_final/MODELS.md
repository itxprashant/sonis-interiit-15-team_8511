# Model assets

The following local assets were copied into `model_final` without changing the
original source files:

- `lid/classifier.joblib` and `lid/clsril23-hf/` from `language_id_pipeline`
- `byt5/byt5_best/` from `post_asr/byt5_train/`
- `byt5/artifacts/` from `src_final/post_asr/`

Two assets are not present in this checkout:

- `asr/indic-transcribe-core/`: the gated
  `bodhan-ai/indic-transcribe-core` checkpoint used on the VM. Place a complete
  local snapshot here, or pass `--asr-model /path/to/snapshot`.
- `bert/indic-sentence-similarity-sbert/`: the
  `l3cube-pune/indic-sentence-similarity-sbert` model used by
  `src_final/post_asr_evaluate_bert.py`. Place a complete local snapshot here,
  or pass `--bert-model /path/to/snapshot`.

Install the Python dependencies from `src_pipeline_final/requirements.txt`.
The repo's `.venv` currently lacks `sentence-transformers`.

`model_final` is gitignored because it contains multi-gigabyte weights; copy
the model directory when deploying this pipeline elsewhere.
