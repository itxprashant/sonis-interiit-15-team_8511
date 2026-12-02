# Reader research inputs

`python -m dataset_generation.data.retrieval_research.build --source GEMMA_V1 --out VERSION_DIR`

Re-extract numeric spans from the original tagged corpus. Preserve reply IDs, raw source, language, mask, offsets and original split. Exclude every source not explicitly audited in `build.SOURCES`, including Claude synthetic rows, CuCom (synthetic teacher unspecified), COMI and other sources pending lineage verification. No regex reading or corrected bank answer enters the output.

The parser is used solely to stratify family holdouts; this is declared structural supervision, not a teacher of spoken forms. The holdout removes a family and its writing aliases across **both** pairs. Parent text and literal-span collisions are excluded, and each cell is sampled round-robin across families. `manifest.json` freezes hashes and counts; a version cannot be overwritten.

These are independent held-out inputs for the new reader, not untouched inputs for the legacy tagger. The legacy tagger was trained on this corpus, including 30,409 explicitly Claude-generated rows. Train the new selector from the public MuRIL base, not that encoder's task-trained weights. A submission-ready full pipeline will need an independently documented eligible tagger checkpoint.

`out/` is ignored. Training readings must be produced by a pinned open model with prompt/config hashes and then independently checked; until then the files contain no reading supervision. Held-out answers and predictions must not be used to select the model or grow the bank.

Preparation rejects incomplete prediction files. An explicit empty candidate set stays in the evaluation denominator as a failed generation; it is not a usability exclusion. Judge format validity alone is insufficient: a checkpoint must first pass the constructed value/leading-zero controls, and human agreement remains a separate pending check.

`supervision fact_prompts --inputs JUDGE_REQUESTS --out NEW_VERSION` creates an
explicit `fact_comparison_v2` prompt version: source and per-candidate decoded
facts precede the verdict. Candidate text/order stays unchanged, while every
request hash changes. This adapts evidence-before-verdict calibration from
Wang et al. (2023); old judgments cannot be reused for the new prompts.

Candidate preparation accepts `--embeddings PATH` for the existing E5 semantic
signal alongside character retrieval. Each evidence row records its retrieval
configuration and frozen vector-cache hash. The vectors encode written spans
only, with exact source ID/text checks, never accepted reading targets.

`source_baseline` (`frontend/experiments/retrieval_research/source_baseline.py`) writes a separate joint
regex/source-preserving MONEY comparison into this component's `out/` version.
The input is validation only, source records must exactly match the frozen
incumbent, and system identities are absent from the shuffled judge payload.
These candidate predictions and later proxy decisions are not training targets.
