# Learned retrieval readers and agentic grammars

## Question and hypotheses

Does a trained, evidence-conditioned selector improve the retrieved-example reader from the team's induced-grammar experiments 13–15, especially on unseen writing patterns? Can an agentic grammar builder supply useful candidates at lower inference cost?

The primary comparison is the same candidate set and bank with and without learned selection. A no-evidence trained selector isolates the contribution of retrieved evidence. The secondary comparison builds MEASURE and ORDINAL readers with open models and evaluates them on the same development protocol.

## Inputs and boundaries

- Baseline repository: `756d881`, with MuRIL rank-16 LoRA training in `spelling_ranker/`.
- Server source: `rime:/home/ubuntu/member_b/interiit/induced_grammar/exp13_retrieval_prompt`, `exp14_clean_bank`, `exp15_real_bank`; `agentic_renderer/`. Source snapshots and SHA-256 inventories go in ignored campaign outputs; selected adaptations record their provenance.
- The audited exp15 `data2` bank and Claude judgments are historical evidence only, never new training/retrieval supervision. Raw inputs must have independently checked provenance; `claude_synth`, evaluation inputs and unknown sources are excluded.
- Seed 4. Both hi-en and ta-en, with reading languages hi, ta and en. No changes to the 14 tagger classes.
- Tune on validation only. Historical tests already inspected by the team cannot establish fresh generalization. Globally withhold writing/meaning families across both pairs and the retrieval bank.
- GPU accounting: the user explicitly removed the initial 24 A100-hour ceiling on 2026-11-18. Continue measuring failed/smoke/completed usage and outstanding requested walltime. No paid model APIs. Cluster writes stay under the user-approved campaign directory.

## Criterion

Measure candidate coverage before training. Promote only when learned selection beats its matched untrained control with a positive paired-bootstrap 95% interval, neither pair loses more than one percentage point of end-to-end fact accuracy against the incumbent, and invariant/regression checks pass. Report regex agreement separately from accepted-reading correctness. ASR and model judges are proxies; human naturalness claims await native-listener review.

An evidence-specific contribution additionally requires beating the matched
trained no-evidence control; test-time removal alone only measures dependence.
Learned selection must also beat the first mechanically non-rejected candidate;
matching that inexpensive guard is not evidence that training added value.
Validation intervals after checkpoint selection are descriptive. Confirm a
selected configuration on the frozen held-out inputs before a generalization
claim. `reader_cycle --embeddings PATH` can reuse the pinned source-only cache
without changing the retrieval configuration or admitting label inputs.

## Reproduction and state

Run modules from the repository root. Campaign commands and model/data manifests are recorded with the run that used them. Live state is `outputs/retrieval_research/campaign.json`; the human handoff is `docs/research/editor/part3_research_resume.md`. Each run has its own immutable code snapshot, manifest, logs and output directory. Inspect and reconcile owned jobs before resubmitting after an interruption.

Read `docs/research/editor/retrieval_research.md` for the literature and experiment decisions. Append every run, including failures, to `docs/LOGBOOK.md`.

Code uploads use rsync content checks, followed by an independent remote archive
SHA before extraction/submission. This is necessary when a cluster-side seed
archive has the same size and timestamp as changed local bytes. On the allocated
node, `run_job` verifies that archive against the manifest and checks every
extracted tracked source file before executing the experiment. Verification
fields are recorded in `execution.json`; mismatches stop before model work.

## Implemented drivers

- `source_baseline`: a CPU experiment for source-preserving MONEY readings. After inspecting validation failures (invented rupees in native-written dollar amounts and rounded decimals), test exact number expansion while copying existing Hindi/Tamil words. It abstains on unsupported symbols, signs, abbreviations and malformed grouping, with a separately reported regex fallback. This reuses the existing number primitives; it neither induces number words nor provides training targets. `--inputs VALIDATION --baseline FROZEN_UNLABELED_DECISIONS --out OUTPUT --data-dir DATA_VERSION` verifies identical source records and prepares joint blinded factual requests. The exploratory CLI refuses other splits and existing output directories. Joint proxy judgments against the frozen regex predictions and later held-out confirmation are required before an improvement claim. The runtime README states the conservative bounds and abstentions.
- `campaign`: budget reservations, immutable committed code archives, owned-job polling/pulling, and moving a confirmed queued job without a duplicate submission. `submit NEW_RUN ... --resume-of FAILED_RUN` resumes only a confirmed stopped, unsuccessful job, using its original code archive, model paths, command and outputs. It reserves a new allocation and preserves both execution records; running/successful sources are rejected.
- `llm`: offline Gemma/Qwen greedy or beam inference; input, prompt, code, tokenizer and full weight hashes; resumable JSONL; bounded batch reduction on OOM.
- `judge`: fresh constructed controls followed by bulk inference in the same standard allocation only if calibration passes. Control and supervision files stay separate, and the model/runtime hashes must match across phases. Supports staged Qwen or Mistral-derived Sarvam checkpoints; successful calibration remains a proxy-quality filter.
- `dataset_generation.data.retrieval_research.supervision`: teacher checking, eligible bank construction, evidence prompts, blinded independent multi-answer judgments. Usability exclusions are reported, not silently counted as correct.
- `train`: public-MuRIL rank-16 LoRA, candidate pooling, LM prior and abstention; listwise multi-positive loss; matched `--no-evidence` control; seed 4; resumable state and validation-selected checkpoint.
- `agentic`: MEASURE/ORDINAL writer -> independent critique -> bounded revision. Adapts the server harness's evidence/feedback protocol to literal declarative templates and self-hosted models. Trusted number primitives are reused explicitly; this is not a blind reconstruction of number grammars. Missing or contradictory rules abstain. Cap the pilot at two writer rounds.
- `agentic_cycle`: executes those two rounds in one allocation, with at most 240 checked training probes for revision. It freezes both rule sets before jointly judging their validation readings and the existing regex predictions. Uncovered spans remain abstentions; no validation judgment enters the writer. Compare each rule set and the grammar-with-regex-fallback against regex on the same usable decisions, with reply-clustered intervals and requested-case denominators. This tests coverage, factual correctness and the value of revision; it is not a human naturalness evaluation.
- Compiler ablation: `agentic compile --admission rule` checks each complete proposed rule separately under the existing schema, eligible-citation and cited-source-match requirements. Invalid JSON, an oversized response or a mismatched request still rejects the whole cell; rejected rules are recorded individually. `compiler_probe` freezes the union of accepted rules from the **original two writer responses** before preparing the full MEASURE/ORDINAL validation cohort against regex. Conflicting readings still abstain. This isolates compiler granularity without another writer call or a changed feedback loop. Motivation is the training-only audit (round-1 coverage 13/240 vs 42/240 when independently valid rules survive). Criterion: fresh calibrated joint judgments, complete denominators, no numeric mutation failure, and a positive paired reply-level interval for the fallback system. No held-out inputs or automatic promotion.
- `eval.experiments.retrieval_research.report`: matched candidate decisions, reply-clustered paired intervals and per-language/family slices. Candidate zero in a beam set is called `top_candidate`, not a separately measured greedy decode.
- `predict`: immutable validation checkpoint freeze, base-weight verification and inference. `predict --unlabeled` accepts complete candidate cohorts before judgment, creates no training targets and writes no accuracy score. It rejects files containing `acceptable` labels; the default scored mode requires them. Empty candidate sets retain the NONE decision. Evidence removal/shuffling probes are restricted to validation. Check numerical parity with the earlier frozen compatibility predictions before using this path for confirmation.
- `compose`: complete-cohort validation comparison after the full reader run. Prepare unjudged predictions for both frozen selectors on all 600 spans, then combine them with regex, the source-preserving regex fallback and the guarded first beam. Also test a fixed router: use the source-preserving MONEY reading when supported; otherwise call the reader only for MONEY/RANGE and retain regex for other tags or reader abstentions. The class choice comes from the earlier incumbent error analysis, before full-selector results. Test guarded, evidence and no-evidence versions under identical routing. All eight policies are judged jointly on deduplicated candidates; a lower proposed call fraction is not measured latency. Preserve complete inputs/empty generations, exact model/input freezes and every system's reading mapping. Report selected-validation intervals against regex, the improved source fallback, and matched guarded/no-evidence controls; they remain descriptive until a primary policy is frozen for held-out confirmation.
- `span_baseline`: the existing regex renderer on the same fixed research spans/tags, with exceptions preserved. It measures an incumbent span reader; it does not include fresh tagging or learned transliteration and never supplies reader-training labels.
- `reader_cycle`: executes generation -> calibrated candidate judgments -> coverage -> matched evidence/no-evidence training -> validation comparison within one allocation. Requires an already checked bank and different generator/judge families. Training requires at least two percentage points of validation oracle headroom over the mechanically guarded top candidate, and 100 usable train/30 usable validation decisions. Explicit caps support a compatibility pilot; held-out inputs stay sealed. Stage manifests and failures are preserved.
- `embed` ports the existing multilingual-E5 source-span encoding (query prefix, masked mean, 48 tokens). `reader_cycle --retrieval hybrid` is the default, fixed before candidate results; `--retrieval character` is the ablation. Frozen vector caches are bound to exact source text and never encode readings or judgment targets. All embedding computation runs on allocated GPUs.
- `llm --spoken-only`: exp14-style token character mask for one-line beam readings. It excludes digits/newlines but makes no semantic correctness guarantee; JSON teacher/judge tasks do not use it.
- `llm` and `judge --fix-mistral-regex`: opt into Transformers' correction for affected Mistral-derived tokenizers (the staged Sarvam-M triggers its warning). The choice is recorded and requires fresh calibration. Tokenizer Jinja templates and merge files are fingerprinted alongside JSON/model files.
- Inference explicitly enables key/value caching: staged Sarvam-M disables it in both saved configurations, making longer responses repeatedly recompute their prompts. The override stays in the run configuration; shared model files are never edited. OOM retries release the failed call before splitting the batch.
- `judge --constraints` evaluates model verdicts after literal rejection checks and preserves raw scores. The unchanged zero-false-accept threshold applies to the declared composite system. Fresh phone controls test missing, added and reordered digits after the development failure; unsupported grouped readings remain unknown. This is a supervision reliability repair, not the claimed learned-selector contribution.
- Before bulk labels across all tags, add the `structures` control suite: explicit date/time, range, ordinal and fraction changes, including zero and multiple answers in both orders. Do not infer reliability on those tags solely from cardinal/phone calibration.

Independent judging uses explicit letter candidate IDs. The first numeric-index
smoke failed format validity on 22/32 requests; no such invalid judgment is a label.
Keep request hashes and never reinterpret an old judgment against a new prompt.

CPU checks do not establish GPU compatibility or quality. Measured runs and exact
commands live in each ignored run manifest; supported runtime is `frontend/retrieval/`.

## Supervision repair and editor follow-up (2026-11-18)

The full selector has finished without a reliable gain: evidence 479/598,
no-evidence 484/598, versus guarded top 479/598. The independent surface diagnostic
failed (79/96 composite). Earlier 92.67% source-MONEY scores remain provisional
v2 model-proxy results; old artifacts remain unchanged. The completed v3
rescoring below supersedes their reliability interpretation.
`supervision fact_prompts --fact-policy fact_comparison_v3` makes hash-distinct
semantic-fact requests, explicitly separating decoration from meaningful syntax.
`judge_controls --suite composite` assembles 540 controls with a separate gate
for each of six suites. `composite_fresh` changes the surface values/IDs for a
subsequent check; the other five suites retain their original values. No suite
enters training or prompt examples. Test the development bundle before bulk use.
The user-directed next architecture is specified in
`frontend/experiments/pronunciation_editor/README.md`; ordinary augmentation and
augmentation plus consistency are separate, matched arms.

V3 development and the later admission with fresh surface values both passed at
537/540 after the existing literal guard, with zero false accepts; three surface
false rejects remain, and the raw model still fails. Complete joint rescoring
gives unchanged source+regex **562/600**, versus regex **542/600**: 20 fixes,
no regressions. This remains selected-validation proxy evidence, not human or
held-out confirmation. `joint_report` checks the preparation prompt
policy against both regenerated bulk requests and calibration requests, and
verifies every stored suite score. No old candidate/label artifact is rewritten.

`campaign budget --unlimited --reason TEXT` stores an explicit user-authorized
change and serializes the uncapped limit as JSON null. Use `--hours N` for an
explicit later numeric limit. Removing a ceiling does not disable duplicate-job,
owned-workspace, snapshot or failed-job accounting checks.
