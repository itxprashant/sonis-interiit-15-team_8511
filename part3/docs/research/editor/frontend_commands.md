# Editor and retrieval research: frontend notes and commands

Moved verbatim from `docs/components/frontend.md` on 2026-11-28 so the component map holds only the default system. Everything here is opt-in research (`frontend/editor/`, `frontend/retrieval/`, `frontend/experiments/pronunciation_editor/`, `frontend/experiments/retrieval_research/`); the default pipeline does not use it. Index of the studies: [part3_research_agents_notes.md](part3_research_agents_notes.md); evaluation side: [eval_commands.md](eval_commands.md).

## Tamil readers, the numerical editor and role pointers

The [Tamil whole-reply comparison](../../../frontend/experiments/pronunciation_editor/TAMIL_READER_UNION.md)
uses the ordinary MuRIL tagger, IndicXlit, MuRIL spelling reranker and regex
readers. On request, the live pipeline's trace includes each final renderer
item's original character bounds and spoken text.

The opt-in numerical editor learns operation/group selection over rule-generated
edits and executes them with existing readers. The default pipeline is unchanged.
See [what is learned and what changed](pronunciation_editor_architecture.md)
for the before/after architecture, frozen backbone, trained head and current limits.

The [source role mention pilot](../../../frontend/experiments/pronunciation_editor/ROLE_MENTION_POINTER.md)
freezes the trained broad head. Editor research `role_mentions` locates both
literal field names without choosing the active one; `role_mention_pilot`
compares their actual Sarvam states with training-only means, using the same
rank-32 pointer and schedule. The state at the end of the prompt can use clues
after the mentions. If the two role spans cannot be located, the broad head
keeps its scores. The pilot tests compatibility and learning only.
For the [fixed full comparison](../../../frontend/experiments/pronunciation_editor/ROLE_MENTION_FULL.md),
`role_mention_full` checks the pilot audit and its original feature arrays,
then trains two fresh pointers on all 1,152 broad rows, once each.
Research `anchored_candidates` uses the existing rule chunker as a proposal
source for multi-number raw replies, keeping only full-chunk edits; it does
not rank, synthesize or enable a default. See [the measured scope](tamil_natural_anchor_scope.md).
The separate `anchor_boundary_baseline` learns left/right boundaries from raw
words around a supplied anchor, with all exact digits anonymized and whole
training replies excluded from validation. Its outputs are word spans only.

`pronunciation_editor.program_execution_transfer` evaluates all seven frozen
objective arms. It independently audits complete training, recomputes the full
2,160-row actual validation cache and every selected-head logit exactly, then
permits only the pinned exposed numeric/context cohorts. `--validation-only`
rejects exposed-data arguments. Source-only descriptors, the same frozen Sarvam
backbone, fixed controls and the exact executor stay unchanged. CLI paths are
listed in the [experiment protocol](../../../frontend/experiments/pronunciation_editor/README.md#frozen-transfer-of-the-seven-objective-arms).
Separate `execution_transfer_cycle` waits for the existing training controller
to finish its full audit, then may submit only `editor_execution_transfer_01`.
It records measured timing and submission intent, uses a clean pinned worktree
and the shared LOGBOOK lock, and stops after audited collection or failure.

`pronunciation_editor.capacity_audit --run GROUP_OUT --out NEW_OUT` analyzes
only the frozen operation/group descriptor cache. Exact row reduction and source
grammar witnesses identify seven independent relative-score directions in the
current nine-descriptor inventory. This motivates a smaller-rank control of the
wide linear head; it establishes neither matching trained quality nor removal
of the frozen backbone. See the experiment README for the independent integer
rank certificate and parameter counts.

`pronunciation_editor.program_compact` applies that fixed rational projection
to all three frozen wide heads without fitting. `compact_inputs` verifies the
complete old and exposed source/checkpoint/cache bindings; `compact_basis`
implements the float64 transform followed by one float32 rounding. The allocated
replay first reproduces all saved original-head validation/exposed logits
exactly, then compares rank7 on every11,760-row cohort union per arm. The same
group runtime and frozen backbone features remain. No default frontend switch,
fresh-data result or end-to-end speed claim follows from head compression.
The [frozen protocol](../../../frontend/experiments/pronunciation_editor/README.md#frozen-learned-head-compression-replay)
lists admission, inputs and the separate CPU audit.
`compact_collect` watches only the already-submitted190597 snapshot, audits
all output and appends the owning logbook under the shared lock. It submits
nothing and stops after success or failure; run from a separate clean pinned
worktree with `--snapshot`, the usual compression inputs, `--campaign`,
`--logbook`, `--logbook-lock` and `--out` for process records.

The current editor readout experiment is `frontend.experiments.pronunciation_editor.program_source`.
It compares runtime `editor.source_program` (candidate-conditioned source-token
attention, 1,312,267 parameters) with the existing final-state group head at
rank 256 (1,313,547), retaining original/augmentation/consistency arms for each.
`source_features` locates the complete escaped source field in the actual
canonical chat using tokenizer offsets, leaving the prompt and frozen Sarvam
backbone unchanged. The full extraction must exactly reproduce historical
final-state features/logits before fitting. Use `--compat` for the fixed 2/1
cell caps and 30-step runtime check; omit it for the preregistered 800-step run.
Required paths: `--index-run`, `--group-run`, `--numeric-data-dir`,
`--context-data-dir`, `--out`. All six checkpoints, data, source masks, runtime
bindings and validation reloads freeze together. This CLI has no confirmation
or exposed-transfer input; fresh evaluation requires a separate frozen protocol.
The owning experiment README specifies the contrasts and admission criterion.

`program_source_transfer --run TRAINING_OUT --numeric-data-dir NUMERIC
--context-data-dir BALANCED_CONTEXT --exposed-data COMPLETE_BACKBONE_PACK
--exposed-sha SHA --out NEW_OUT` is frozen inference only. It verifies the six
complete model freezes and recomputes the full 2,160-row actual validation cache,
including individual source tokens. It restores the historical masked padding
width for exact head replay before opening the already-exposed pack. Both
720-row cohorts then retain every head and frozen reference, with separate
complete-program and sufficient-positive execution-equivalence scores.

`source_cycle --campaign STATE --numeric-data NUMERIC --context-data CONTEXT
--exposed-data COMPLETE_BACKBONE_PACK --logbook OWNER_LOGBOOK --out CYCLE_OUT
--snapshot SHA` advances the declared full run to that single transfer. Run it
from an immutable clean worktree; it polls every45 seconds with a controller
lock, independently replays complete reports, sizes transfer from measured
prefill/head/total time, and appends the owning logbook. It never selects heads
by accuracy, retries failed allocations or duplicates ambiguous submissions.

## Retrieval reader and agentic grammar commands

Active research: `frontend/experiments/retrieval_research/` extends the server's retrieved-example readers and compares an agentic grammar builder. See its README for supervision boundaries, evaluation gates and GPU accounting (the user removed the original hour cap); resume state is in `docs/research/editor/part3_research_resume.md`.

`python -m frontend.experiments.retrieval_research.span_baseline --inputs FILE --out DIR`
runs the incumbent regex reader on fixed research spans/tags. Failures retain raw
text and stay in the denominator. This CPU control has identity transliteration
for leftover source words and is explicitly separate from full pipeline quality.

`source_baseline --inputs FILE --baseline UNLABELED_DECISIONS --out DIR --data-dir DIR`
tests `retrieval/source_reader.py` on the same validation inputs as a frozen regex
control. The opt-in MONEY reader copies Hindi/Tamil words and expands unsigned
numbers using existing cardinal tables, preserving every fractional digit without
float conversion. Unsupported structures abstain. Joint blinded requests and
decisions live in the owning dataset version, predictions/manifests in outputs.
Report standalone coverage and the explicitly defined regex fallback separately.
This hypothesis came from validation errors; held-out confirmation remains needed.

`reader_cycle` uses a verified bank to run four-beam generation, fresh calibrated
judgments, coverage measurement and matched MuRIL training in one batch allocation.
It trains only with at least 2 percentage points of validation oracle headroom
over the mechanically guarded top candidate,
100 usable training and 30 usable validation decisions. Stage commands, failures,
proxy metrics and immutable checkpoint freezes are retained; held-out inputs are
not read. Explicit caps and step counts support a GPU compatibility pilot before
the full cycle. Agentic synthesis responses are also bound to their exact request
hash, preventing a prior revision's response from being compiled as a new one.

`embed` produces frozen source-only E5 vectors on an allocated GPU; the runtime
bank mixes semantic and character similarities equally before existing bonuses.
`reader_cycle --retrieval hybrid` is the default; `character` isolates the missing
semantic signal. This retains the team's encoding recipe but not its former slot
group selection. Cache ID/text hashes and unit norms are checked before retrieval.
`reader_cycle --embeddings PATH` reuses a frozen cache and records its hash;
character retrieval rejects that option to avoid silently ignoring it.

`judge --constraints` calibrates a composite model plus literal rejection checks,
while preserving the raw model scores. The PHONE guard decodes complete recognized
digit sequences and rejects changed order/count/value; unsupported grouped forms
remain unknown. This reuses the existing number-word tables, including English
double/triple, and does not make the model judge a human evaluator.

The research `judge` driver runs calibration before bulk supervision in one
allocation. Failed numeric controls stop the bulk phase; it records model/runtime
hash agreement and keeps diagnostic targets out of bank/training artifacts.

Reader research commands: `python -m frontend.experiments.retrieval_research.campaign --help`
for immutable GPU jobs/accounting; `.llm --help` for resumable greedy or beam inference;
`.train --help` for matched evidence/no-evidence rankers. `frontend/retrieval/README.md`
describes the opt-in runtime. Model inference/training runs only on allocated compute
nodes. Local CPU tests cover source separation, resumption, budget bounds and guards;
GPU compatibility and quality require measured runs.

If batch stops a research job, `campaign submit NEW_RUN --queue standard --walltime
HH:MM:SS --phase PHASE --resume-of FAILED_RUN` uses the exact original code archive,
model paths and command, with its existing outputs. It requires a confirmed stopped,
unsuccessful source and charges the new allocation separately. The source execution
record is preserved; changing the experiment configuration requires a new version.

`frontend.experiments.retrieval_research.agentic` implements a two-round
MEASURE/ORDINAL grammar pilot using the server harness's evidence and critique
protocol. It compiles literal templates with reused number primitives, checks
numeric mutations and abstains on conflicts. This is a bounded adaptation,
not the server's full arbitrary-code, three-role harness.

`agentic_cycle` executes up to two writer rounds, with at most 240 checked training
probes for critique. Both rule sets freeze before a joint blinded validation
comparison with existing regex predictions. It reports standalone grammar and
grammar-with-regex-fallback results on identical usable cases, plus the requested
denominator. Failed calibration stops revision; uncovered rules stay abstentions.
Validation feedback never enters the writer and held-out data stays sealed.

The reader `predict` driver freezes selected adapter/config/head hashes and checks
the base encoder before inference. Evidence perturbations are validation-only.
Use `predict --unlabeled` for a complete candidate cohort before judgment: it
requires absent `acceptable` labels, creates no targets and reports no accuracy.
Scored mode requires explicit labels. Empty candidate sets retain their NONE
decision; model selection remains independent of the later quality scores.
The grammar `compiler_probe` tests individual rule admission on the original two
writer responses. `agentic compile --admission rule` retains only complete rules
passing the existing schema, citation and source-match checks, with each rejection
recorded. Invalid outer responses stay rejected. The probe verifies training-only
task bindings, freezes the accepted union, abstains on conflicting readings and
prepares the complete MEASURE/ORDINAL validation cohort for fresh joint judging.
This changes compiler granularity; it does not rerun or reinterpret old feedback.
After full-reader training, `compose` verifies complete unjudged inference and
checkpoint/source bindings, then prepares eight explicit policies for one blinded
joint comparison. It includes source-preserving regex fallback, the guarded and
two learned readers, and corresponding source-first MONEY/RANGE routers. Other
tags and reader abstentions fall back to regex in the routed policies. The class
set is fixed before full-selector results; source tags and all candidate failures
remain in the denominator. Proposed model-call fractions are not timing results.
Plain reading beams can use the adapted exp14 `--spoken-only` character mask;
it is separate from factual verification. Optional dependencies: `.[retrieval]`.

## Editor training, confirmation and value-binding commands

The user-directed editor follow-up is specified in `frontend/experiments/pronunciation_editor/README.md`: learn grouping/edit operations with exact fact records, and isolate consistency training from ordinary augmentation. Streaming and audio preferences are later gates, not implemented quality claims.

Opt-in `frontend/editor/` implements exact source-referenced numerical edit plans and a public-MuRIL group/operation scorer. `frontend.experiments.pronunciation_editor.train` runs original, ordinary-augmentation and consistency arms with identical initial states and matched exposure; see its README for the restricted scope. It uses no LLM reading candidates or target facts as features.

Editor training `--context-attention --grounding-weight 1.0` additionally supervises
the existing readout with the mechanically known asserted role phrase. Targets
are derived only for training rows in research `grounding.py`; no target enters
runtime features. The fixed auxiliary loss and extra source dependencies are
recorded in all three arms and their confirmation freeze. This is an opt-in
supervision ablation with unchanged parameters, not a promoted architecture.

Editor `--mask-number` uses `editor/value_mask.py` to hide the numerical literal
from neural encoding while restoring token offsets to the original source.
Execution continues to use original values and zero-bearing identifier strings.
It adds no parameters; runtime loaders and confirmation freezes preserve the
encoding flag and source. Real-tokenizer value-pair invariance and source-offset
alignment are required before its full matched experiment.

Editor `confirm` verifies all frozen adapters, unchanged runtime sources and public encoder/runtime hashes, then reproduces complete saved validation predictions before opening the constructed confirmation cohort. It never fits or selects on confirmation. Its source code must match the archived training runtime.

Editor research `incumbent` compares the existing task-trained MuRIL tagger's
groups/types under the same exact executor, with and without the same explicit
currency/ordinal fixes. Legacy weights are a frozen inference control only.
Confirmation requires the completed editor freeze/parity contract; no new
supervision or initialization uses those legacy weights.

The context-scope follow-up keeps model/executor/losses fixed, while training
records the actual input construction version. Research `transfer` binds frozen
inference sources, the evaluation function, adapters, public encoder and library
versions; it reproduces source-validation logits before target inference. It
accepts a complete different validation set, never confirmation. Full `confirm`
continues to check all training/runtime sources; no production frontend changed.

`editor.context_model` is an optional direct-context readout ablation, enabled
by the research trainer's `--context-attention`. Fixed 128-dimensional attention
uses only surrounding source tokens and returns zero for empty context. Its
extra query/key/value/operation heads are saved and checked on load. Confirmation
and transfer select the declared architecture and bind its additional source
file; mixed architectures cannot masquerade as a matched three-arm experiment.

Research `nearest_context` supplies an inexpensive source-only code/count cue
baseline. It preserves explicit money/ordinal groups and keeps the original
decision on distance ties or absent cues. The cue vocabulary/policy is fixed;
it never reads targets or template IDs and cannot solve general discourse.

Research `program_choice prepare|score` tests the existing frozen open Sarvam-M
as a selector of legal source edits. Source-only prompts shuffle plan indices
deterministically; the model never generates the rendered reading. Exact
mechanical scoring retains malformed responses as unresolved COPY errors and
requires complete request hashes and the fixed inference configuration. This
is a system comparison, not model judging, new training or new supervision.

Editor research `positional_context` exposes first/last-cue shortcuts using source
text only. `order_probe` reproduces frozen validation logits before evaluating
paired role-order rewrites; as-written features/predictions must also match after
ID remapping. This is an exposed-validation diagnostic, with the same executor,
fixed incumbent and parent-clustered reports; no fresh confirmation is opened.
`train` keeps both order views together when capping `context_order_v1` parents.

Editor research `program_order prepare|score` binds the exact balanced development
views to their exposed v2 parents and reuses the unchanged source-only Sarvam
prompt/parser. Full runtime and response bindings remain mandatory; its extra
report keeps both order views under their original parent/base-clause units.

Editor `residual_program.py` provides a zero-initialized low-rank correction to
frozen instruction logits. Research `prefix_features` binds source-only legal
program prompts to single-token indices and verifies full-forward parity.
`program_residual` trains matched original/augmentation/consistency heads jointly
on existing numeric-format and balanced-context data, retaining a frozen step-zero
control. It records expensive backbone prefill separately from cached training.

Research `program_confirm freeze|run` supplies the separate residual confirmation
contract. It audits the complete joint run and strongest-control admission,
pins inference sources/models/heads plus the existing v3 manifest, and recomputes
all real validation features and selected logits before any fresh inputs. The
validation-only mode rejects a confirmation path. Final inference retains all
arms, raw/fixed policies, original greedy JSON control and frozen incumbent;
there is no fitting or checkpoint selection on confirmation. Clause and source
role-position reports retain the constructed-language limitations.

Research `program_permutation` tests frozen joint heads when the legal edit list
is rotated and reindexed. Source text and the complete edit set are preserved;
all canonical encodings and six real task/language batches must first match the
saved policy. Raw/fixed accuracy and fact/operation/group agreement use the same
family/parent/clause units, allowing equivalent spoken styles. This is inference
on exposed development data only and leaves the confirmation policy unchanged.

Research `program_bias` tests whether simple learned operation offsets explain
the residual's gains. Five global or fifteen language-specific coefficients use
only the same frozen logits, legal source operations and requested language.
Full-training multi-positive CE gives equal weight to the two tasks; deterministic
float64 L-BFGS fits are frozen before optional exposed-v3 inference. Both variants
and zero are reported against all residual arms, with identical source fixes.
This is a post hoc attribution control, not another fresh confirmation.

Editor `group_program.py` supplies eleven source-derived operation/start/end
features and a shared low-rank correction to each candidate score. It verifies
that the complete legal edit set belongs to the exact source; no target or menu
index enters its descriptors. At fixed source hidden state, permuting candidates
and corresponding base scores permutes outputs exactly. The frozen prompt still
contains the menu, so complete prompt-order invariance is not implied.

Research `program_group` reuses the full audited instruction cache and identical
joint original/augmentation/consistency schedule, with zero-initialized residuals
and earliest equal-task validation selection. A converged 33-parameter
language/descriptor offset model controls for simple boundary preferences.
All raw/fixed predictions, same-arm index-head controls, selected reloads and
parent/clause reports are retained. No confirmation path is accepted; the
original models, production frontend and unopened natural corpus stay unchanged.

The research campaign's code transport verifies file content before extraction
and submission. Its allocated launcher additionally checks the complete archive
and extracted tracked source files before model work, recording verification in
the execution record. This prevents a same-size seeded archive from executing
older code under a newer manifest.

Research `program_group_order` probes the frozen candidate-group heads with the
existing actual rotated-prompt cache. It audits complete training/source freezes
and all canonical reload scores before rotated inference, retaining unchanged
index-head controls and semantic decision agreement. No new backbone extraction,
fitting, confirmation or production switch is performed.

Research `program_group_confirm freeze|run` binds the model-only group/index/
descriptor-offset freeze to `group_confirmation_v1` and the actual inference
implementation. The submission pins the contract checksum. Validation-only
execution accepts no fresh-data path and must reproduce all 2,160 real backbone
features plus all eight policies' 17,280 validation rows with zero logit
difference. Final execution requires that separate successful allocation and
repeats the complete check before opening either new cohort. Existing JSON
Sarvam and task-trained MuRIL controls retain their frozen assets/settings;
source repairs stay unchanged. No parameters, prompts or checkpoints are fitted
or selected on confirmation. Backbone extraction and control generation retain
their actual GPU time/memory; outputs contain every raw and repaired prediction.

Research `consistency_sensitivity` is a CPU diagnostic of the existing loss and
interventions. It enumerates zero-JS one-hot plan pairs on exposed v1/order
train/validation, separating correct edits, COPY and wrong non-COPY groups/types.
Audited index-head validation decisions are classified against those sets;
their actual soft-distribution JS is not inferred. Fixed value-change versus
same-value coefficient/scale probes test whether a missing scale can remain
consistent. No new confirmation, model fitting or generation is accepted.

Research `backbone_control prepare|infer|score` prepares immutable source-only
requests for all four exposed editor cohorts (3,600 rows) and a whole-family/
parent compatibility subset (150). Frozen Qwen3.5 4B/9B use the existing legal-edit
JSON prompt and deterministic greedy protocol. Full inference requires a
successful same-model pilot, matching model/library hashes, and the submission's
prepared-manifest checksum. Both compatible models receive complete evaluation;
pilot accuracy cannot select one. Mechanically scored outputs retain invalid
JSON as unresolved COPY even with source fixes. Reports include every reference,
raw/fixed policies, parent/family and source-block intervals, actual parameters,
memory and generation time. Completed group confirmation is explicitly exposed
development here; these controls neither fit models nor create supervision.

Research `backbone_cycle` completes exactly the two preregistered backbone
controls despite queue delays. Run in an isolated, pinned clean worktree with
explicit campaign/data/logbook paths. It uses a process lock, reconciles fixed
run IDs, scores complete pilots before submitting their full jobs, and sizes
requests from measured timing with a 1.25 margin. Pilot accuracy cannot gate
admission. It retries transport checks, stops an arm after a failed allocation,
and stops for review on ambiguous submissions or invalid artifacts. Complete
outputs are pulled/scored and logged as exposed development; interpretation and
independent review remain pending. The controller stops after these two arms.

The active cycle uses eval `pronunciation_editor.backbone_report`; the frozen
inference module's original `score` entry point contains a reference-path typo.
Scoring was corrected independently, preserving both successful pilots and all
prepared data/inference bindings. Do not rerun GPU work for this CPU-only repair.

Research `value_binding prepare|infer` tests whether numeral surface forms affect
contextual role decisions in frozen Sarvam-M and Qwen3.5 4B. Both prompt variants
use relative source-group menus, with order keyed by the numeral-free source;
only one variant hides the numeric atom. Currency, scale and ordinal suffixes
remain visible. Original legal plans and exact values stay in request metadata
for execution and never enter masked model messages. The parent data consists
only of four already-exposed cohorts, checksum-bound to the completed backbone
packs. Each model gets 300 compatibility requests and then 7,200 full requests
without selecting on pilot accuracy. Full runs require pilot model/library and
tokenizer hashes. Eval `pronunciation_editor.value_binding_report` scores every
variant with and without shared syntax fixes, preserves invalid-response errors,
and reports family/parent and source-block intervals, pair correctness and
actual decision invariance. This diagnostic fits no parameters and establishes
no new confirmation, listening or production claim.

`value_binding_cycle` continues exactly the 4B and Sarvam matched-prompt runs as
standard-queue GPUs become available. It uses a clean pinned worktree and one
controller lock, reconciles the fixed run IDs and verifies complete scored
artifacts. A successful 300-request pilot admits its corresponding 7,200-request
full run without an accuracy gate; requested time uses measured generation and
fixed overhead with a 1.25 margin. Failed allocations and ambiguous submissions
require review rather than automatic retries. Per-run logbook entries preserve
both prompt variants and raw/fixed scores. The loop stops when both arms are
complete or failed; independent output/wrong-case review remains necessary.

## Execution-supervision research

Opt-in `experiments/pronunciation_editor/program_execution.py` implements the
seven-arm objective ablation preregistered in the experiment README. Run
`python -m frontend.experiments.pronunciation_editor.program_execution
--index-run INDEX_OUT --group-run GROUP_OUT --numeric-data-dir NUMERIC
--context-data-dir CONTEXT --out NEW_OUT [--compat]` only in an allocated GPU job.
It reuses the hash-verified frozen Sarvam cache and the established rank-four
20,535-parameter group scorer. No backbone prefill or model update is repeated.

`execution_targets.py` adds only legal edits whose default full output equals an
accepted literal/expanded target execution. Nonmatches remain unverified. A
separate loss-only view identifies those programs' canonical fact/operation/group
signatures before JS; it contains no executable source fields. Targets never
enter neural features. The seven arms separate original/augmented data, expanded
positive supervision, legacy consistency and the new positive-equivalence
projection. All share positive-execution-union validation selection and exact
initialization/exposure. Full canonical controls must reproduce historical
canonical validation trajectories; equal-step selections must replay saved logits.
Each run retains complete loss supervision, sensitivity counts, all histories,
selected/reloaded checkpoints, raw/fixed mechanical reports and a seven-head
freeze. Compatibility fixes caps2/1 and30 steps; full training fixes800 steps.

`execution_cycle --campaign STATE --numeric-data NUMERIC --context-data CONTEXT
--logbook OWNER_LOGBOOK --logbook-lock SHARED_LOCK --out CYCLE_OUT --snapshot SHA`
monitors the fixed compatibility and one full run from a pinned clean worktree.
It requires all ten allocated pilot checks and complete independent CPU audit,
regardless of pilot accuracy. Measured head time is scaled for steps and complete
validation frequency/size; doubled measured non-head overhead and a1.25 margin
size the full allocation. Failed/ambiguous submissions stop without automatic
retry. Use the same logbook lock as the other active controller to preserve
append-only records. It collects/audits/logs full training, then stops for open
case review and a separately specified exposed evaluation; no confirmation opens.

For the [Tamil construction study](tamil_role_generalization.md), research
`pronunciation_editor.role_lexical --data PACK --out NEW_DIR` fits matched local-cue
controls. On the cluster `role_adaptation --data-root DATA --runs RUNS --out NEW_DIR`
fits four arms from the existing wide head; use either `--pilot` or `--pilot-report
PILOT_JSON`. The [protocol](../../../frontend/experiments/pronunciation_editor/ROLE_GENERALIZATION.md)
defines the four internal projections, fixed exposure, frozen controls and advancement
rule. `role_cycle` submits the fixed pilot and monitors one matching full allocation.
`role_context_window --data PACK --previous LEXICAL_OUT --out NEW_DIR` performs
the separate four-token/whole-sentence follow-up; the original four-token weights
and predictions must reproduce byte for byte before its results are accepted.

The [current Tamil architecture](tamil_frontend_architecture.md) separates
the practical MuRIL tagger and explicit fact readers from the opt-in role editor.
The [frozen feature comparison](../../../frontend/experiments/pronunciation_editor/TAMIL_CONTEXT_PROBE.md)
uses the public MuRIL encoder already available for spelling as a different
experimental input: infer the role of a hidden numeral from its clause.
`tamil_context_encoder` receives only masked source text; the labelled fit
and final-text scoring happen separately in eval. This adds no inference
pass to the default frontend.
