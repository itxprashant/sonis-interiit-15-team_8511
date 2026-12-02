# Editor and retrieval research: evaluation notes and commands

Moved verbatim from `docs/components/eval.md` on 2026-11-28 so the component map holds only the benchmark and the eval sets. Everything here scores opt-in research systems (`eval/experiments/pronunciation_editor/`, `eval/experiments/retrieval_research/`), not the benchmark. Index of the studies: [part3_research_agents_notes.md](part3_research_agents_notes.md); frontend side: [frontend_commands.md](frontend_commands.md).

## Tamil reader and role-pointer audits

The [Tamil whole-reply comparison](../../../frontend/experiments/pronunciation_editor/TAMIL_READER_UNION.md)
separates actual MuRIL/IndicXlit/regex output, practical money candidates
and learned integer selection. `tamil_money_replies` reconstructs and blinds
the 27 distinct raw replies in the seven-expression diagnostic.
For the [selective support follow-up](../../../frontend/experiments/pronunciation_editor/TAMIL_READER_SUPPORT.md),
`tamil_support_audit` separates decisions on a fresh case/negation challenge
from the earlier exposed sources and an external noun-form diagnostic.

`eval.experiments.pronunciation_editor.role_mention_audit` independently
reconstructs the frozen broad-head scores on 288 sources, both training-only
mean/actual pointer checkpoint probes, and all 144 historical development
decisions. The fitted pilot pointers are never evaluated on development.
The separate `role_mention_report` reconstructs both full pointers' scores
with NumPy from saved weights and contextual states, re-executes all 6,048
choices including the unaltered numerical fallback, and reports paired Tamil
gains, tradeoffs and intervals by construction. It keeps exact positive spoken
equivalences separate from canonical edit correctness.
`role_mention_lexical` isolates the words immediately before and after each
role under a [fixed CPU protocol](../../../eval/experiments/pronunciation_editor/ROLE_MENTION_LEXICAL.md).
The passive `role_mention_collect` watches only 190676 or its confirmed 190687 retry (`--repaired`); on successful execution
it writes the independently reconstructed report, reading-equivalence ledger
and case mapping. It cannot submit any further GPU work.
The [fixed-checkpoint intervention](../../../eval/experiments/pronunciation_editor/ROLE_POINTER_INTERVENTION.md)
replaces the actual pointer's source states after training; it separates their
direct contribution from the effect of training two different models.
Use `role_mention_scope` for natural raw-text eligibility. It verifies the
previous 600 validation span contexts by file and reply hashes and reports
distinct replies separately; it cannot estimate naturalness or accuracy.
`role_anchor_scope` supplies the archived target boundary, whereas
`role_detected_anchor` obtains its candidates from raw text before evaluating
overlap. `--punctuation-control` reports strict and boundary-mark-tolerant
coverage separately. Both operate on the same source-only validation file.
`anchor_boundary_audit` reloads the learned grouping head weights using NumPy
and checks whether a correct predicted boundary also has a complete legal
reading in the existing grammar. This distinguishes two materially different
success criteria on the natural validation replies.

## Retrieval research evaluation and judge controls

Reader research evaluation: `python -m eval.experiments.retrieval_research.report --help`.

`pronunciation_editor.execution_transfer_report` independently audits the frozen
seven-arm objective transfer: complete training and allocated code bindings,
exact actual-validation replay, both complete exposed cohorts, all raw/fixed
policies, accepted-output proofs and every paired/source-block interval. It
retains canonical program correctness separately from positive execution union;
unmatched output strings remain unverified. The `incumbent_repaired` reference
is explicitly the earlier incumbent with source fixes. This CLI loads no model
and makes no new-confirmation or listening claim; see its `--help` and the
[experiment protocol](../../../frontend/experiments/pronunciation_editor/README.md#frozen-transfer-of-the-seven-objective-arms).

`pronunciation_editor.compact_report` audits the no-fitting rank256-to-rank7
replay. It verifies original training/transfer freezes, the allocated archive,
all18 complete comparison files and all three compact checkpoint hashes; it
re-executes each actual argmax and reconstructs COPY-relative score drift,
probabilities, margins, source/language slices and every disagreement. Absolute
logits may differ by a common shift. Primary admission requires zero changed
edits and at most0.001 relative-logit drift across all35,280 comparisons.
The CPU audit does not reload tensor caches or establish new speech quality;
its CLI uses the same input arguments as `program_compact`, plus `--run` and
a new `--out` JSON path.

Judge diagnostics add `judge_controls --suite phone_mutations` (120 fresh,
counterbalanced missing/added/reordered digit checks). Scoring accepts exact
versioned `--requests` and `--expected` files; `--constraints` scores the same
literal rejection policy used for labels. Keep raw model scores alongside these
composite scores, and never use constructed controls for training or retrieval.
The `structures` suite adds 90 counterbalanced date/time, range, ordinal and
fraction controls; the combined 372-request gate covers every numeric pilot tag.
`--suite money_precision` separately adds 72 fresh MONEY contrasts for currency
insertion, decimal precision, scale and denominator errors across three languages
and both answer orders. It uses existing number atoms, not the proposed reader;
the original calibration threshold is unchanged. A failed diagnostic limits
confidence in the corresponding model proxy, even if the older broad gate passes.
It never changes requests/configuration of an already submitted job.
`joint_report --preparation MANIFEST --pending FILE --requests FILE --judge-dir DIR --controls-dir DIR
--system NAME --data-dir NEW_VERSION --out REPORT` audits completed joint judgments
and creates a validation-only challenger/regex-fallback comparison. It recomputes
calibration and checks source/candidate mapping, complete unique prediction sets,
readiness hashes, original system/candidate mappings and full model/runtime equality before writing decisions. Empty
outputs stay failures and judge-unusable exclusions remain visible. Outputs are
model proxies; validation-selected intervals are descriptive.
Repeat `--system` for every declared challenger in a frozen multi-system pool;
`--contrast LEFT RIGHT` adds an explicit matched ablation or improved-fallback
comparison. Every system uses the same requested/usable cohort. Multi-system
reports evaluate explicit prepared routing/fallback policies without adding an
implicit final fallback.

Judge suite `surface_variants` adds 96 fresh punctuation/phone-grouping invariants
in all three languages, with changed-value distractors and both candidate orders.
It follows observed training-label false rejections for omitted commas/quotes.
Use the existing zero-false-accept and exact-set thresholds; false rejection also
matters for learned selection. Diagnostics are neither reader targets nor prompt
examples, and they do not change any active run or old label version.

`audio_probe --requests BLINDED_AUDIO_JSONL --reference-dir DIR --out DIR
[--per-pair 1]` runs inside a campaign GPU allocation. It reuses the benchmark's
OmniVoice and Indic Transcribe core models with fixed FLEURS voices, seed 4,
TTS batch 1, explicit generation settings and native ASR language hints. The cap
selects complete pairs of alternatives; identical text shares one clip. Asset,
voice, library-code and request hashes gate resumption. It keeps raw ASR text and
waveform hashes without an automatic human-quality score. The full probe covers
all changed validation MONEY spans, irrespective of proxy correctness; it is not
an end-to-end test of the tagger/transliterator or a population listening score.
Reports distinguish a selector gain over top candidate from evidence's additional
gain over a matched trained no-evidence model. A third paired control takes the
first beam not mechanically rejected (or abstains); `guarded_selection_gate_passes`
tests whether learned selection improves beyond that inexpensive rule. Legacy
inputs without candidate checks mark this control unavailable. The cycle labels selected-validation
intervals descriptive; they require a frozen held-out confirmation before any
generalization claim.
It compares identical candidate sets with original-reply bootstrap intervals,
reports abstention/oracle/conditional accuracy separately, and refuses missing
prediction subsets. These labels are independent open-model proxies. The initial
single-seed confidence intervals measure data uncertainty, not training-seed variance.
See the experiment README for held-out freeze and promotion gates.

`python -m eval.experiments.retrieval_research.review --help` creates balanced,
blinded Hindi/Tamil CSV review packs. Identical system readings share an option;
the system mapping stays outside the reviewer directory. Blank forms and ASR/model
proxies never become human scores automatically.

The research `judge_controls` CLI constructs numeric-value/leading-zero mutation
diagnostics from explicit number primitives. These test judge/index handling;
they are kept out of training/bank artifacts and cannot establish human agreement.
Its `--suite extended` checks both option orders, none/multiple correct options,
signs, units and currencies. Bulk judging requires zero false accepts and at
least 95% exact sets overall / 90% per language; request hashes bind every score.

## Editor scoring and diagnostics

Judge controls `composite` and `composite_fresh` contain six independently gated suites (540 cases). The latter changes only the 96 surface values/IDs. A named suite must independently satisfy the same accuracy and zero-false-accept gate. This prevents easy controls masking punctuation false rejections.

`eval/experiments/pronunciation_editor/` scores mechanically constructed complete edits and paired factual relations, with family-clustered intervals and shared-executor rule controls. It requires complete predictions and recomputes correctness from legal source edits. This is separate from natural-reply, lexical pronunciation and listening quality.

Joint-report admission takes the factual prompt policy from the immutable preparation manifest (`judge_policy`, legacy default v2), regenerates the exact requests, and requires calibration under that same policy. Stored per-suite scores are also recomputed. A v3 verdict cannot be certified by v2 controls.

Editor confirmation uses fixed family-level contrasts on the previously sealed 360 constructed pairs, after full-model freeze and validation reload parity. It remains separate from the original corpus holdout, lexical morphology and human audio evaluation.

Editor `context_report` additionally exposes complete-edit/pair scores for every
clause template and descriptive resampling of those fixed blocks. This prevents
many numerical instantiations from hiding a scope failure. Neither family nor
template intervals establish population-wide language or pronunciation quality.

Editor `order_report` handles balanced context rewrites with whole-parent
bootstrap units, six validation base-clause blocks, and separate orientation
scores. Incomplete/mismatched parent views are rejected. Do not use the old v2
validation >420/720 gate: a fixed last-role policy scores 720/720 there.

The joint `program_residual` editor selects by the equally weighted mean of
numeric-format and context accuracy, including the unchanged frozen step-zero
policy. Both task scores remain separate; v1 intervals resample mutation families,
context intervals resample original parents/base clauses. A chosen step zero
establishes no benefit from training. No new confirmation is read.

Editor `program_report` audits full joint residual runs and provides the same
fixed source-syntax priority for frozen and learned policies. It binds the code
archive, full input/encoding cohort and frozen model files, checks every legal
argmax, reconstructs training exposure and earliest checkpoint selection from
the full history, and checks complete selected-head reload parity. It recomputes
incumbent choices from preserved tagger labels. Raw and
fixed scores remain separate, with per-task and equal-task macro reporting.

The candidate-group `program_group` experiment uses these same mechanical
reports, including raw and shared-fix variants, original-parent/context-clause
intervals and unchanged index-head predictions. It adds a converged descriptor
offset control, exact cached-prefix/reload parity and a separately recorded
development admission rule. Passing that rule does not establish an incremental
consistency benefit or permit reusing exposed v3 as a fresh test.

Editor `group_confirmation_report` keeps the new numeric/context cohorts separate
and recomputes all correctness from complete legal source edits. Primary
contrasts are group consistency minus group augmentation, and group augmentation
minus index augmentation, both raw and with identical source fixes. It retains
every arm and strong control, family bootstrap intervals, language/format or
clause blocks, and structural blocks pooled across translations. Block resampling
retains row weights when formats have different sizes and discloses equal-block
effects separately. Intervals describe a small constructed inventory, not human
pronunciation or population-wide language performance; factual consistency does
not require identical spoken strings.

Editor `backbone_control score` reuses these mechanical edit reports for frozen
backbone comparisons on exposed data. Old order views stay clustered by parent;
the exposed group cohorts retain language/format and pooled structural-block
intervals. Complete request/response/configuration/archive bindings are required.
Invalid JSON cannot be rescued by a source fix. Pilot and full scores remain
separate, and no interval is relabeled as fresh confirmation or listening.

Use `python -m eval.experiments.pronunciation_editor.backbone_report --data DATA
--run RUN_OUT --out SCORED` for these reports. The original `backbone_control
score` had a path-indexing typo discovered after successful GPU compatibility.
The corrected CPU scorer is separate so existing inference/runtime/data hashes
remain valid. It retains the complete scoring protocol and records its own
source checksum; a complete-cohort fixture covers real relative reference paths.

## Numeral visibility diagnostic

`python -m eval.experiments.pronunciation_editor.value_binding_report --data DATA
--run RUN_OUT --out SCORED` compares both preregistered numeral-visible/blinded
prompt variants on the complete exposed cohort. It verifies allocated execution,
request/source/model bindings and all responses before reconstructing executable
plans. Reports preserve raw and shared-fix accuracy, invalid responses, clustered
contrasts, both-correct pairs and value/zero invariance separately. Identical
masked prompts are checked against independently generated responses; agreement
alone is not correctness. No new model labels or held-out claims are produced.

## Equivalent execution audit

`pronunciation_editor.execution_equivalence --data BACKBONE_FULL --control NAME
SCORED_DIR --out OUT` retains complete-program scores and separately counts
failed programs whose full rendered text equals a target legal plan's literal
or expanded realization. Unchanged native units can make a smaller edit produce
the same accepted text. Equality is a sufficient positive check only; nonmatches
do not disqualify alternative spoken forms. Existing fact/operation/group
acceptance remains intact, and old reports are not rewritten. Repeat `--control`
for completed independently audited runs; `--value-data` binds matched visibility
controls to the same parent source cohort. Row-level proofs support correcting
the spoken-error list without erasing the incomplete-program history. No fitting,
new holdout, judge labels, audio or human-quality result is produced.

## Six-head source-readout audit

`pronunciation_editor.source_report --run TRAINING_OUT --numeric-data-dir NUMERIC
--context-data-dir CONTEXT --out NEW_AUDIT` independently checks complete model
freezes, source-only encodings/descriptors, matched initialization and exposure,
all checkpoint histories, earliest-best selection and executed legal argmaxes.
It recomputes every training report, interval, prediction and equivalence/error
row. `--allow-pilot` admits the fixed compatibility recipe only for its audit;
the transfer loader always requires full training. CPU auditing does not claim
to have reloaded remote heavy tensor caches.

The frozen transfer recomputes actual validation tensors on its allocation
before exposed inference. Its report retains every learned arm and reference,
raw/shared-fix canonical program accuracy, and sufficient positive execution
equivalence. Family, language/format-or-clause and structural block intervals
are reported separately, including intervals for the positive execution union.
Both program failures and accepted-equivalence evidence stay auditable; a string
nonmatch is never a negative speech-quality verdict. The continuation controller
also recomputes complete exposed reports before logging completion.

## Canonical supervision coverage

`pronunciation_editor.lattice_equivalence --numeric-data-dir NUMERIC
--context-data-dir CONTEXT --out NEW_AUDIT` enumerates the complete legal lattice
on old train/validation data only. `all_rows.jsonl` accounts for every candidate;
`equivalent_programs.jsonl` contains each additional positive execution proof.
Reports retain split/language/kind/format counts and source/runtime hashes.
An alternative's default literal output must equal an already accepted complete
literal or expanded target execution to count for the current policy. An
expanded-only match is reported separately. Nonmatches remain unverified.

The completed 10,320-row audit finds additional default-output alternatives in
256/2,400 numeric training rows (276 plans) and 4/720 numeric validation rows
(four plans), with none in either context split. All 280 alternatives differ in
operation, fact record and group. Native currency copying and English ordinal
suffix composition account for these proofs. Independent enumeration verifies
all 32,316 legal candidates, source bindings, proofs and slices. No training
labels, model selection, confirmation boundary or active GPU run changes.

## Positive-execution objective diagnostics

`pronunciation_editor.execution_target_audit --numeric-data-dir NUMERIC
--context-data-dir CONTEXT --out NEW_AUDIT` enumerates every positive-program
combination in the unchanged old pairs. It records legacy fact/operation JS
conflicts and checks the target-informed positive-equivalence projection. Saved
loss views are separate from source inputs and cannot be executed. Counts for
unverified, mutually consistent nonpositive choices are retained; this is an
objective sensitivity audit, not a measurement of trained soft distributions.

`execution_objective_report` reports the fixed seven-arm training/transfer
comparison. Canonical complete programs, sufficient positive execution union,
accepted-set marginal NLL and every raw/shared-fix policy remain separate.
Family/parent, language/format-or-clause and structural intervals are descriptive
on the exposed cohorts. It independently checks saved picks against canonical
request ordering and requires target-set acceptance to agree with whole-output
proofs. Program misses remain available even when accepted output has a proof.

`pronunciation_editor.execution_training_audit --run TRAINING_OUT --index-run
INDEX_OUT --group-run GROUP_OUT --numeric-data-dir NUMERIC --context-data-dir
CONTEXT --out NEW_AUDIT [--allow-pilot]` checks all seven immutable heads and
complete allocated-run provenance. It reconstructs every positive target/loss
view, candidate descriptor, pair schedule and selected checkpoint statistic,
including the common positive-union criterion and step zero. It verifies frozen
prefix/control references, complete loss histories and reported allocated
checkpoint parity, then independently replays all reports/intervals/JSONL rows.
Full canonical trajectories must match the earlier group controls. It makes no
claim to load remote tensor caches during local CPU auditing.

The construction study's `role_report` checks complete ordered source executions,
counterfactual pairs, operation recall and six construction-cluster contrasts.
`pronunciation_editor.role_training_audit --run RUN_DIR --data-root DATA --runs RUNS
[--pilot]` reconstructs the source schedule, legal winners, decisions, errors,
intervals, earlier guard predictions and continuation checks. It verifies the
submitted archive, checkpoint bytes and allocated tensor-test evidence. See the
[result and limits](tamil_role_generalization.md).
For the CPU controls `role_lexical_audit --data PACK --run LEXICAL_OUT --out JSON`
re-fits both lexical models and counts fixes/regressions and the best possible
unordered-source decisions on the complete cohort.
`role_symmetry --data PACK --out JSON` checks exact projected distributions for
correct, inverted and COPY-preferring mathematical counterexamples. Distinguish
zero standalone consistency loss from a correct factual edit or a trained result.
`role_result_card --run RUN_DIR --data-root DATA` creates an audited Markdown
result table and separates proven equivalent readings from remaining program
misses. It can wait for the existing full-run audit with `--after-cycle STATUS`
and maintain the owning open-case ledger under its shared lock.
`role_menu_audit --data PACK --out JSON` measures menu-only candidate-position
shortcuts separately from source words, including a labeled hindsight ceiling
that must never be considered a fitted model's accuracy.
`role_meaning_review --data PACK --out NEW_DIR` prepares blinded native-reader
worksheets for the meaning of already exposed Hindi/Tamil sentences. Only the
`reviewer/` directory is for readers; `organizer/` holds the key. Preparation
collects no ratings and generates no speech.
`role_component_replay` implements the [fixed-head adapter-off intervention](../../../eval/experiments/pronunciation_editor/ROLE_COMPONENT_REPLAY.md)
on both older guard sets without new GPU compute. Compare both adapted
checkpoints only after exact historical and new bare-head decision replay.

`role_mention_report` reconstructs the [full Tamil pointer comparison](tamil_mention_full_result.md);
`anchor_boundary_audit` tests learned word boundaries against entire executable
groups. The [Tamil scaled-rupee diagnostic](../../../eval/experiments/pronunciation_editor/TAMIL_SCALED_RUPEES.md)
checks native versus symbol notation and paired value changes against rational
INR amounts on actual reply fragments. These are separate text measurements.

For the [Tamil numeric-role probe](../../../frontend/experiments/pronunciation_editor/TAMIL_CONTEXT_PROBE.md),
`tamil_context_report` binds feature receipts from the cluster to the labelled training
and evaluation records. It scores every frozen arm on fresh authored replies,
older paired roles, and interventions in natural replies. `tamil_context_card`
groups the numerical siblings by wording and lists fixes and regressions.
`tamil_context_cpu_replay` independently extracts the three representations with
the same public weights. After the full cluster report and local replay exist, run
`python -m eval.experiments.pronunciation_editor.tamil_context_device_check --campaign outputs/retrieval_research`
to compare the representation drift, predictions from the archived head on CPU
features, and predictions after independently fitting that head on CPU features.
`tamil_context_executor_check --root .` reuses the same anchored source and
renderer, supplies the authored gold ID/count roles instead of a model, and
checks whether the rendering and edit rules can realize each desired result.
This ceiling must never be reported as predictive accuracy.
`tamil_context_phone_aliases --root .` checks the three natural phoneword
suffixes with an exact keypad identity and replays every policy against the
archived final text. This post hoc check supplies a known role for those
three spans only.

The [fresh 1,000-sentence Tamil comparison](../../../eval/experiments/pronunciation_editor/TAMIL_SENTENCE_1000.md)
uses the original weights and thresholds, with exact source offsets and an unlabelled
practical GPU run. In `eval.experiments.pronunciation_editor`, `tamil_role_1000_packet`
checks the frozen gold, overlap and eligible masked windows. `tamil_role_1000_encoder`
replays the previous public-MuRIL states before making fresh predictions.
`tamil_role_1000_old_replay` verifies all 384 previous final texts with the new harness,
and `tamil_role_1000_verifier_checks` checks digit, value and scale mutations independently
of those predictions. `tamil_role_1000_source` scores source decisions alone.
`tamil_role_1000_report` and `tamil_role_1000_publish` produce the paired full-output report,
case CSV and portable ZIP after collecting the real frontend predictions.
