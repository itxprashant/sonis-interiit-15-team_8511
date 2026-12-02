# Fact-preserving pronunciation editor

The [Tamil full-reply reader experiment](TAMIL_READER_UNION.md) compares
selection from existing readers to the actual MuRIL/IndicXlit/regex text
frontend. A source-offset trace verifies the unmodified baseline first.

The [Tamil construction-family and Sarvam adapter protocol](ROLE_GENERALIZATION.md)
specifies the follow-up after the previous architecture and results were frozen.
The [study report](../../../docs/research/editor/tamil_role_generalization.md) records
both lexical experiments, the independently audited Sarvam pilot, the full-run
report location, and results of earlier experiments completed after the cutoff.
The [next source-mention experiment](ROLE_MENTION_POINTER.md) freezes the best
head on the Tamil construction set and specifies the real-mention versus mean-mention comparison.
Its [fixed full comparison](ROLE_MENTION_FULL.md) reuses the original guards
and describes exactly when fresh confirmation would be warranted.
The [natural span diagnostic](../../../docs/research/editor/tamil_natural_anchor_scope.md)
checks whether that literal gate or an existing source chunker can reach
actual validation replies; neither coverage result is spoken-form accuracy.

For the current candidate-group architecture and its learned, frozen and
rule-based components, see the
[architecture note](../../../docs/research/editor/pronunciation_editor_architecture.md).
The protocols below retain the sequence of earlier prototypes and later
ablations; they do not describe one combined or deployed model.

## Question and scope

Can jointly learning pronunciation groups and source-referenced editing operations
generalize better than the existing tag-then-render pipeline? Does counterfactual
consistency add anything beyond the same extra examples? User-directed follow-up
on 2026-11-18; builds on the public-MuRIL LoRA recipe, existing number verbalizers
and the retrieval campaign's provenance/budget infrastructure.

First implement a bounded numerical editor: learn grouping and operations from
whole contextual input, and execute edits through exact source pointers. Fact
records use rational quantities, explicit currency/scale, and character strings
for identifiers, retaining every zero. Copy surrounding content byte-for-byte.
Different valid spoken forms can share a fact record; no exact-string consistency
loss. This first feasibility experiment is not a general lexical pronunciation
editor, a human naturalness result, or a new loss-function claim.

## Inputs and matched arms

Mechanically constructed numerical edits supply exact operation/fact targets,
without model-judge labels or incumbent-output distillation. Training and tuning
use distinct values and format families. Keep fresh confirmation formats and
stem/suffix combinations sealed until model/policy freeze. The original campaign's
600 held-out corpus spans remain sealed and separate. Seed 4; public encoder only.

| Arm | Purpose |
|---|---|
| Current system plus straightforward fixes | Practical baseline; retain failures |
| Editor, original text supervision | Representation and grouping |
| Editor, ordinary counterfactual augmentation | Extra-data control |
| Same editor/data/batches plus consistency | Incremental relational supervision |
| Best text editor plus speech preferences | Deferred until valid preferences exist |

The augmentation and consistency arms must have identical examples, exposure,
initialization, optimization steps and checkpoint-selection criterion. Record
pair mappings explicitly. Money mutations change only the amount; identifier
mutations can insert a leading zero; context interventions may change the needed
operation. Compare transformed fact distributions and aligned operations, not
spoken strings. A relation that remains consistent but wrong must fail absolute
factual/edit accuracy.

## Gates and limits

Before GPU training, verify exact arithmetic, source coverage, unchanged context,
mutation relations, no split leakage and rejection of invalid edit plans. Run a
small allocated compatibility job, then the matched experiment with measured usage in the existing
campaign. The user explicitly removed the GPU-hour ceiling on 2026-11-18. Report operation/grouping accuracy, full-record factual
accuracy, paired mutation success, language/format slices, latency and compute.
Synthetic success alone does not establish improvement on natural replies.

Later confirmation needs unseen writing formats, lexical stem–suffix combinations
and voices, with blinded listening for pronunciation/naturalness. No native
reviewers are available, so no preference labels or human scores are manufactured.
The previous 60-clip pack remains a separate source-MONEY probe.

Streaming is optional after quality stabilizes: a learned commit/wait head must
be compared with zero/two/four-word lookahead and report first-audio latency,
extra delay at facts, and premature-commit errors. Short-context spelling-ranker
results do not establish streaming performance.

## Implemented feasibility protocol

Runtime prototype: `frontend/editor/{facts,model}.py`. The public MuRIL source
encoder (rank-16 query/value LoRA) predicts a score for group start/end and
operation. Each source is encoded once; no candidate-reading text, target fact,
gold tag or expected span enters features. The bounded lattice offers COPY,
QUANTITY, DIGITS, MONEY and ORDINAL. Source syntax proposes legal alternatives;
the network chooses a group/operation and the exact executor realizes it.

Dataset command: `python -m dataset_generation.data.pronunciation_editor.build`.
Version `mechanical_editor_v1`: 1,200 training pairs (2,400 rows), 360 validation
pairs (720 rows), and 360 sealed confirmation pairs. Five mutation kinds and
three reading languages; global numerical-stem separation. Confirmation withholds
postfixed ISO currency layouts, native digit forms and context templates. Its
numeral–ordinal-suffix combinations are not lexical morphology evidence. The
original campaign's held-out corpus is not used.

Training: `python -m frontend.experiments.pronunciation_editor.train --train FILE
--validation FILE --out DIR` inside a campaign GPU allocation. Fixed defaults:
800 steps, 16 pairs/step, lr 2e-4, rank 16, eval every 100, consistency weight 0.5.
The supervised objective sums probability over valid edit plans. Consistency
adds the average of JS divergences after projecting onto transformed fact-record
and operation/group distributions. It contains no string-equality term.
The original-data arm repeats originals in the second slot; both augmented arms
use the same original/mutation pairs, exact schedule, initial-state hash, optimizer
and exposure. Select each arm by validation complete-edit accuracy, earliest
checkpoint on ties; record frozen adapter/head hashes. A 30-step compatibility
run caps every language/kind cell before the full run. Tensor tests run there.

`eval.experiments.pronunciation_editor.report` compares the rule chunker with
the same executor, a source-syntax fix for full currency/ordinal groups, and the
learned arms. This controlled numerical task is not a new estimate of production
frontend accuracy. Intervals resample mutation families. Keep correctness and
consistency distinct: a consistently wrong pair remains wrong, and COPY/COPY
does not count as a successful relation.

## Frozen confirmation

`python -m frontend.experiments.pronunciation_editor.confirm --run TRAINING_OUT
--data-dir VERSION --out NEW_OUT` first checks successful completion of all three
800-step arms, immutable model/configuration files, runtime source equality with
the training archive, public encoder hashes and library versions. It reproduces
all validation picks/logits from the saved adapters before opening confirmation
examples. The fixed 360-pair confirmation then evaluates the two symbolic controls
and all three frozen models, with the same predeclared family-level contrasts.
No training, selection or threshold change is permitted on confirmation. Only
this new constructed confirmation may be opened; the older 600 corpus spans stay
sealed. Numerical-stem/format generalization is distinct from lexical and audio
claims. The confirmation file is staged only after the training freezes exist.

Before opening confirmation, also freeze `incumbent.py`: the existing task-trained
MuRIL V2 tagger supplies grouping/type decisions to the same exact executor,
with and without the same source-syntax fixes. Its weights are inference-only,
never new editor initialization or targets. Requested reading language is shared
with the editor, so this control generously ignores tagger-language errors.
`--splits validation confirmation --confirmed-editor-out DIR` admits confirmation
only after the frozen editor confirmation and validation-parity artifacts exist.
This stronger control is still distinct from scoring the entire production
transliteration/TTS pipeline. Baseline code/policy is fixed before its results.

## Context-scope follow-up, specified before new predictions

The first constructed confirmation saturated: all three editors **and the
existing MuRIL tagger with simple fixes** scored 720/720. This establishes no
architectural or consistency advantage. Keep that result; do not tune on those
confirmation examples or relabel them as a fresh test.

`context_scope_v2` tests a narrower unresolved question: does the model bind a
numeral to its asserted role when both identifier and quantity cues occur in the
same sentence? Context-switch pairs exchange the asserted and excluded roles,
preserving the word multiset and numeral. Leading-zero pairs include identifiers
(digit record changes) and quantities (rational value does not change). Value
mutations cover both roles. Original roles are balanced, including within each
context template, so the original-only arm cannot exploit pair-side labels.

Use six training clause templates, two separate validation templates and three
fresh confirmation templates per language. All contain both role cues; simple
keyword presence cannot solve the context-switch pairs. Numerical stems are
globally disjoint across splits and from every constructed v1 split. Targets
remain programmatic facts/operations, not natural-language-model judgments.
This is a controlled context stress test, not natural-corpus coverage or lexical
morphology. Report each language/template block; family bootstrap intervals are
conditional on this small fixed grammar and cannot establish broad linguistic
generalization.

Before retraining, `transfer` evaluates the three frozen v1 models and the fixed
incumbent on the new validation only, after original validation reload parity.
Then run the unchanged 800-step, rank-16, seed-4 training recipe on 1,440 new
training pairs, with all three arms and 360 validation pairs. Only dataset
provenance handling changes in the training driver. Augmentation and consistency
retain identical data, initialization, schedule and selection. Freeze the
selected models before staging/opening the new 360-pair confirmation. Evaluate
the fixed incumbent under the same executor. Retention on v1 validation is a
separate, already-exposed diagnostic; it is not new confirmation.

Primary incremental test remains consistency minus ordinary augmentation. A
positive rule-only contrast is insufficient; compare against the task-trained
incumbent with fixes. No change to the production pipeline or speech preference
claims follows from this stress test alone.

## Direct context readout: architectural ablation

The complete context-only run gives 360/720 validation for all three arms, even
after 800 steps. The same source encoder currently feeds the operation head only
the numerical group's pooled states. Test a direct, group-conditioned attention
readout of surrounding source words, excluding the candidate's own tokens and
the language-prefix/special/padding tokens. Add its operation score to the same
span/group score; keep the legal edit lattice, exact executor and fact/operation
consistency loss fixed. Attention is established machinery, not a novelty claim.

`train --context-attention` runs the same three 800-step arms on **unchanged v2
train/validation data**, rank-16 public MuRIL, 16 pairs/batch, seed 4, lr 2e-4,
lambda 0.5. Fixed 128-dimensional query/key/value projections, no hyperparameter
search. Within this architecture all arms again share initialization, exposure,
schedule and selection. Compare against the completed span-only arms on the
entire validation and each clause block, as well as the incumbent. Report the
extra parameter/memory/time cost; this tests the readout bundle, not attention
alone under equal parameter counts. A short allocated compatibility run must
exercise the new masked attention and checkpoint reload before full training.

The v2 confirmation was already submitted for the original architecture, so it
will not be called fresh evidence for this new architecture. A promising result
needs a separate predeclared confirmation after freeze. Scope also remains one
numeral: 492/600 original validation-span contexts contain multiple numerals in
their full replies. Direct context attention does not solve that coverage gap.

Before full direct-context training, also freeze a straightforward distance
control: `nearest_context` chooses the closest explicit code/count cue in source
atom positions, with ties/absent cues retaining the existing rule or incumbent
decision. Explicit currency/ordinal syntax keeps priority. The cue vocabulary
and tie rule are fixed before its results; it sees no targets or template IDs.
It cannot resolve general negation or discourse. Score it on v2 validation and
the already exposed v2 confirmation as a diagnostic, and include it in future
fresh comparisons. A learned head must be assessed against this cheap control
as well as the original tagger.

Fresh readout confirmation protocol: prepare `context_confirmation_v3` without
model predictions, using four new role-scope clauses per language, 360 pairs,
balanced original roles and numerical stems absent from every v1/v2 split.
Training and validation are byte-identical to v2. Keep its examples closed after
construction. Only proceed if at least one full readout arm exceeds **420/720**
v2 validation (the fixed nearest-cue control); otherwise preserve this test for
a later frozen candidate. Evaluate all three readout arms, incumbent+fixes,
nearest-cue control and always-DIGITS on the entire new cohort. Primary
incremental contrast stays consistency minus augmentation; any architecture
claim additionally requires a frozen span-only comparison. Report all clause
blocks; do not count the exposed v2 confirmation as fresh for this readout.

## Frozen instruction-model control

The direct-context readout fails the 420/720 gate: original 237, augmentation 221,
consistency 274. It fits training batches closely but transfers poorly to new
clauses. Preserve the positive *relative* consistency effect and the worse
absolute result; leave fresh confirmation closed.

Next test the already available open Sarvam-M instruction model as a **frozen
system under test**, selecting among the exact same source edit plans. This is
not a judge, new supervision, or evidence that an editor was fine-tuned. It
separates the edit representation from the smaller encoder's language capacity.
Only source text, requested language and legal source-bound operations enter
the prompt; no gold operation/fact, template, pair, tag or mutation metadata.
Plan order is deterministically shuffled from source text/language, seed 4.
One fixed prompt, greedy BF16/eager, batch 8, max_new 96, corrected Sarvam
tokenizer. A 30-row balanced compatibility run precedes all 720 v2 validation
rows. No prompt search or fresh-confirmation access.

`program_choice prepare` writes immutable requests under `EDITOR_DATA`; `score`
requires a complete response set with exact request hashes. A malformed/out-of-
range answer is an unresolved COPY and remains an error in the denominator.
The model only selects an index; the existing exact executor supplies the spoken
text. Compare against the fixed span/readout arms, tagger and nearest-cue control,
including every clause block and the much larger model's inference cost.

The frozen control completes at **697/720 (96.81%)**, all 720 responses valid;
en 235/240, hi 224/240, ta 238/240. Generation takes 74.750 seconds on an A100,
with 23.57B loaded parameters and 48.285 GB peak allocation. This is a useful
representation control, not a newly trained editor or general language result.
It bundles model capacity, instruction pretraining and the explicit prompt.

## Training-only scope grounding

The direct readout overfits despite low training loss. Test an additional
supervision signal on **the same** readout, parameters, v2 examples, initialization
and schedule: encourage its attention to place probability on the role phrase
asserted by the training sentence. The mechanical constructor already determines
that phrase from the operation and its two unique role phrases. This is extra
token-level supervision derived from construction, not additional examples or
human/model-generated rationales. It is never an inference feature.

Use `--context-attention --grounding-weight 1.0`. The auxiliary loss is negative
log total attention mass over the asserted phrase's source tokens, averaged over
acceptable edit groups and then examples. Prefix, group, special and padding
tokens remain excluded. A fixed weight of 1.0 is added to all three arms; the
consistency arm alone also has the existing weight-0.5 fact/operation JS term.
No weight search. Keep 800 steps, 16 pairs/batch, seed 4, rank 16, lr 2e-4,
evaluation every 100 and earliest best complete-edit accuracy on ties.

Compare each arm against its completed ungrounded readout counterpart, the
span-only editor, incumbent, nearest-cue baseline and frozen instruction model.
Ordinary augmentation versus augmentation plus consistency remains the primary
incremental contrast. Attention accuracy is a diagnostic of this auxiliary
task, not proof of a faithful explanation or of factual correctness.
First run allocated masking/gradient/feature-isolation tests and full checkpoint
reload parity on the capped compatibility data. Only then run the complete
experiment. A candidate must exceed **420/720** validation before the still-closed
v3 confirmation is considered. A later confirmation must include all matched
arms and frozen practical controls; neither exposed v1 nor v2 becomes fresh.

Supervised attention has prior art: Mi, Wang and Ittycheriah (2016),
*Supervised Attentions for Neural Machine Translation*, arXiv:1608.00112v1,
introduce alignment supervision alongside the task objective. This experiment
tests constructed role evidence for a fact-preserving editor, not first invention
of attention supervision. Primary PDF and hash are in the campaign literature
artifacts.

Grounding completes at **388/720 original, 384/720 augmentation, 383/720
consistency**, all selected at step 100. It improves the weaker ungrounded
readout, but remains below 420/720 nearest-cue; consistency adds no gain.
Final training role loss is about 0.0084, while the selected checkpoints place
their top context token inside the asserted role on only 4.72%, 17.22% and 17.92%
of validation rows. Fresh v3 remains closed.

## Value-independent source encoding

Next isolate the numerical literal from the neural language decision. Before
tokenization, replace the one recognized numeral with the encoder's existing
`[MASK]` token. Keep currency/scale/ordinal markers and every surrounding word.
Translate token offsets back to the original source, so legal groups and the
executor still reference the **complete original value, decimal digits and
identifier zeros**. No target or template determines the replacement.
This tests a possible nuisance feature; the failed grounding experiment alone
does not prove that memorizing numeral spellings caused the scope failure.

Use `--context-attention --grounding-weight 1.0 --mask-number` on the identical
v2 data, with the same 800-step three-arm recipe, parameter count and initial
weights. The completed grounded, unmasked run is the direct control. No new
data or loss weights. All five prior practical/frozen controls remain visible.
Masking changes only encoder inputs; the supported source lattice is unchanged.
For value/leading-zero pairs with otherwise identical legal operation/group
sets, assert identical encoded features and operation logits in evaluation,
while the executed fact records follow the known mutation. Context interventions
must still change features. This is structural value invariance, not learned
arithmetic or evidence that all source facts are understood correctly.

Compatibility must verify source-offset alignment, factual zero preservation,
real-tokenizer feature invariance, complete checkpoints and exact reloads.
Keep original/augmentation/consistency matched and retain the >420/720 fresh
admission gate. Removing information can hurt genuine format-dependent choices;
do not promote without broader grouping/format and cross-task evidence.
Numeral abstraction is established: the existing retrieval bank's
`written_form` already normalizes numeric values. The proposed change applies
that separation to neural edit scoring with original-source execution; it is
not a first-invention claim for masking or placeholders.

## Positional shortcut audit

Inspection of the **already exposed v2 construction** suggests that validation
always mentions the asserted role last. Before interpreting the running masking
experiment, evaluate fixed first-role and last-role controls using the existing
nearest-cue lexicon and the same source executor. No targets enter either
decision; report all clauses and the already exposed v2 confirmation separately.
Also count gold role positions as a dataset audit. Do not open the still-closed
v3 examples. If a constant positional rule saturates validation, the old 420/720
admission gate is insufficient and must not trigger fresh confirmation. Preserve
old measurements; develop a separately versioned balanced-order diagnostic and
training protocol before a later admission decision.

## Balanced role order, specified before its predictions

The source-only last-role control scores 720/720 on exposed v2 validation; the
first-role control scores 560/720 on exposed v2 confirmation. The previous
>420/720 admission criterion is therefore suspended, including for the masked
editor and frozen Sarvam control. Those scores do not establish scope learning.
The original artifacts and historical log entries remain intact.

`context_order_v1` pairs every v2 **training/validation** example with a clause
rewrite that moves the asserted role from first to last or vice versa. Targets,
numeral spelling and within-pair intervention stay fixed. No confirmation rows
are read. Counts: 2,880 training pairs / 5,760 rows and 720 validation pairs /
1,440 rows, from 1,440 and 360 original parents respectively. These are constructed
semantic rewrites, not human-rated grammar or additional independent families.
Asserted role order is balanced within each language/kind/base-clause block.

First run `order_probe --run FROZEN_OUT --source-data-dir V2_DIR --target-pairs
ORDER_VALIDATION --out NEW_OUT` on the frozen masked editor. Require original
validation reload parity, identical as-written features/picks/logits after ID
remapping, unchanged runtime/base weights, and exact parent-to-rewrite binding.
Report both orientations, six base clauses, all original numerical relations,
first/last/nearest controls and the fixed task-trained incumbent. This is a
development diagnostic on exposed parents, never a fresh confirmation claim.

Then repeat the same masked, grounded 800-step three-arm recipe on balanced
training, after a 30-step GPU compatibility check. Architecture, seed, losses,
selection, parameter count and augmented-arm exposure stay matched; only the
development data changes. Caps select whole parents (both views). This measures
the effect of the balanced training distribution, not a new attention method.
Report intervals over 360 parents and six base clauses; never treat 720 rewritten
pairs or twelve orientation blocks as independent observations.

Fresh v3 remains closed. A candidate must beat the strongest fixed control on
this balanced validation and exceed the 50% positional controls in **both** order
orientations before any later admission decision. Inspect each language/clause
block and cross-task formats; aggregate performance alone is insufficient. A
positive consistency effect still requires comparison with ordinary augmentation,
and selected-development gains require a separately frozen confirmation plan.

`program_order prepare --pairs ORDER_VALIDATION --parent-validation V2_VALIDATION
--out NEW_DATA` uses the **unchanged** `program_choice` prompt, source-based plan
shuffle and strict response parser on both order views. `program_order score`
keeps the original inference/hash/runtime checks and adds parent/base-clause
reporting. Use the already compatible Sarvam-M stack (BF16/eager, batch 8, greedy,
max_new 96, seed 4) on all 1,440 rows. Compare as-written choices with the previous
720-row run after remapping IDs, and report any batching-related differences.
There is no fitting, prompt change, judgment supervision or fresh confirmation.

## Joint instruction-feature editor, specified before its predictions

Balanced MuRIL training reaches 1,320/1,440 in every arm; all remaining errors
are QUANTITY in the English "although the form asks ... actually gives ..."
clause, in both orders. Changing role order now changes zero decisions. Extra
order-consistency would therefore not directly address this observed failure.
Cross-task v1 remains 432/720, with all money/ordinal cases failing. Frozen Sarvam
gets 1,388/1,440 under balanced evaluation. This motivates a stronger semantic
representation and joint grouping/context training, not more positional tuning.

`program_residual --numeric-data-dir V1 --context-data-dir ORDER --out NEW_OUT`
tests a **frozen Sarvam backbone with a trained residual edit scorer**. Reuse
the source-only instruction prompt and shuffled legal programs. Append an
assistant JSON prefix, require indices 0–9 to be distinct one-token continuations,
and extract the final hidden state plus its actual LM-head index logits. The
conditional-prefix policy is a separate frozen baseline from full JSON decoding;
neither may be silently substituted for the other. No inference label metadata.

The new scorer is a rank-4 two-layer linear residual over the hidden state, with
zero output initialization. It initially reproduces the frozen index logits
exactly; only this small residual is trained. No dropout and no backbone update.
Features are cached once from source text. Record full model/tokenizer/input
hashes, compare body/head extraction against a normal full forward, retain all
source plans, and test poisoned metadata. Heavy feature tensors stay in the
owned run's `out/cache/`; their hashes and source metadata are pulled normally.
This is a prototype for choosing source-referenced edits, not learned arithmetic.

Joint inputs: original mechanical v1 training/validation plus balanced context
training/validation, with globally disjoint stems and no confirmation access.
Each 16-pair update takes eight pairs from each task. Original repeats the
original in the second slot; augmentation and consistency use identical pairs,
initial states, schedules and exposure. All use exact edit CE; consistency adds
0.5 times mean fact/operation JS. Spoken strings are never consistency targets.
Rank 4, lr 2e-4, AdamW decay .01, 800 steps, 5% warmup, seed 4, evaluation every
100 steps; choose earliest best **mean of the two task accuracies**, including
the frozen step-zero checkpoint. Report each task separately, with ordinary
family intervals for v1 and 360-parent/six-clause intervals for context.

Before full feature extraction/training, run 30-step compatibility, four
training/two validation parents per language/kind cell, four pairs/update and
feature batch eight. Verify real tokenizer index alignment, frozen-forward
parity, source-feature independence, finite residual gradients, matched initial
logits, complete legal predictions and exact saved-head reloads. A selected
step-zero head is no training gain. Account for expensive backbone prefill
separately from cheap cached-head training; no audio-latency or memory-saving
claim for the full deployed system. Fresh v3 remains closed under its failed gate.

The low-rank residual and zero output initialization have established prior art:
Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models*,
[arXiv:2106.09685v1](https://arxiv.org/abs/2106.09685v1). This experiment applies
that form only to the conditional program logits with a frozen feature extractor.
Any contribution must come from source-bound grouping/fact objectives and
measured generalization, not a claim to have invented low-rank adaptation.

Full-run comparison also retains the existing source-syntax MONEY/ORDINAL
priority as a fixed postprocessor on both frozen and trained program choices:
prefer the longest complete legal currency/ordinal group when one exists,
otherwise keep the program choice. This policy is the existing straightforward
fix, uses no targets, and is frozen before full predictions. Keep raw and fixed
results separate, include the legacy incumbent, and never attribute a symbolic
fix's effect to the learned residual. The primary loss ablation stays identical
ordinary augmentation versus augmentation plus consistency.

Full joint run `editor_residual_full_01` / 189967 completes in 1,042 seconds:

| Policy | Raw numeric /720 | Numeric with same fixes /720 | Context /1,440 |
|---|---:|---:|---:|
| Frozen prefix | 622 | 657 | 1,405 |
| Original-only residual | 688 | 720 | 1,425 |
| Augmentation residual | 689 | 720 | 1,425 |
| Consistency residual | 689 | 720 | 1,426 |

Original/augmentation/consistency select steps 800/500/700, including step zero.
All source/checkpoint/exposure/selection/reload audits pass. Consistency adds
one context case, with parent interval spanning zero. All 31 raw numerical
errors are MONEY grouping and remain evidence against unaided learned grouping;
the fixed learned policy still exceeds fixed prefix by 63 cases. Context gain
over prefix is 21 cases, but its six-clause interval spans zero. Hindi loses one
case; all fourteen remaining errors occur in as-written order. See the complete
run's `joint_audit_v1/report.json`, `integrity_audit_v1.json`, `errors_v1.jsonl`.

## Residual confirmation protocol, before fresh predictions

Freeze all three selected residual heads and the unchanged exact executor/fixes,
source features, training data, large-model files and inference sources. Admit
only a complete audited run whose fixed learned policies beat the strongest
fixed balanced-context control, retain at least the strongest fixed numeric
accuracy, and exceed 50% in both context orientations. The joint run passes this
development gate; statistical generalization remains unconfirmed.

The existing constructed `context_confirmation_v3` contains 360 paired
interventions, twelve new clauses and numerical stems excluded from all v1/v2
splits. Its confirmation SHA is
`93bb732fc252a6dd074b89cf22c3fe8842d25dcf2fc0734ea2b8bc5afe3cd0f4`.
Its train/validation files are old v2 copies, not the joint run's input files.
Pin its manifest and confirmation hash without inspecting examples. Do not use
the old MuRIL confirmation loader for this new architecture.

Before opening confirmation, an allocated validation-only compatibility run
must recompute every one of the 2,160 joint validation source features and
reproduce all frozen-prefix and selected-head logits/choices. Verify the actual
backbone/tokenizer hashes and source encoding equality, with no fitting. The
final allocation repeats these checks, then opens the complete fresh set once.
Keep all arms and controls, with no checkpoint/prompt/threshold tuning after
opening. Reuse the original greedy JSON control and frozen legacy tagger.

Primary effect: consistency minus ordinary augmentation, separately for raw and
same-fixed policies. Secondary comparisons: each learned policy versus the
same frozen prefix, full JSON decoder and fixed incumbent. Report absolute
fact/group/operation accuracy, both-correct pairs, relationship consistency,
language/clause slices, paired-family and twelve-clause intervals. Include
first/last/nearest controls and asserted-role-position strata: the new clause
inventory is not order-balanced, so a single aggregate cannot establish order
robustness. This checks new constructed context clauses only; it does not
confirm fresh numerical formats, lexical stem–suffix edits, natural-corpus
quality or human pronunciation. Original corpus holdout stays closed.

`program_confirm freeze` implements that contract from `--run`, the actual
joint `--numeric-data-dir`/`--context-data-dir`, `--joint-report`, existing
`--json-control`/`--incumbent-control` configurations, a public MuRIL
`--encoder-control` configuration (only its encoder config is used by the
incumbent), and `--confirmation-manifest`. The new `--out` stores exact copied
control metadata and a source/head/input-bound `contract.json` without reading
confirmation examples.

`program_confirm run --frozen FREEZE --run TRAIN_OUT --numeric-data-dir V1
--context-data-dir ORDER --validation-only --out NEW_OUT` verifies all 2,160
real hidden states, prefix logits and selected-head predictions. It rejects any
confirmation path. After this compatibility succeeds, the final command omits
`--validation-only` and supplies `--confirmation-pairs FRESH_V3`; it repeats full
validation checks before opening those bytes. Heavy source features stay under
the owned output's `cache/` folders; every pulled manifest binds their hashes.

## Edit-choice order diagnostic, before its predictions

The residual has one output per displayed edit index. On the exposed joint
validation inputs only, rotate every legal-choice list by one place and relabel
its indices, leaving source text, language and the complete legal edit set
unchanged. Every candidate moves; no random search or checkpoint tuning. This
tests sensitivity to presentation order. Frozen heads, source repairs and the
prefix control remain unchanged. Fresh confirmation continues under its
original frozen protocol and is not an input to this diagnostic.

`program_permutation` first requires identity request preparation to reproduce
all saved validation encodings and checks real canonical hidden states/logits
on an aligned eight-row batch per task/language. Then it extracts rotated
features and runs all frozen heads. Report raw/fixed accuracy and semantic
decision agreement based on fact records, operations and source groups, ignoring
menu indices and equivalent spoken-form styles. Reuse numeric-family and
context-parent/base-clause intervals; no newly trained model or fresh-set claim.

## Simple operation-offset control, specified before fitting

The residual improves the fresh constructed context score, but a smaller
adjustment to the frozen scores might explain part of that gain. Fit two
restricted controls on exactly the same augmented training rows: five global
operation offsets, or fifteen requested-language/operation offsets. They see
only frozen prefix logits, the source-derived legal operations and requested
language. No hidden states or new grouping features. Zero offsets reproduce
the frozen policy exactly; all ordinary source-syntax fixes remain shared.

Optimize full-training multi-positive edit CE, with numeric and context tasks
weighted equally, plus `1e-4 * mean(offset**2)`. Use deterministic float64
L-BFGS, at most 200 iterations with strong-Wolfe search; require finite objective
and gradient norm at most 1e-5. This small convex control receives a converged
fit rather than the neural head's fixed-step optimizer. Use no consistency loss.
Compare both fits and frozen zero on the same raw two-task validation macro,
retaining zero and the earlier variant on ties. Report every variant and the
three original residual policies with raw/fixed task scores, not just the winner.

Only after both fits/validation selection are saved and frozen may the control
use the completed v3 run's cached scores. That evaluation is an explicitly
**post hoc control on already exposed confirmation**, not another fresh test.
It may explain or limit the architectural attribution of the original result;
it cannot retroactively turn v3 into an unseen set for this new control. The
original natural-corpus holdout remains closed. No backbone needs loading for
this cached-score fit; its deployment would still require the large encoder.

The completed `editor_bias_01` / 189981 uses 54 allocated seconds. Both tensor
tests pass; global/language fits converge in 19/32 iterations with maximum
gradients 6.27e-8/6.10e-8. Validation selects language offsets. Global/language
raw numeric counts are 637/639 out of 720 (fixed 666/668), context 1,414/1,424
out of 1,440. After freezing both fits, exposed v3 gives 598/604 out of 720,
below original/augmentation/consistency residuals 666/665/669. Every additive
logit, legal argmax, source fix, selection, freeze file and reported interval
independently reproduces exactly. Simple operation preferences do not explain
the whole residual improvement; this later v3 comparison remains post hoc.

## Candidate group readout, specified before fitting

Question: does explicitly scoring each legal operation/group reduce the index
head's 31 raw MONEY-group errors while retaining its context decisions? Keep
the already audited Sarvam source features, prefix logits, exact source lattice
and executor unchanged. This is a representation ablation on exposed joint
development data, not a new natural-language or pronunciation benchmark.

Each candidate has eleven binary features: five operation indicators, three
relative start positions (-2/-1/0 atoms from the numeral), and three exclusive
end positions (1/2/3 atoms from it). COPY has its operation indicator only.
No target, exact value, currency label, text template or menu index enters this
descriptor. A shared rank-four scorer adds
`descriptor @ (up(down(hidden)) + bias)` to the original candidate logit.
Zero `up` and `bias` preserve the frozen policy exactly. With 5,120-dimensional
hidden states this has **20,535 parameters**, versus the index head's 20,520.
Reordering descriptors and corresponding base logits at a fixed hidden state
must reorder scores exactly. The original prompt still contains a choice list,
so this property alone does not establish end-to-end order invariance.

Use the same original/ordinary-augmentation/consistency arms, seed 4, 800 steps,
16 pairs per step split equally between tasks, AdamW 2e-4/decay .01, 5% warmup,
no dropout and .5 fact/op JS only in the consistency arm. Preserve the original
paired exposure, source-only encoding, acceptable-fact supervision and step-zero
checkpoint. Select the earliest best raw equal-task validation accuracy every
100 steps. Report every arm, raw/fixed group/fact/operation accuracy and parent/
clause uncertainty. Do not use displayed indices or spoken-string identity as
the consistency target.

Fit a **33-parameter language-specific descriptor-offset control** on all of the
same augmented training rows, without hidden features or consistency. Its
multi-positive CE gives each task half the weight, plus fixed 1e-4 mean-square
ridge; float64 L-BFGS/strong-Wolfe, at most 200 iterations and maximum gradient
<=1e-5. This controls for a simple learned boundary preference. It receives no
validation tuning; compare its complete raw/fixed predictions with the frozen
prefix and both old/new readouts.

First run allocated tensor checks plus a capped 30-step compatibility job,
including exact source bindings, real cached-prefix parity, nonzero scorer
permutation equivariance, padding gradients and complete selected reloads.
Only then run the unchanged full protocol, sizing the reservation from measured
cost. The full candidate for further confirmation must improve raw numeric
accuracy beyond the old 689/720 and the descriptor-offset control, while
retaining at least 1,426/1,440 context and 720/720 with the same numeric fixes.
An incremental consistency claim separately requires superiority to matched
ordinary augmentation. V3 is already exposed and is not an input to this run;
the original natural-corpus holdout remains closed. Covering-grammar candidate
ranking and shared/bilinear scoring are prior art, not claimed inventions.

The implementation is `program_group --run INDEX_TRAIN_OUT --numeric-data-dir V1
--context-data-dir ORDER --out NEW_OUT`. For compatibility only, add `--steps 30
--eval-every 10 --cap-train-per-cell 2 --cap-validation-per-cell 2`; this retains
30 numeric and 60 context training pairs and the same validation pair counts.
The full run omits these overrides. Heavy frozen tensors stay in the original
owned cache; the new feature manifest binds it plus all 10,320 descriptor rows.
Its module tests include three CPU source/checkpoint cases and three allocated
tensor cases; run the two existing multi-positive-loss tensor tests alongside them.

Compatibility `editor_group_compat_01` / 189982 passes the original seven checks,
then stops when the generic immutable dataset writer refuses to replace an
earlier selected checkpoint. The original 25-second failed run is preserved.
Only selected, unfrozen training predictions now use atomic checkpoint
replacement; dataset/final artifact writing stays immutable. The added CPU
regression permits advancing a checkpoint and rejects replacement after freeze.

After a separately diagnosed stale-archive retry, `editor_group_compat_03` /
189988 passes in 32 allocated seconds: eight tests, all 888 executed source
files, all 10,320 source descriptors, common initialization, full selected-logit
reloads and independent report/interval checks. Short-run scores remain
compatibility-only. The unchanged full 800-step experiment requests 220 seconds,
using measured cached-head throughput plus audit/full-report overhead and the
cluster's 1.25 scheduling margin. The campaign now checks uploaded archive bytes
and actual extracted sources before execution.

Full `editor_group_full_01` / 189994 completes in 136 seconds. All three arms
give **720/720 raw numeric** and **1,434/1,440 context**, selecting steps
700/800/800. The index consistency head gives 689/1,426; the converged descriptor
offset control gives 668/1,424. Source fixes do not change the new head's scores.
All 31 raw amount-group misses are corrected; context has eleven fixes and
three regressions against the old consistency head. Its six-clause interval
against that head crosses zero. Augmentation/consistency have identical selected
programs and zero paired differences on both tasks. Complete source, snapshot,
history, exposure, selection, reload and report audits pass. This is development
evidence, not fresh generalization or a regularizer benefit.

## Frozen group readout under rotated prompts, before its predictions

The new shared readout is equivariant to candidate reordering at fixed hidden
states, but actual prompt rotation also changes the frozen backbone features.
Use the previously verified `editor_permutation_01` cache (one-place rotation,
all 2,160 development rows) to measure this effect on the three newly frozen
group heads and the 33-parameter descriptor control. No training or selection;
v3 and original-corpus confirmation are not inputs.

`program_group_order --group-run GROUP_OUT --index-run INDEX_OUT --rotated-run
ROTATED_OUT --numeric-data-dir V1 --context-data-dir ORDER --out NEW_OUT` first
checks complete model/source/data freezes, full training histories/exposure,
then reproduces all 2,160 canonical predictions/logits for all five policies
(prefix, three group arms, descriptor offsets). Only after parity does it read
the old rotated tensors. Check their hashes, model identity, every source/plan/
request binding and frozen-prefix parity with the old rotation run.

Report raw/fixed rotated results against unchanged index heads, descriptor
offsets and matched augmentation; additionally report each frozen policy's
change from canonical order and semantic agreement on facts/operations/source
groups. Use the same numerical-family and context-parent/base-clause intervals.
Equivalent spoken styles and changed display indices are not errors. This is
an exposed-development robustness diagnostic, not fresh confirmation. All heavy
features are reused read-only; the backbone is still needed at deployment.

Completed `editor_group_order_01` / 190008 uses 77 seconds. All five canonical
policies reproduce all 2,160 logits exactly; source/cache/argmax/report audits
pass. Rotated group original/augmentation/consistency are all **720/720 raw
numeric**, with identical numerical semantics to canonical order. Context is
**1,430/1,433/1,433**, versus rotated index 1,417/1,418/1,418. The augmented group
heads change eleven context decisions and lose one success net; their context
advantage's six-clause interval still crosses zero. Primary consistency effect
remains zero. This does not turn the exposed development diagnostic into a
fresh test.

The next study starts from the immutable model-only bundle
`freezes/editor_group_policies_v1`, policy SHA
`3fc9bbcf7d7c56bf9a00d48a441cf7924282b9b4f2b2c054b95d83a372a097e6`.
It binds seven trained policies and 46 policy files, exact source/runtime/model
identities and both primary contrasts. Confirmation construction and the actual
inference/data contract must be specified next; no new data is bound yet.
## Preregistered new confirmation: `group_confirmation_v1`

This protocol is recorded **before constructing the new cases or running any
model on them**. All seven learned policies were frozen first in
`freezes/editor_group_policies_v1`: policy SHA
`3fc9bbcf7d7c56bf9a00d48a441cf7924282b9b4f2b2c054b95d83a372a097e6`,
46-file inventory SHA
`76ac7be78a910cd2748bfa168d12141dd866d877f8447864edb451992dc3fdea`.
There is no further fitting, checkpoint selection, prompt change or adjustment
of source repairs. Earlier constructed confirmations, including v3, are exposed
and cannot serve as independent confirmation again. The natural-corpus held-out
600 spans remain unopened.

- **Numeric cohort:** 360 pairs / 720 rows, three languages, five existing kinds
  (money, identifier, simple role change, quantity, ordinal), 24 families per
  language/kind. New source frames, stems and format combinations remain inside
  the existing one-anchor parser; no parser extension or unsupported-case
  filtering is permitted. Six money layouts combine ISO/native/symbol currency,
  currency before/after the amount, full scale names (including million),
  three-decimal coefficients, native digits/NBSP, and Western/Indian comma
  grouping. All four currencies appear in each layout/language. Quantity cases
  include new plain/leading-zero/grouped/native integers and scaled coefficients;
  identifiers preserve added zeros through ASCII/native digits and wrappers;
  ordinals use correct English suffixes, Hindi `वीं` and Tamil `வது`.
- **Context cohort:** 360 pairs / 720 rows, four new filled-versus-blank field
  clauses in each language, thirty families per clause. Five mutation types
  (role swap, identifier zero, quantity zero, identifier value, quantity value)
  occur six times each; role-swap direction is balanced. Two clauses put the
  asserted role first and two last. Placing the numeral before/after the role
  clauses makes nearest-cue correctness independently balanced. Exact source-only
  first/last/nearest controls must each score 360/720, and 120/240 per language,
  before inference. Role swaps retain the same source-word multiset. Alternate
  native/ASCII digits for Hindi/Tamil; English retains an ASCII control.
- **Exclusions/oracle:** seed 4 through `rng_for`; deterministic stems from
  500001..899999. Exclude every numeral fingerprint in all already constructed
  v1/v2/order/v3 splits, verifying their manifests first. Fold decimal digits and
  remove separators/insignificant leading zeros **only for exclusion**, never for
  identifier execution. Before/after fingerprints must also be disjoint across
  new families. Reject only documented exclusion collisions, never model errors.
  Exact `Fraction` records, currency, operation and source spans are constructed
  independently; runtime plans are used solely to assert coverage. Check both
  absolute targets and mechanical relations. No model judge or output-string gold.
- **Primary comparisons:** candidate-group consistency minus candidate-group
  ordinary augmentation (same training exposure); candidate-group augmentation
  minus index-head augmentation (representation). Retain all three frozen arms
  for both heads, frozen prefix, the 33-parameter descriptor-offset control,
  unchanged source fixes, and legacy-incumbent controls. Full-JSON frozen Sarvam
  is an additional control if run under its already fixed prompt/protocol.
  Report numeric and context separately, raw and repaired, with all errors and
  exact family-level pair correctness/semantic consistency. Use paired family
  bootstrap intervals and coarser language/format or clause block intervals;
  the small number of template blocks limits inference. Do not select a winning
  arm on confirmation or use a favorable language/format subset.
- **Execution gate:** bind the immutable new manifests, this constructor and the
  actual inference implementation to the model-only freeze before new model
  predictions. Check complete assets/runtime/library hashes and reproduce all
  2,160 real validation hidden states/prefix logits and every frozen head/control
  prediction before opening confirmation examples in the GPU job. A separate
  validation-only run must accept no confirmation path. Cached head timings do
  not represent deployment latency; retain backbone memory/time.

This is constructed mechanical generalization, not natural-corpus coverage,
human linguistic validation, stem–suffix lexical editing, speech preference or
streaming evidence. Multiple equivalent spoken forms remain acceptable.

**Construction completed before model inference:** clean constructor `8e01f26`,
manifest SHA `a73aa52da817db74ab2b16e14fedfb34bc85499b47f73bc6eeff2960bd2dddcf`.
Numeric SHA `b54f278e8c5e05c9e34b579982aec04fa915c648b135154249f0f63016b0153c`;
context SHA `61514274f8cc153e9c8610e98ab23d5e7a9e5ea2bb33a497aa5c4d2ee6e4577c`.
Both have 360 pairs / 720 rows; 6,600 old numeral fingerprints excluded, zero
construction rejections. First/last/nearest each 360/720 overall, 120/240 in every
language. Six constructor tests pass; full local checks 1,342 passed / 22 skipped,
sole known Tamil WFST reference failure; renderer exit 0. No model predictions,
original-corpus access or human labels were used during construction.

`program_group_confirm freeze` copies the seven-policy bundle and old JSON/
incumbent/encoder controls into a new immutable contract, binding the new manifest
and actual inference/report sources without reading cohort examples. `run` takes
`--contract-sha`, both original joint training runs/data directories and a new
output. First use `--validation-only` with no fresh/verification path; it requires
zero feature/logit difference on all 2,160 validation rows for eight policies
(17,280 policy-row checks). Final `--confirmation-dir ... --verification ...`
requires that successful same-contract validation allocation and repeats all
checks before opening fresh bytes. No fresh compatibility subset is used. Keep
all three group and index arms, descriptor offsets, prefix, unchanged fixes,
full-JSON Sarvam and legacy MuRIL controls. Actual new-tokenizer metadata poisoning
checks cover every cohort/language/kind cell. Reports additionally pool translated
clauses into four structural blocks; language/format block intervals keep row
weights rather than treating unequal formats as equal-sized cohorts.

Inference/report implementation checks: seven focused tests pass; full suite
**1,349 passed / 22 skipped**, sole existing Tamil WFST reference failure,
renderer exit 0. Existing trained policy files and original control/runtime
sources verify unchanged. Dataset upload uses content checks plus independent
remote SHA verification on all three files; no model has evaluated the new
cohorts at this checkpoint.

## Consistency sensitivity diagnostic (before inspecting group confirmation)

Question: do the current mechanical interventions actually distinguish an
incorrect source group, such as reading the coefficient while omitting its scale?
`consistency_sensitivity` will use only the already exposed v1 numeric and
balanced-order context train/validation files, plus audited frozen index-head
validation predictions. No new confirmation path, fitting or model generation.

Enumerate the unchanged complete legal plan sets. A pair of one-hot predictions
has exactly zero fact and operation/group JS when both projection-category IDs
agree. Count correct, COPY and incorrect non-COPY solutions separately; in
particular count pairs whose operations are correct but source groups are wrong.
For saved model choices, classify whether an erroneous pair belongs to that
zero-loss set. This describes the deterministic limit of the objective, **not
the actual soft-distribution JS of a trained model** or a new accuracy result.

As a fixed algebraic probe, compare `2.500 cr -> 7.500 cr` (value ratio 3) with
`2.500 cr -> 25.000 million` (same exact value), for money and quantity in all
three languages. Targets come from the stated arithmetic, not the candidate
parser. Check whether omitting the scale remains a zero-loss solution. These
small examples test the intervention's diagnostic power only; they are not
training data or an independent confirmation suite. Any subsequent training
needs its own preregistered matched augmentation/consistency experiment.

The two algebraic regression checks pass, including the remaining wrong-type
solution for money (rescaling is not a universal remedy). Full required checks:
**1,351 passed / 22 skipped**, sole known Tamil WFST reference failure; renderer
exit 0. The diagnostic runs on CPU without importing tensor libraries.

## Completed new group confirmation and next context control

`editor_group_confirm_01` / **190023**, `edd86d5`, F0 / **647 s** of 900 s
requested. Contract **`e6846d5d54b1337abbdf911a3a28a94e053695b30feeb5d45239a4b607acb9f8`**.
The separate verification 190022 and final allocation both reproduce all 2,160
real validation features and 17,280 policy-row logits exactly before fresh
inference. Complete independent output/control/cache/report audits pass.

| Frozen policy | Numeric raw /720 | Numeric same fixes /720 | Context /720 |
|---|---:|---:|---:|
| Sarvam prefix | 664 | 695 | 421 |
| Sarvam full JSON | 669 | — | 414 |
| Descriptor offsets | 706 | 706 | 417 |
| Index original | 689 | 717 | 456 |
| Index augmentation | 686 | 717 | 446 |
| Index consistency | 693 | 717 | 459 |
| Group original | 718 | 718 | 455 |
| Group augmentation | 718 | 718 | 455 |
| Group consistency | 718 | 718 | 450 |
| Legacy incumbent with fixes | — | 610 | 333 |

Primary raw numeric representation gain **+32 / +4.444 pp**, family CI
[+2.778,+6.111], language/format CI [+2.217,+7.165], structural-format CI
[+1.119,+9.000] pp. With fixes, the one-case difference has CI [-0.417,+0.694]
pp. All new amount, ordinal and scaled-quantity groups are correct; two English
quantities are misread as identifiers. The learned grouping result generalizes,
while the repaired practical comparison remains close.

Context representation gain +9 has intervals crossing zero. Consistency loses
five cases, with no positive evidence over ordinary augmentation. Group
augmentation's 455/720 accuracy and 171/360 both-correct pairs expose weak binding
of the numeral to the filled field. Its 247/360 relation-consistent pairs cannot
substitute for absolute correctness. First/last/nearest controls each give
360/720. All 265 augmentation errors are operation/type errors, not source-group
errors. Union across the three group arms: 283 source failures, saved with all
plans and per-arm membership and added as WC-113–WC-395. This set is **exposed
development from now on**, not fresh for later methods.

The separate loss audit confirms exact wrong-edit symmetries, but only two of
27 errored index-consistency numeric pairs and none of fourteen context pairs
fall into that zero-one-hot-loss set. Same-value scale interventions remain a
testable, narrow hypothesis; they do not explain the main new context failure.

**Next preregistered diagnostic:** compare the available frozen open Qwen3.5
4B and 9B backbones under the **unchanged legal-edit JSON prompt**, greedy one
response, seed 4, eager bfloat16, batch eight, 96 output tokens, no thinking or
source truncation. Use all four exposed cohorts: old numeric/order validation
(720/1,440 rows) and now-exposed group numeric/context (720/720), **3,600 rows**.
This tests whether context binding is limited by the current backbone/readout
before designing another learned representation. These models select programs;
their outputs are scored mechanically and are not judge labels or supervision.

Prepare immutable source-only requests and separate target/reference files;
retain existing Sarvam prefix, group/index augmentation, and full-JSON controls
where available. A whole-family/parent compatibility cap of one per language/
kind gives 150 requests, for loading/format/memory/time only. Both backbones must
receive complete evaluation if compatible; do not choose a model on the pilot.
Report all responses, invalid JSON as an unresolved COPY, and raw/fixed scores
without repairing invalid responses. Retain actual loaded parameters, memory and
generation time. These are **post hoc development controls**; no new held-out or
novel trained-editor claim is permitted from them. Any adopted backbone needs
a new frozen confirmation design and the same matched augmentation ablation.

Implementation: `backbone_control prepare|infer|score`. Full runs pin the prepared
manifest checksum and require the completed same-model compatibility run's exact
model/library/decode configuration. The exposed cohorts retain family and both
language/structural block intervals; old order views retain parent clustering.
The 4B weights are present. The advertised 9B directory contains configuration
and tokenizer files only, but bounded shared-cache discovery found its complete
HF snapshot `c202236235762e1c871ad0ccb60c8ee5ba337b9a`. The campaign asset history
records the corrected path; allocated inference fingerprints all four shards.
Historical run manifests remain unchanged. Do not select on pilot accuracy.

**Scoring correction after compatibility:** both GPU pilots completed, but the
original `backbone_control score` indexed a `Path` when loading reference files.
No score output or full GPU submission was produced by that failed controller.
Use eval `pronunciation_editor.backbone_report --data DATA --run RUN_OUT --out
SCORED`; it preserves the scoring protocol with that path access corrected and
records its own source checksum. Keep the original inference module byte-identical
so pilot, data, model and full-inference freezes remain valid. `backbone_cycle`
now imports the corrected CPU scorer; a complete-cohort regression covers the
failure. This changes neither predictions nor the predeclared admission policy.

`backbone_cycle` completes the two already submitted pilots and their two
predeclared full controls when standard-queue capacity becomes available. Run
from an isolated clean, detached worktree with a pinned snapshot and explicit
campaign/data/output paths. One process lock prevents duplicate controllers.
It polls owned jobs every 45 seconds, pulls complete outputs, verifies and scores
each cohort, and admits full inference only after its successful compatibility
allocation. There is no accuracy threshold. Walltime uses measured pilot
generation scaled by 24 plus twice the observed fixed overhead (covering the
extra model-hash pass), then a 1.25 margin rounded up to ten seconds. Existing
full-run records are reconciled rather than resubmitted. Runtime failures stop
that model's arm; ambiguous submissions require review. Automatic logbook
entries report complete mechanical scores/resources as exposed development,
with no novel-training, fresh-confirmation or listening claim. The cycle ends
after these two full runs, preserving artifacts and a resumable status record.


## Complete 4B control and 9B asset relocation

4B full **190111 F0 / 395 s**, `bbdbb02`, all 3,600 valid responses. Old numeric
**561/720 raw, 638 fixed**; old balanced context **895/1,440**; exposed numeric
**541/720 raw, 642 fixed**; exposed field context **377/720**. Current learned
augmentation is 720/1,434/718/455. The 4B control is weaker on every cohort.
Exposed context is -10.833 pp versus the learned editor, with negative family,
language-clause and structural-clause intervals. All four structural blocks
regress. Its 9.980 GB peak / 325.879 s generation / 4.206B parameters lower memory
but do not preserve quality. Complete source/request/raw/fixed/report audit passes;
1,226 raw errors are retained (178 corrected by shared fixes, no new errors).

9B full **190113 F1 / 18 s** stopped before inference. The strict file guard
rejects HF snapshot symlinks resolving into adjacent blobs; `config.json` itself
still matches the original pilot SHA. A complete dereferenced copy is now under
our owned assets directory. All nine metadata files match; the next allocated
150-row compatibility run must match every original weight hash and every
response before full evaluation. The model path changes, while model bytes,
prompt, data, decoding and the no-score-selection protocol stay fixed. Preserve
the failed run and the now-absent local controller's last state. Do not rerun 4B.

## Preregistered numeral-value diagnostic

**Question:** do numeral values and leading-zero patterns distract program
selection from an explicitly asserted role? The completed group editor and 4B
control make opposite but substantial identifier/quantity errors. Earlier
MuRIL masking did not solve context binding; this is a controlled diagnostic of
the frozen instruction models, not a claim that masking is new or sufficient.

Use the exact four exposed cohorts and whole-family/parent pilot subsets in
`backbone_full_v1` and `backbone_compat_v1`. Compare two prompts per source:

- `surface`: the original source and candidate source snippets.
- `masked`: replace only the single numerical atom with `<NUM>` in the source
  and candidate snippets. Keep currency, scale, ordinal suffixes and all other
  context. Execute the selected plan against the original source afterwards.

Both variants use the **same** instructions and relative group boundaries,
without absolute character offsets. Both shuffle the same legal candidates
with seed 4 keyed by the numeral-free source and reading language. Consequently
the primary masked-minus-surface contrast changes only numeral visibility;
comparison with the historical prompt additionally changes menu layout/order
and must be reported separately. Targets, facts, provenance and mutation labels
never enter model messages. The unmasked legal plans retain exact arithmetic,
currency and identifier zeros for the unchanged executor.

Before inference, audit every pair for message identity under value/zero
mutations when the candidate structures are unchanged, and for changed messages
under context-role mutations. Report ineligible pairs rather than pretending
that changed candidate availability is an invariant. Retain separate requests
for every source/variant; do not collapse repeated masked prompts or force
their generated decisions to agree.

Run both available backbones, **Sarvam-M and Qwen3.5 4B**, without new training.
Each gets a 300-request compatibility run, then all 7,200 requests if loading,
format bindings and resources are compatible. Pilot accuracy cannot select a
model or prompt variant. Keep the existing greedy, eager bfloat16, batch-eight,
96-token, no-thinking protocol and the model's established tokenizer setting.
Pin model, tokenizer, library and inference sources from each successful pilot
before its full run. Request measured walltime with a 1.25 margin.

**Primary outcome:** complete fact/operation/group accuracy for masked versus
surface on the exposed field-context cohort, with family, language-clause and
structural-clause intervals. Report all four cohorts, both raw and shared-fix
policies, invalid responses, both-correct pairs, value/zero invariance, role-flip
accuracy, memory and generation time. Compare against the frozen learned group
augmentation arm; canonical full-JSON results are secondary references where
already available. Invalid responses remain unresolved even with syntax fixes.
Every observed failure remains auditable. A positive development diagnostic
would justify a separately specified learned-head experiment; it would not
establish fresh generalization, a novel masking method, or improved audio.
No original corpus holdout, lexical test data or new confirmation is opened.

Both diagnostic packs are staged and checksum-verified: compatibility
`5e579ad8abf3001d361492a60bdcb84a5458e603336d81b95d4576b908862cda`, full
`eca6bbbfb4ccb33530b33f37fce0299edde5fb465bb6ae1cb767240da1ea94a1`.
The exhaustive audit retains 1,408 invariant-eligible pairs, 360 visible context
interventions and 32 English ordinal-suffix changes outside the identity claim.
Input diversity is explicit: masked old/exposed context has **24 distinct model
messages per cohort**, with zero overlap between the cohorts; masked old/exposed
numeric has 69/109. Surface messages remain unique per source. Repeated numeral
families are not independent clause structures: retain the predeclared coarse
source-block intervals and the small number of blocks even if family intervals
look strong. `diagnostics/value_binding_input_diversity_v1.json` records this
before full inference; do not deduplicate responses or force their agreement.
Pilots **190221** (4B, 130 s requested) and **190222** (Sarvam, 190 s) use
`82ae05e`. Sixteen new checks pass; full suite 1,377 passed / 22 skipped with the
known Tamil WFST reference failure, renderer exit 0. Full inference must use each
pilot's own successful configuration and measured timing, without accuracy gates.

`value_binding_cycle` monitors exactly these two pilots and the corresponding
`editor_value4b_full_01` / `editor_value_sarvam_full_01` runs. It uses a pinned,
clean detached worktree, explicit campaign/data/logbook paths and one controller
lock. Poll every 45 seconds; admit full inference only after successful complete
compatibility and binding checks. Request 1.25 × (24 × pilot generation + twice
observed fixed overhead), rounded up to ten seconds. Reconcile existing run IDs;
never duplicate an ambiguous submission or automatically retry a failed GPU
allocation. Pull/score complete outputs and append one idempotent logbook record
per run. Stop after both arms complete or fail. Interpretation, independent
output audits and wrong-case review still follow the collected results. The
historical backbone controller and all hash-frozen inference sources stay intact.

## Completed canonical 9B control

Owned-asset compatibility **190205 F0 / 89 s**, `1effa48`, exactly replays all
150 original pilot responses and every model/config/tokenizer/library hash.
Full **190209 F0 / 487 s** of 660 s requested, `bbdbb02`, produces 3,600 valid
responses. Results, in old numeric / old context / exposed numeric / exposed
context order: **568/720, 824/1,440, 549/720, 355/720** raw; shared fixes give
**610, 824, 615, 355**. Current group augmentation gives **720, 1,434, 718, 455**.
The 9B model is not a quality-preserving replacement either.

Exposed context is **-100 / -13.889 pp** versus group augmentation, family CI
[-20.139,-7.639], language-clause CI [-23.333,-3.194], structural-clause CI
[-19.861,-7.639] pp. All four structural blocks regress. Even versus frozen
Sarvam JSON, context loses 59 / 8.194 pp, family CI [-13.333,-3.056] pp.
Exposed numerical shared-fix difference is -103 / -14.306 pp, family CI
[-17.083,-11.389] pp. Actual generation **362.402 s**, peak **19.427 GB**,
**8,953,803,264** parameters. This establishes neither a cheaper equivalent nor
a general ranking of model families.

All 7,200 raw/fixed edits and every reference report are independently audited.
All 1,304 raw-error rows are retained; 108 are repaired by shared syntax fixes,
with no regressions. Of these, 621 exactly match earlier 4B cases and now name
both controls; 683 distinct additional failures are WC-1622–WC-2304. Numerical
and context misses remain separate from formatting: there are no invalid JSON
responses, but 23 exposed-context and 44 old-context decisions validly choose
COPY. Original failed allocation 190113 and all historical controller logs stay
intact. Both preregistered canonical backbone controls are now complete.

## Post hoc audit of equivalent executed outputs

Inspection of the exposed numeric errors found two index-augmentation plans
that omit a native scale word from their edit group but leave that word intact
in the source. Their complete rendered text exactly equals the accepted full
group's literal realization. Their planned fact/group is incomplete, but calling
the spoken text factually wrong would conflate two different measurements.

Audit every frozen reference and completed control on the four exposed cohorts.
Recompute the existing complete-program outcome without changing it. Separately
test whether a failed program produces exactly one of the independently targeted
legal plan's accepted literal or expanded realizations. This equality is only a
**sufficient positive equivalence check**: a nonmatch is not proof that another
spoken form is wrong, and the existing fact/operation/group acceptance continues
to admit its already allowed forms. Do not replace factual evaluation with
single-reference string matching, fit new targets, or rewrite frozen reports.

Retain exact row IDs, source, selected/target plans and output strings. Report
complete-program counts, additional proven equivalent executions and their
union separately. Qualify representation gains with this result. Retire entries
from the spoken-error list only when both documented raw/fixed outputs are
proven equivalent; retain the incomplete-program evidence in immutable artifacts
and the logbook. Human pronunciation/naturalness remains unmeasured.

Completed visibility and equivalence audits, 2026-11-18:

| Cohort | 4B surface → masked | Sarvam surface → masked |
|---|---:|---:|
| Old numeric /720, raw (fixed) | 613 (688) → 604 (684) | 676 (720) → 678 (720) |
| Old balanced context /1440 | 769 → 963 | 1366 → 1260 |
| Exposed numeric /720, raw (fixed) | 584 (648) → 548 (642) | 670 (715) → 692 (716) |
| Exposed field context /720 | 376 → 424 | 398 → 390 |

Full jobs 190233/190234 completed with every 7,200 response valid and all 14,400
raw/fixed predictions per model independently audited. Full report replay,
including every clustered interval, is byte-identical. The primary context
contrast is +6.67 pp for 4B but the four-structure interval is [-6.81,+15.28] pp;
Sarvam is -1.11 pp with interval [-5.83,+2.50]. Both stay below the group editor's
455/720. Masking is not promoted as a context solution. All 288 eligible exposed
context value/zero pairs agree within each masked policy, but both-correct
counts remain 168/288 (4B) and 156/288 (Sarvam). Across numeral families, three
identical-message groups give different 4B decisions (150 rows); none do for
Sarvam. Cause is unestablished; no responses were deduplicated or forced to agree.

`diagnostics/execution_equivalence_v2` adds positive execution proofs, only on
exposed numeric: index augmentation 686+2=688, group augmentation 718+0=718;
with shared fixes these are **719 versus 718**. Thus the +32 complete-program
grouping difference is +30 under this conservative execution union; it is not
32 proven speech fixes, nor a practical win after fixes. Canonical 4B/9B fixed
counts become 648/619. Visibility 4B surface/masked fixed counts become 655/654;
Sarvam becomes 717/720. The last result is a small post hoc numerical advantage,
with substantially weaker context accuracy; it does not justify selecting a
router on these exposed rows. All original metrics remain intact. Seven spoken
error entries were retired on exact positive proof, and 25 visibility policy-row
failures were excluded from that list for the same reason. Other alternatives
may still be acceptable: failure of this sufficient test is not a listening verdict.

## Next learned readout: source tokens versus a wide final-state head

Preregistered before implementation, new feature extraction or fitting,
2026-11-18. **Question:** does a candidate-conditioned readout of individual frozen
instruction-model source tokens improve context binding over a comparably sized
readout of the final prefix state? The prior MuRIL attention experiment was
negative; attention, pointers and executable edit selection have prior art.
This is an empirical representation ablation, not a novel attention mechanism.

Keep frozen Sarvam-M, the canonical unmasked `program_choice` prompt and menu
order, source-derived legal plans, exact executor, and original mechanical
numeric / balanced-context training and validation. No changed prompt, hidden
gold features, new supervised examples, exposed field examples for fitting, or
base-model updates. Reuse the 8,160 training rows and 2,160 validation rows;
report numerical-program accuracy separately from accepted execution equivalence.

- **Wide final-state control:** existing `group_program` at rank 256, with
  1,313,547 trainable parameters for hidden size 5,120. This controls parameter
  count, not identical function class or expressivity.
- **Source-token head:** width 128; independent bias-free key and value
  projections from 5,120 dimensions, a query from the existing 11 operation/group
  descriptors, scaled dot-product attention over source tokens, scalar output
  projection and 11 descriptor biases. Add this correction to the same frozen
  index logit. There are 1,312,267 parameters (within 0.1% of the control).
  Zero output weights/biases preserve the frozen policy at step zero. No free
  menu-index parameters, numerical-value features or annotated grounding masks.

The source mask includes the entire raw-source JSON value in the actual serialized
chat, located by tokenizer offsets; it excludes instructions, candidate-menu
copies and target metadata. Boundary tokens may include JSON punctuation. Audit
Unicode/escaped strings, offset coverage, candidate permutation equivariance,
padding invariance, real forward/LM-head parity, finite gradients and exact
zero-initialization. Fail rather than truncate or silently use a fallback mask.
The frozen causal token representations may contain preceding menu context;
they are not claimed to be an independent bidirectional source encoder.

For **each** architecture run original, ordinary augmentation and augmentation
plus consistency: six learned arms, with identical initialization within each
architecture. Reuse 800 steps, 16 pairs per step (eight per task), AdamW 2e-4,
weight decay .01, 5% warmup, seed 4, gradient clipping 1, no dropout, and the
unchanged .5 × mean fact/operation JS term. Original duplicates its first slot;
the other arms receive identical counterfactual examples and batches. Select
earliest best equal-task validation accuracy, including step zero, every 100
steps. Keep all six arms, irrespective of which appears best.

First run an allocated compatibility experiment with train/validation cell caps
2/1, 30 steps and evaluation every 10. It must pass actual tokenizer/offset,
tensor/gradient, unchanged canonical-prefix and checkpoint reload checks. Full
extraction uses the old batch size/order and must reproduce all historical
final-state features and logits before training. Compatibility subsets can use
different padding batches; compare their extraction against the original forward
on those exact batches rather than claim historical bit parity across batches.
Freeze every full head and input/runtime/model binding before a separate exposed
transfer allocation. Transfer reproduces old validation, then evaluates every
head on the complete already-exposed numeric and field-context cohorts.

Primary architecture contrast: source-token augmentation minus wide-final-state
augmentation on exposed field context, with family, 12 language-clause and four
structural-clause intervals. Primary consistency contrast: source-token
consistency minus its augmentation arm. Report all six arms against the frozen
rank-four group editor, raw and shared-fix numerical/context metrics, execution
equivalence, paired correctness, operation/group errors, parameters, memory and
measured extraction/training time. A promising development result requires
positive context differences across all three clustering choices against both
the wide control and rank-four reference, without lower numerical execution
accuracy. This is a gate for separately frozen fresh testing, not a significance
claim from repeatedly inspected development data. Fresh formats/clauses/stems
require a later preregistered set constructed after all policies are frozen.
No original corpus holdout, speech preference or human-listening result is used.

Implementation entry point: `python -m frontend.experiments.pronunciation_editor.program_source
--index-run OLD_RESIDUAL_OUT --group-run OLD_GROUP_OUT --numeric-data-dir NUMERIC
--context-data-dir BALANCED_CONTEXT --out NEW_OUT [--compat]`. Run only on allocated
CUDA. Compatibility fixes caps at 2/1 and steps/evaluation at 30/10; the default
fixes the full 800/100 recipe. The same source/candidate descriptors and old prefix
are verified for every row. Actual forward checks cover every source-spec/language
cell. Caches contain bfloat16 source states with explicit padding masks; their
SHA and complete source encodings are bound to all six head freezes. Existing
training/inference modules remain unmodified. Local offset tests run without
Torch; tensor/gradient tests in `test_source_program` run in the allocation.

Compatibility **190351 F0 /179 s** (260 s requested), `29bc792`, passes all seven
checks, all270 source bindings, six actual forward comparisons and540 exact
selected-head reloads. Raw/fixed reference and learned rows, every report and
interval replay exactly. Source cache max40 tokens /110,592,000 bytes; prefill
34.555 s, peak48.018 GB; six short head runs total5.892 s. Full request2,050 s is
sized from these measurements (`source_program_full_walltime_v1.json`). Both
architectures and all arms advance; no pilot score selects the experiment.

Full training **`editor_source_full_01` /190373 F0**, standard /one A100, completed
from `6274928` in **1,194 s** (2,050 s requested). Its unchanged runtime sources
match the compatible snapshot. All 10,320 historical final states/logits match
exactly before fitting, and all 12,960 selected-head validation rows replay with
zero logit difference. Independent CPU auditing reproduces every report,
interval, prediction, error and execution-equivalence proof.

All wide arms select step700 and score **720/720 numerical, 1,438/1,440 context**;
the rank-four augmentation control is720/1,434. Both wide context errors are
Hindi quantities mistaken for identifiers in the as-written form clause.
All source-token arms select **step0**, retaining frozen-prefix622/720 numerical
(657 with fixes) and1,405/1,440 context. The augmentation head's context score
falls825→547 from step100→800 while its numerical score reaches720. This is a
negative result for the tested attention recipe; it does not establish that
source tokens are intrinsically unusable. No selected arm shows an incremental
consistency gain. These selected-validation results do not establish transfer.

Prefill781.561 s, peak48.043 GB; source cache4,227,072,000 bytes, maximum40 tokens.
The six cached head loops total169.307 s. Archive
`4cb61c968592d73bdabe5f88c4684deffa1bdc4eca6dda8490ddc2ce7fec8270` is verified.
The controller submitted the separate transfer **190418** from `6b66cf1`,
1,070 s requested from measured full-run timing; all six heads remain included.

`program_source_transfer` is the separate frozen inference path. It checks all
six completed full freezes and reproduces the entire actual validation cache,
including source tokens, masks and descriptors, then all selected logits. It
restores the historical padded source width only with invisible masked positions
so head reduction shapes remain the same. Only after this gate does it open the
complete already-exposed pack, run every head, and check frozen-prefix parity.
It admits no pilot checkpoint, fitting or accuracy-based policy selection.

The fixed development gate requires positive source-augmentation context
contrasts against both wide augmentation and rank-four group augmentation under
all three clustering choices. Numerical positive execution counts must be at
least both controls' counts for **both raw and shared-fix** policies. This is an
observed-count guard, not a formal noninferiority test or population inference.
Consistency's context contrast is reported separately. Passing can justify
separately frozen fresh testing; it cannot establish new confirmation by itself.

Eval `source_report` audits/replays complete training artifacts without loading
the remote tensor cache locally. The pinned `source_cycle` monitors only190373
and a single `editor_source_transfer_01`, using full runtime success and complete
audit as admission, never scores. It derives transfer walltime from measured
prefill/head/total time, includes two validation/inference feature passes plus a
reporting allowance, and applies1.25 margin. One lock, exact commands and immutable
run IDs reject ambiguous submissions or changed inputs. Both run reports append
the owning logbook; completed failures stop the controller without retry.
GPU transfer first runs the additional cache-replay and report/gate tests.

## Supervision-completeness diagnostic (no fitting)

Preregistered before enumerating alternatives,2026-11-18. **Question:** how often
on the unchanged original train/validation data does canonical program supervision
exclude another legal source edit whose default full output exactly equals an
already accepted literal or expanded realization? Selected-output equivalence
already exposed this issue on numerical confirmation; this diagnostic measures
its prevalence in the complete old training lattice, without inspecting any new
confirmation or modifying an active experiment.

Enumerate all legal programs on every numeric/context training and validation
row. Retain canonical positives, additional default-literal execution proofs,
and alternate-style-only proofs separately; only the default-literal category
can qualify the currently emitted output. Report every split, language and kind,
including whether the alternative changes operation, fact record or group.
Nonmatches remain unverified, not spoken-error labels. Keep row-level source,
plans, target realization sets and all data/runtime hashes. This is a complete
finite-data audit, not a sample-based quality estimate or automatically generated
training supervision. Neither current labels, active training, frozen selection
nor the announced transfer changes. A later objective experiment would need a
separate preregistration and matched ordinary-augmentation/consistency arms.

Completed CPU audit `diagnostics/lattice_equivalence_v1`: all10,320 source rows,
32,316 legal programs and280 additional positive execution proofs independently
verified against unchanged files. Numeric training has **256/2,400 rows (10.67%)**
with276 additional default-output-equivalent plans: all240 native-currency-after
rows contribute260 alternatives, and16 English ordinal rows contribute16.
Numeric validation has four alternatives in720 rows, all English ordinal suffix
compositions (14011th,14013th,65211th,65213th). Both context splits have zero.
All280 extra plans differ in operation, fact record and group; none qualifies
only by changing the candidate's output style. For example, expanding the number
in `2.5 लाख रुपये` can preserve the copied currency, while cardinal `eleven`
followed by untouched `th` yields the same `eleventh` as the ordinal executor.
The canonical target is valid but is not always the only valid edit. This finite
coverage result supplies neither new labels nor a causal explanation for the
context-attention regression. Focused tests cover native currency/scale copying,
ordinal suffix composition and unverified nonmatching forms.

## Execution-equivalent supervision ablation

Preregistered2026-11-18 after the complete lattice audit, before implementing or
fitting this objective. The queued source-token/wide transfer remains unchanged.
**Question:** does admitting conservatively proven alternative edits improve
generalization, and does consistency need to identify those alternatives before
comparing fact/operation distributions? This is an objective ablation on the
established rank-four head, not another architecture search or a new claim for
learning from execution. Neural Symbolic Machines (Liang et al.,2017,
arXiv1611.00020v4) and Guu et al.'s *From Language to Programs* (arXiv1704.07926)
are relevant prior art for execution supervision and marginal program likelihood.

Inputs remain the complete old2,400 numerical /5,760 context training rows and
720/1,440 validation rows, with the same hash-verified frozen Sarvam final-state
cache, prompt, legal candidates, source descriptors and exact executor. Fix the
rank-four20,535-parameter head independently of the pending wide-head transfer.
Use seed4,800 steps,16 pairs (eight per task), AdamW2e-4/.01,5% warmup, clip1,
no dropout, and the original identical augmentation schedule. Original-only
arms duplicate the first pair slot. Every arm starts at the same zero residual.

For each source, canonical targets stay valid. Add a candidate only when its
**default emitted full text** equals an accepted literal or expanded canonical
execution. Nonmatching forms remain unverified; expanded-only candidate matches
are insufficient. The CE objective is negative log probability mass on the
admitted set. In the new consistency variant, only those positively verified
candidates share the canonical fact/operation/group signature in a **loss-only**
view. Their actual plans, emitted text, source bounds and neural inputs never
change. Keep the ordinary fact/operation JS for every other candidate. This is
target-informed supervision, not a target-free inference semantic parser.

Run and retain all seven fixed arms:

| Arm | Positive targets | Consistency projection |
|---|---|---|
| canonical_original | canonical programs | none |
| canonical_augmentation | canonical programs | none |
| canonical_consistency | canonical programs | existing fact/operation JS |
| execution_original | canonical plus proven alternatives | none |
| execution_augmentation | canonical plus proven alternatives | none |
| execution_consistency_legacy | canonical plus proven alternatives | existing fact/operation JS |
| execution_consistency | canonical plus proven alternatives | positive-equivalence quotient, then the same JS |

Consistency retains weight0.5 on the mean fact/operation JS. The legacy-projection
control separates expanded CE supervision from the projection change. All seven
use the **same** validation criterion: earliest best equal-task positive execution
union accuracy, including step0, every100 steps. Keep canonical-program accuracy
and log-probability mass on accepted programs alongside this criterion. This
common selection rule differs from historical canonical-only selection; the
new matched canonical arms are the primary controls. Do not select an arm from
compatibility scores or the pending unrelated transfer.

Before fitting, enumerate positive-program combinations for every old pair.
Record how often existing JS penalizes two accepted executions and verify the
new projection removes exactly that conflict. Also report unresolved zero-loss
combinations outside the proven-positive set: this change does not claim to
eliminate wrong-but-consistent solutions. Check candidate permutations, preserved
actual plans/features, finite gradients and checkpoint replay in a fixed30-step
compatibility allocation (train/validation caps2/1, evaluation10). Full training
follows successful integrity checks, regardless of pilot accuracy, with measured
walltime sizing and all seven freezes before separate exposed inference.

Primary CE contrast: execution_augmentation versus canonical_augmentation.
Primary consistency contrast: execution_consistency versus execution_augmentation;
the legacy-projection arm isolates the projection's effect. Report every arm,
raw/shared-fix canonical scores and positive execution union, matched family and
language/format-or-clause/structural intervals, and measured compute. The already
exposed numeric and field-context cohorts are development diagnostics only.
A promising development result needs a positive union gain in either task under
all three clusterings, without lower observed union counts in either task for
raw **or** shared-fix policies versus the corresponding augmented control. This
count guard is not formal noninferiority. Any fresh confirmation, new formats,
lexical pronunciation or listening claim requires its own later frozen design.

Implementation: `program_execution --index-run INDEX_OUT --group-run GROUP_OUT
--numeric-data-dir NUMERIC --context-data-dir CONTEXT --out NEW_OUT [--compat]`.
The fixed canonical controls additionally verify complete historical canonical
validation trajectories; when the common positive-union criterion selects the
same step, their saved logits must reproduce the historical rank-four head.
Every chosen checkpoint is reloaded before freezing. `execution_objective_report`
independently checks canonical request ordering, emitted-program flags, positive
execution proofs and accepted-set score mass, including coarse source blocks.

CPU sensitivity audit `diagnostics/execution_supervision_v1` is complete and
independently verified. The existing projections conflict on**296** pairs of
accepted program choices across**128/1,200** numerical training pairs; numerical
validation contributes four choice conflicts across two pairs. Both fact and
operation projections conflict in every such combination. The new loss-only
quotient removes all300 conflicts across the old splits. It leaves**10,858**
unverified outside-positive combinations with zero one-hot consistency loss,
unchanged; it is not a general cure for consistent wrong answers. No model soft
loss or new quality result is inferred. All10,320 positive target sets agree
with the independently audited complete-lattice proofs. Seven local checks pass;
three tensor checks remain for the compatibility allocation. Full local suite:
1,404 passed /30 skipped, plus the existing Tamil WFST cardinal mismatch.

Primary-source copies of Liang et al.1611.00020v4 and Guu et al.1704.07926v1,
their URLs, PDF/text hashes and metadata are archived in
`literature/execution_supervision`. Guu et al. explicitly optimize probability
mass over programs with correct executions and discuss spurious programs. That
supports treating the CE change as an established objective, while separately
testing whether fact/operation consistency should share positive edit classes.

Compatibility **`editor_execution_compat_01` /190459**, snapshot **`2074ba7`**,
is submitted on standard /one A100 with**160 s requested**. Verified uploaded
archive`565a87643b8076bc347b17d32dc3c358082af54ee714a35995eb1777e80eefa9`.
It first runs all ten unit/tensor checks, then all seven fixed short recipes.
Both this job and the independent source-head transfer190418 are queued at this
update. Do not duplicate them or change either frozen runtime.

The separate `execution_training_audit` checks complete run/archive/head freezes,
positive targets, loss-only signatures, source features/descriptors, schedule,
all selected argmaxes and common positive-union checkpoint selection. It also
checks step-zero statistics and historical canonical-control reproduction, then
recomputes every report, interval and JSONL prediction/proof/error. This local
audit does not reload remote heavy tensor caches.

`execution_cycle` advances exactly190459 to`editor_execution_full_01` after
successful runtime and audit checks, without an accuracy gate. It uses a clean
pinned worktree, fixed commands, single controller lock, shared logbook lock and
measured walltime scaling. A submission-intent artifact prevents ambiguous
resubmission. Failures stop for review without retries. Full completion is
audited/logged and stops for interpretation/open-case review; exposed inference
still needs its separate frozen execution step. Six controller/auditor checks
pass locally; no new GPU quality result is claimed from this infrastructure.

## Completed source-attention / wide-head exposed transfer

`editor_source_transfer_01` /190418, snapshot `6b66cf1`, completes successfully:
1,070 s requested /546 s used on one A100. All2,160 actual validation feature
rows, including individual source tokens, reproduce the historical cache;
all12,960 selected-head validation predictions/logits match exactly. Independent
CPU replay reproduces both complete cohort reports, every interval, output and
positive execution proof. No fitting or new confirmation occurred.

| Frozen head | Exposed numerical complete programs /720 | Exposed context complete programs /720 |
|---|---|---|
| Small group augmentation | 718 | 455 |
| Wide original | 720 | 492 |
| Wide augmentation | 720 | 492 |
| Wide consistency | 720 | 487 |
| Source-token original /augmentation /consistency | 664 each | 421 each |

The source-token heads selected step0 and reproduce the frozen prefix. Numerical
positive execution union is665 raw /696 with fixes for them, versus720 both ways
for every wide arm. The repaired index reference has719 accepted numerical
outputs. Wide augmentation improves61 context cases and regresses24 relative to
the small group head: +37 /5.139 pp, family CI[+2.500,+7.917] pp. Language-block
CI[-0.417,+11.528] and structural-block CI[-1.111,+12.778] cross zero. Per-language
counts are190/147/155 for en/hi/ta, versus162/131/162: the aggregate gain includes
a seven-case Tamil regression. Wide consistency gains three and loses eight
versus ordinary augmentation; no incremental consistency benefit is established.
Both wide original and augmentation total492 but make different decisions.

The preregistered attention gate fails. The wide-head result is a development
signal on exposed sources, not a fresh-confirmation, listening or production
claim. Validation/exposed prefill take169.021 /119.314 s; peak allocations are
48.043 /48.197 GB, separate from audio latency. `interpretation_v1.json` binds
every failed-policy membership to existing/new open cases, positive execution
proofs or explicitly unverified spoken alternatives. Nineteen new identifier
cases are WC-3026–3044;31 distinct partial/group programs remain unverified
rather than being declared new pronunciation errors from string inequality.

## Frozen transfer of the seven objective arms

Preregistered 2026-11-18 while compatibility190459 is queued, before any full
objective training or exposed inference. After the unchanged training controller
finishes, evaluate **all seven full-run freezes**, irrespective of validation
ranking, on the existing `backbone_full_v1` exposed numerical and field-context
cohorts (360 pairs /720 rows each). Pin its complete manifest SHA
`4bae337044876f6b5bf24f8dc97a84e062bd439a8a64ca28e489cd46441acd83`.
These constructed cohorts have already been examined in earlier experiments;
this is a development comparison, never another fresh-confirmation result.

First independently audit the complete successful full training archive, all
seven targets/schedules/checkpoints and historical controls. Recompute all2,160
old validation prefix states, frozen logits and source-only descriptors using
the exact frozen Sarvam weights, tokenizer, library versions and prompt. Require
exact cache parity and exact selected-head output replay before reading the
exposed sources. The short training pilot cannot supply transfer heads. The
first allocated run may stop after this full validation-only check; it never
subsamples or selects heads by validation accuracy.

On both exposed cohorts, run all seven heads without fitting or checkpoint
selection. Retain the same frozen-prefix, historical group-augmentation and
index-augmentation references; verify frozen-prefix logits exactly and keep the
original incumbent-with-fixes comparison explicitly labeled as a repaired
reference. Preserve complete canonical program scores separately from sufficient
positive execution proofs, with identical source-syntax fixes applied to every
raw policy. Unverified alternate text is not a new pronunciation-error label.
Recompute the same seven preregistered objective contrasts, raw and with fixes,
including execution augmentation versus canonical augmentation, consistency
versus identical augmentation, and equivalence-aware versus legacy projection.
Report paired/family, language-block and structural-block intervals, source
slices, accepted-set probability mass and every failed edit. Retain effects on
both tasks; mixed results remain mixed rather than choosing a favorable metric.

Bind source packs, all heads, runtime files, actual features, predictions and
reports to hashes. A separate CPU replay must reconstruct the reports and proofs
from the saved source-bound predictions. Measure actual prefill time, peak GPU
memory and scheduler usage. This step changes neither architecture nor training
targets, opens no original-corpus holdout and produces no listening claim.

Implementation: `program_execution_transfer` takes `--run` (complete objective
training output), `--index-run`, `--group-run`, `--numeric-data-dir`,
`--context-data-dir`, `--out`, and either `--validation-only` or the pinned
`--exposed-data` /`--exposed-sha`. The validation-only mode rejects exposed data
arguments. Eval `execution_transfer_report` independently replays both cohorts
and all seven arms from saved predictions and frozen training. Four local
contract checks pass; one all-head CUDA loading/execution check runs in the
allocation before any inference.

A separate bounded `execution_transfer_cycle` may wait for the existing
training controller's complete successful full-run audit, then submit exactly
one `editor_execution_transfer_01`. It cannot submit training or retry a failed
run. Advancement depends on successful execution, complete frozen artifacts and
runtime checks, never accuracy. Before exposure, the allocation itself repeats
all2,160 actual validation features and all seven selected heads exactly.
Request `ceil10(1.25*(source_transfer_used + objective_full_non_head_seconds))`,
using completed190418 and measured full objective head loops; retain the timing
inputs. Run from a clean pinned worktree with one process lock, recorded
submission intent and the existing shared LOGBOOK lock. Wait for the previous
controller to finish collection before reading its audit; independently replay
the exposed output, log all arms, then stop for interpretation. No fresh test is
submitted by either controller.

## Descriptor capacity audit

Question, fixed before the audit: how many independent learned score differences
can the unchanged operation/group descriptors express? The rank256 head is a
product of two linear maps with only11 descriptor outputs. Its parameter count
need not equal the dimension of the decision space. Audit the existing complete
old train/validation descriptor cache using exact rational row reduction, then
subtract the COPY descriptor (a common score shift leaves every legal softmax
and argmax unchanged). Check source-only grammar witnesses in all three languages
against the observed descriptor inventory. Read no model weights, predictions,
gold targets or fresh inputs. Keep cache/runtime hashes and exact rank witnesses.

This is a representation-capacity diagnostic, not a compression accuracy result.
A smaller factorization may express the same scores in real arithmetic while
following a different optimizer trajectory. It neither establishes identical
floating-point inference nor removes the large frozen backbone. Any smaller-rank
training or compression comparison needs its own fixed protocol and measured
replay before quality or latency claims.

Completed `capacity_audit --run GROUP_OUT --out NEW_OUT` on the full10,320-row /
32,316-program cache: **nine distinct descriptors, raw rank8, and rank7 after
subtracting COPY**. All have source grammar witnesses; `start:-2` is always zero.
Independent integer determinant certificates establish matching upper/lower
rank bounds without reusing the row-reduction implementation. The four relative
constraints are: no start-minus-two feature; equal start/end indicator sums;
one start per non-COPY operation; and zero sum of operation differences.

Consequently, a rank7 version of the same linear factorization can express every
wide-head score difference on this descriptor inventory in real arithmetic:
**35,928 parameters versus1,313,547**. A direct map to seven independent relative
scores would use35,847. This does not establish equal learned quality: the
rank256 parameterization changes initialization and optimization, and actual
floating-point replay has not been attempted. A matched rank7 control is now
motivated independently of quality-based rank search. The frozen Sarvam backbone
and its inference cost would remain. Artifacts and complete certificate are in
`diagnostics/descriptor_capacity_v1`; both local mathematical checks pass.

## Frozen learned-head compression replay

Preregistered 2026-11-18 before implementing the transform or reading any head
weights for compression. Test whether all three already-trained rank256 heads
from `editor_source_full_01` can use the same rank7 runtime without fitting.
Retain original, ordinary augmentation and consistency; choose neither an arm
nor a rank from replay quality. The complete source bundle is
`24eb6ed7d403eed040475be9b6b6243012080b702de2436f2ce44df0865757db`.
The preceding label-free capacity report is
`d2ce3b9f5030c8df2153261f36c2e7ad5eb65631656ad7dacf38ee136915bdde`;
its exact seven-dimensional relative descriptor basis determines the transform.

Let B be that report's seven-by-eleven rational reduced row echelon basis and J
its pivot columns. Set C to the eleven-by-seven coordinate injection at J, so
B C = I and every legal descriptor difference d relative to COPY satisfies
d C B = d. For a saved head `U D h + b`, form `D' = (B U) D` in float64 and
round once to float32, set `U' = C`, and retain the original float32 b. Execute
the unchanged `group_program.build(5120, rank=7)` in float32. This retains
35,928 parameters versus1,313,547, including the fixed up map. In exact
arithmetic its scores differ only by a common source-dependent shift. Absolute
logits need not match; relative logits, softmax and edit decisions are the
relevant comparisons. No distillation, optimization, quantization or new labels.

Use the audited historical prefix cache for all10,320 old train/validation
rows, plus the already-audited exposed cache from `editor_source_transfer_01`
for both720-row cohorts. Rebuild descriptors from the unchanged source plans
and require every difference to lie in the certified basis. Verify cache,
source, checkpoint, runtime and prior allocated-execution hashes. Before the
compact comparison, the original wide heads must reproduce every saved old
validation and exposed logit and plan exactly, using the original128-row
per-cohort batches. Training rows have no historical prediction reference and
are compared directly between the original and compact heads. The total is
11,760 distinct source rows per arm,35,280 paired decisions across all three.
This reuses previously recomputed actual backbone features; it is not another
fresh prefill or a new confirmation cohort.

Primary replay admission: **zero changed legal edit choices on every row and
arm**, and maximum absolute drift of logits relative to COPY at most **0.001**.
Report full unrounded drift, probability differences, decision margins and all
disagreements even on failure; do not tune the transform or tolerance afterward.
Re-execute source-bound plans to verify unchanged facts, groups and full spoken
text, with complete split/language totals. Positive admission preserves the
existing predictions, including their errors; it establishes no accuracy gain.
Store each compact checkpoint, exact basis certificate, original/compact
row-level logits and decisions, transformation/cache hashes, numerical checks
and a separate CPU reconstruction of all reported counts. The CPU audit does
not claim to reload GPU tensors. Synthetic tensor checks run in the allocation
before cached replay, with no skipped CUDA test accepted.

Submit one fixed `editor_compact_replay_01` on standard/one A100, initially
requesting170 seconds (`ceil10(1.25 * 136)`, from the completed cached three-head
group-training allocation). It loads no backbone and fits no parameters.
Record actual scheduler time and head artifact sizes. Do not claim end-to-end
speedup, streaming latency, removal of Sarvam or generalization beyond the
audited descriptor inventory. Keep the seven-arm execution-supervision jobs
and their pinned controllers unchanged. Any smaller-rank training, nonlinear
head or fresh confirmation requires a separate protocol.

Implementation: `program_compact --training-run SOURCE_FULL_OUT --transfer-run
SOURCE_TRANSFER_OUT --index-run INDEX_OUT --group-run GROUP_OUT --capacity-report
CAPACITY_JSON --numeric-data-dir NUMERIC --context-data-dir CONTEXT --exposed-data
BACKBONE_FULL_PACK --out NEW_OUT`. Tensor loading is refused outside an allocated
campaign job. `compact_report` in the eval experiment takes those same inputs,
replaces `--out` with a new audit JSON path, and adds `--run COMPRESSION_OUT`.
The independent audit reconstructs all18 comparison files, exact reference
replay, actual source-bound argmax executions, probability/margin/drift counts
and disagreements. It verifies checkpoint bytes and allocated transform
records without claiming a local tensor reload.

Submitted as190597, snapshot`04a9d14f92f341787bef93d64d012dd59bf9b466`,
archive`2ab827d4944d6a159fe3030c1be0d5ca94d998900edd0b77195d721aa95f142a`.
A bounded `compact_collect` may monitor only this existing allocation from a
clean pinned worktree, pull its outputs, run the independent CPU audit and append
the owning logbook under the shared lock. It submits no jobs, never retries a
failed allocation, retains failed admission as a completed negative result,
and stops after collection or audit/runtime failure. All eight compression
unit/tensor checks must pass without skips inside the allocation.
