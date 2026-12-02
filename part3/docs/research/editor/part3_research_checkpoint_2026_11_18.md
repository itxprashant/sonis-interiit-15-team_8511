# Part 3 research checkpoint: architecture, experiments and results

**Snapshot: 2026-11-18, 15:32 UTC.** This consolidates the research completed
before starting the newly authorized Tamil context-generalization direction.
The source branch is `member_c-retrieval-research`, with documentation starting
from commit `42c4f18`. Later job outcomes belong in the logbook and subsequent
updates; queued experiments below are not completed results.

**Jump to:** [Inference architecture](#3-complete-inference-architecture) · [Practical results](#5-practical-improvement-on-natural-text-validation) · [Learned and Tamil results](#6-learned-editor-results-on-the-common-constructed-cohorts) · [Experiment history](#7-research-history-including-negative-results-and-evaluation-repairs) · [Allocation inventory](#14-complete-campaign-allocation-inventory-at-this-checkpoint).

## 1. What has changed, and what has not

The work builds on the existing Part 3 repository. It reuses the numerical
readers, transliteration infrastructure, tagger controls, spelling-ranker
training experience, datasets and the cluster job infrastructure. It is not a
replacement implementation of the entire project.

There are three distinct deliverables:

1. **A practical source-preserving MONEY fallback.** This is a rule-based
   improvement evaluated with a calibrated model-judge proxy on natural-text
   validation spans. It raises the measured result from 542/600 to 562/600.
2. **An experimental learned numerical editor.** It learns which executable
   operation and source interval to select. The latest wide group heads reach
   720/720 on constructed numerical-format examples and 492/720 on constructed
   context examples. Tamil context remains a weakness, and an earlier index
   head is stronger on that language.
3. **Reproducible research infrastructure and diagnostics.** These include
   matched augmentation/consistency experiments, exact factual evaluation,
   source/checkpoint/cache audits, execution-equivalence corrections, immutable
   GPU snapshots, and bounded experiment continuation.

The production frontend still uses the original MuRIL-based tagging and reader
pipeline. The experimental editor is opt-in. No broad production replacement,
human listening improvement, learned streaming policy or general lexical
stem–suffix editor has been established.

## 2. Original system versus the experimental architecture

| Responsibility | Existing frontend | Experimental numerical editor |
|---|---|---|
| Input | Raw agent text | Source text with one numerical anchor and a supplied reading language |
| Context model | Trained MuRIL tagger and language labels | Frozen Sarvam-M instruction model |
| Learned output | Token/span types and reading language | Scores for legal operation/source-group candidates |
| Candidate construction | Span tags route to readers | Rules enumerate legal source-referenced edits |
| Numerical realization | Existing regex/WFST readers | Existing numerical readers behind an exact source-bound executor |
| Lexical pronunciation | Existing transliteration/spelling machinery | Not replaced by the numerical editor |
| Audio | Downstream TTS | Downstream TTS; no new acoustic model |
| Deployment | Existing default | Research prototype, not the default |

**The original system was already partly learned.** MuRIL has not disappeared
from the project. It remains in the default pipeline, earlier editor variants,
and experimental controls. The current Sarvam-based editor does not call MuRIL
to select its numerical edit; reading language is supplied to that experiment.

The architectural change is the **unit of prediction**: the new scorer chooses
an operation and its source group jointly, then executes that explicit choice.
It does not generate unrestricted replacement text. Comparing it with MuRIL
also changes the backbone and model capacity, so that comparison alone cannot
isolate the benefit of the edit representation.

## 3. Complete inference architecture

```mermaid
flowchart TD
    A["Source text + supplied en/hi/ta language"] --> B["Legal source edits: COPY / QUANTITY / DIGITS / MONEY / ORDINAL"]
    A --> C["Unchanged instruction prompt"]
    B --> C
    C --> D["Frozen Sarvam-M, 23.57B parameters"]
    D --> E["Final prefix state h: 5120 dimensions"]
    D --> F["Actual pretrained logits for legal plan indices"]
    B --> G["Operation + relative-boundary descriptors"]
    E --> H["Trained residual group scorer"]
    F --> H
    G --> H
    H --> I["Highest-scoring complete legal plan"]
    I --> J["Validate against the original source"]
    J --> K["Existing readers execute the selected fact"]
    K --> L["Spoken-form text; untouched text copied exactly"]
    L --> M["Existing downstream TTS"]
```

### 3.1 Legal edit representation

[`frontend/editor/facts.py`](../../../frontend/editor/facts.py) enumerates bounded
groups around the numerical anchor. Each plan stores its operation, absolute
source character bounds, relative group, source number, scale, currency when
applicable, and exact factual record.

| Operation | Interpretation | Factual representation |
|---|---|---|
| `COPY` | Leave the source unchanged | No resolved spoken numerical fact |
| `QUANTITY` | Read a numerical quantity | Exact rational numerator/denominator |
| `DIGITS` | Read an identifier digit by digit | Exact digit string, including leading zeros |
| `MONEY` | Read an amount with its currency/scale | Exact rational value plus currency |
| `ORDINAL` | Read an ordinal | Exact ordinal value |

For `₹2.5 cr`, candidate groups can cover the coefficient, coefficient plus
scale, currency plus coefficient, or the complete currency expression. The
complete MONEY record represents INR 25,000,000. A different legal choice can
still be wrong for the source's intended meaning.

For `0804`, an identifier record preserves`"0804"`; a quantity record is 804.
The model must use context to select the intended interpretation. Rules do not
decide that role for the learned editor.

### 3.2 Source-only prompt and frozen representation

[`program_choice.py`](../../../frontend/experiments/pronunciation_editor/program_choice.py)
builds the instruction prompt and deterministically shuffles the legal menu.
The model sees source text, reading language, and each candidate's index,
operation, character bounds and source substring. Gold targets, asserted-role
labels, mutation relations and template identities are not prompt inputs.

[`prefix_features.py`](../../../frontend/experiments/pronunciation_editor/prefix_features.py)
finds the actual shared token prefix immediately before the plan-index token in
the assistant JSON response. It verifies that indices 0–9 are distinct single
token continuations. It extracts the final 5,120-dimensional state and computes
the index logits using Sarvam's actual pretrained LM head. Inference chooses
among the 2–10 legal candidates without free-form generation.

The backbone is Sarvam-M, a Mistral causal language model with 40 layers and
**23,572,403,200 loaded parameters**. Its parameters remain frozen in all
completed Sarvam group-head experiments. New text still requires a backbone
forward pass; training caches do not remove that inference cost.

### 3.3 What the group scorer learns

[`frontend/editor/group_program.py`](../../../frontend/editor/group_program.py)
computes, for legal candidate i:

```text
s_i = pretrained_index_logit_i + phi_i^T (U D h + b)

h      : 5120-dimensional source/prompt representation
D      : 5120 -> rank
U      : rank -> 11
b      : 11 learned descriptor offsets
phi_i  : fixed source-derived descriptor for candidate i
```

The 11 descriptor entries are five operation indicators, three relative start
indicators (-2, -1, 0), and three relative end indicators (1, 2, 3). COPY has only its
operation indicator. Context determines the descriptor weights through h;
the correction is shared across equivalent operation/group descriptions rather
than attached to a particular menu position.

There is **no nonlinearity between D and U**. Training changes their weights
and b. The up map begins at zero, so step zero exactly reproduces the frozen
prefix policy. Neither arithmetic nor the numerical renderer is learned here.
The frozen representation still sees the menu, so permutation invariance is
not guaranteed merely by using shared candidate descriptors.

| Variant | Learned/stored head parameters | Status |
|---|---:|---|
| Earlier menu-index residual | 20,520 | Completed control; correction tied to output index |
| Candidate-group head, rank 4 | 20,535 | Completed matched training and formerly fresh confirmation |
| Candidate-group head, rank 256 | 1,313,547 | Completed training and exposed transfer |
| Source-token attention, width 128 | 1,312,267 | Completed negative result under the tested recipe |
| Projected group head, rank 7 | 35,928 stored parameters | Algebraic capacity proven; GPU compression replay queued |

The source-token variant uses candidate descriptors as attention queries over
the frozen tokens of the serialized source text. It learns key/value/query
maps and a zero-initialized output correction. All three selected source-token
checkpoints were step zero; its tested training recipe did not beat the frozen
policy. This is not evidence that every possible attention model must fail.

### 3.4 Exact execution and the boundary of its guarantees

The selected plan must be legal for the exact original source. The executor
uses rational arithmetic for quantities, exact strings for identifiers and
existing language-specific number readers. Text outside the chosen interval
is copied without changing its characters.

Examples of the intended behavior:

| Intervention | Required behavior |
|---|---|
| `₹2.5 cr` → `₹7.5 cr` | Change the amount while retaining INR, scale and surrounding text |
| Identifier `0804` →`00804` | Preserve the additional zero in the digit sequence |
| Same digits, identifier context → quantity context | Change the reading operation appropriately |
| Different acceptable verbalizations of the same fact | Permit alternatives; do not require identical output strings |

These guarantees are conditional on choosing the right plan. Selecting
QUANTITY for an identifier can erase meaningful leading zeros. Selecting a
short group can leave a currency or scale unresolved. A valid executable plan
is not automatically a semantically correct plan.

## 4. Training and evaluation protocol

### 4.1 Matched text-supervision arms

The established comparison uses original-only examples, ordinary augmentation,
and the same augmentation plus consistency. Original-only repeats the original
in the second batch slot; augmentation and consistency use the same original/
mutation pairs. Initialization, schedule and total training exposure are matched
within an architecture.

The group/source-head recipe uses seed 4, 800 updates, 16 pairs per update (eight
numeric and eight context), 32 supervised rows, AdamW learning rate 0.0002,
weight decay 0.01, 5% warmup, gradient clipping 1, and no dropout. Validation runs
at step zero and every 100 updates. Selection is the earliest checkpoint with
the best equal-task mean validation accuracy. These selected-validation scores
are development evidence.

For a candidate logit vector and accepted candidate set A:

```text
L_text = logsumexp(all legal logits) - logsumexp(logits in A)
L_total = L_text + 0.5 * (JS_facts + JS_operations_and_groups) / 2
```

The consistency term is used only in its declared arm. Fact probability mass
is aligned under the known mutation; operation/group mass is aligned under
the corresponding edit transformation. Rendered strings are not equality
targets. Correct absolute labels remain necessary: two wrong predictions can
be consistent with each other.

### 4.2 Datasets and denominators

| Dataset | Relevant size | What it measures / exposure status |
|---|---:|---|
| Natural reader validation | 600 spans | Model-judged practical-reader comparison; selected development data |
| Original natural reader holdout | 600 spans | Still unopened |
| Mechanical numerical v1 | 2,400 train rows; 720 validation rows | Source grouping, amount/ID/ordinal/value mutations |
| Balanced context-order development | 5,760 train rows; 1,440 validation rows | Opposite clause-order views; parent families must stay clustered |
| Complete frozen training/validation cache | 10,320 rows | Sum of the preceding two tasks' train and validation rows |
| Group-confirmation numerical cohort | 720 rows /360 pairs | New when first frozen evaluation opened it; now exposed development |
| Group-confirmation field-context cohort | 720 rows /360 pairs |240 rows per language; now exposed development |
| Dakshina inventory |55,000 words /123,607 pairs /210,568 attestations | Public Hindi/Tamil train/dev transliteration evidence; no new lexical model fitted |

The constructed labels come from the generator's explicit facts and mutations,
not from model judges or incumbent outputs. Their linguistic fluency and spoken
naturalness are not native-speaker gold. Earlier generated or inspected
confirmation cohorts cannot be called fresh tests for a later changed model.

### 4.3 Metrics and alternatives

**Complete-edit accuracy** requires the correct fact, operation and source
interval. Fact accuracy, operation accuracy, group accuracy, pairwise both-correct
rates and relation consistency are reported separately.

**Positive execution union** additionally recognizes a noncanonical plan when
its complete executed text exactly equals an accepted literal or expanded
execution. This is sufficient positive evidence. Failure to match those
strings leaves other spoken alternatives unverified; it does not prove a
pronunciation error. Frozen canonical scores are retained beside the corrected
positive counts.

Uncertainty is clustered by source/pair families and, where appropriate, by
language/clause and structural blocks. Changing the digits in one template does
not create an independent linguistic construction. Model-judge proxy accuracy,
mechanical edit accuracy and human listening quality must remain separate.

## 5. Practical improvement on natural-text validation

The source-preserving MONEY fallback reuses exact source content and existing
number primitives, with regex fallback for unsupported cases. This is the
clearest practical improvement, and it is **rule based**.

| Validation slice | Existing regex | Source-preserving fallback + regex | Change |
|---|---:|---:|---:|
| All 600 spans |542/600 (90.33%)|562/600 (93.67%)|+20; +3.33 percentage points |
| English 218 spans |207/218 (94.95%)|207/218 (94.95%)|0 |
| Hindi 186 spans |163/186 (87.63%)|175/186 (94.09%)|+12 |
| Tamil 196 spans |172/196 (87.76%)|180/196 (91.84%)|+8; +4.08 percentage points |

The 20 changes are fixes with no measured regressions under the calibrated
semantic-v3 proxy. Mean reply accuracy improves 3.28 points, with a reply-
clustered 95% interval of [+1.95, +4.70] points. Fresh composite calibration passes
537/540 after the existing guard, with zero false accepts and three remaining
false rejects. The raw judge alone fails its admission criterion.

These are selected-validation model judgments, not held-out or listening
confirmation. The Tamil 91.84% here and the Tamil context scores below have
different inputs and metrics; neither replaces the other.

Evidence: [joint proxy report](../../../outputs/retrieval_research/baselines/source_literal_v3/judged_report_v1.json),
[independent audit](../../../outputs/retrieval_research/baselines/source_literal_v3/judged_report_v1.audit.json),
and job `judge_source_v3_01` /189920, snapshot`0ad27dd8`.

## 6. Learned-editor results on the common constructed cohorts

### 6.1 Numerical formats and field context

Each column below contains 720 examples. These are complete-edit counts. The
group heads were frozen before their first confirmation; the later wide/source
heads reuse those now-exposed cohorts without fitting on them during transfer.

| Policy | Numerical complete edits | Context complete edits |
|---|---:|---:|
| Original task-trained MuRIL component + shared source fixes |610 (84.72%)|333 (46.25%)|
| Frozen Sarvam prefix |664 (92.22%)|421 (58.47%)|
| Index head: original |689 (95.69%)|456 (63.33%)|
| Index head: augmentation |686 (95.28%)|446 (61.94%)|
| Index head: consistency |693 (96.25%)|459 (63.75%)|
| Rank 4 group head: original |718 (99.72%)|455 (63.19%)|
| Rank 4 group head: augmentation |718 (99.72%)|455 (63.19%)|
| Rank 4 group head: consistency |718 (99.72%)|450 (62.50%)|
| Rank 256 group head: original |720 (100%)|492 (68.33%)|
| Rank 256 group head: augmentation |720 (100%)|492 (68.33%)|
| Rank 256 group head: consistency |720 (100%)|487 (67.64%)|
| Source-token attention: all three selected arms |664 (92.22%)|421 (58.47%)|

The MuRIL row uses the same supplied language and exact executor/control fixes
as this constructed comparison. It is not the end-to-end accuracy of the
original frontend. The Sarvam editor has a much larger backbone.

**Representation gain:** rank 4 group augmentation improves raw numerical
complete edits from 686 to 718 versus index augmentation: +32/+4.44 points.
The family, language/format and structural-format intervals are positive for
that frozen comparison. This supports a benefit from explicitly scoring
operation/group descriptions on those constructed formats.

**Execution-equivalence correction:** two raw index-augmentation outputs have
accepted whole-text executions despite noncanonical groups, so its positive
union is 688 rather than 686. Applying the same straightforward source fixes to
both models yields:

| Repaired policy | Canonical numerical programs | Positive execution union |
|---|---:|---:|
| Index augmentation + fixes |717/720|719/720|
| Rank 4 group augmentation + fixes |718/720|718/720|
| Rank 256 group augmentation + fixes |720/720|720/720|

The wide head's one-case margin over the strongest repaired index output is
not established practical superiority. The original +32 program-record gain
must not be presented as +32 additional acceptable spoken outputs over a strong
repaired system.

**Wider-head context gain:** wide augmentation versus rank 4 group augmentation
changes 61 errors to correct edits and 24 correct edits to errors: net +37/+5.14
points. The family interval is [+2.50, +7.92] points. Language-block
[-0.42, +11.53] and structural-block [-1.11, +12.78] intervals cross zero.
This is an exposed-development signal with limited construction coverage.

**Consistency:** the wide consistency arm loses five context cases versus its
matched augmentation arm, with intervals crossing zero. The earlier index
consistency arm has a higher count than index augmentation, but that does not
establish a consistent, representation-independent benefit. All matched arms,
including negative outcomes, remain in the reports.

Evidence: [first group confirmation](../../../outputs/retrieval_research/runs/editor_group_confirm_01/out/comparison.json)
and its [independent integrity audit](../../../outputs/retrieval_research/runs/editor_group_confirm_01/out/integrity_audit_v1.json);
[wide/source transfer](../../../outputs/retrieval_research/runs/editor_source_transfer_01/out/comparison.json)
and its [independent report audit](../../../outputs/retrieval_research/runs/editor_source_transfer_01/out/independent_transfer_audit_v1.json).

### 6.2 Language-specific context results

Every language column has 240 examples. Reading these columns separately is
essential: an overall improvement can conceal a Tamil regression.

| Policy | English /240 | Hindi /240 | Tamil /240 | Total /720 |
|---|---:|---:|---:|---:|
| MuRIL component + fixes |120|122|91 (37.92%)|333|
| Frozen Sarvam prefix |145|126|150 (62.50%)|421|
| Index original |153|131|172 (71.67%)|456|
| Index augmentation |153|122|171 (71.25%)|446|
| Index consistency |154|130|**175 (72.92%)**|459|
| Rank 4 group augmentation |162|131|162 (67.50%)|455|
| Rank 256 group original |186|142|164 (68.33%)|492|
| Rank 256 group augmentation |190|147|155 (64.58%)|492|
| Rank 256 group consistency |187|146|154 (64.17%)|487|

The earlier index-consistency model is the strongest Tamil row in this table.
The current wide group augmentation model is not a universal winner. Its
English/Hindi gains accompany a Tamil loss of seven cases versus the earlier
group augmentation model. Future experiments must retain the stronger index
controls, including 175/240, rather than compare only against 155/240.

### 6.3 Tamil error analysis and current limits

The wide augmented head gets all 240 Tamil numerical-format examples correct.
The earlier group augmented head already did so; widening did not add Tamil
numerical cases on this cohort. The original MuRIL control gets 225/240.

On Tamil field context, the wide augmented head selects the correct source
group for all 240 examples but makes 85 operation/fact errors:

| True role | Correct / total | Main error |
|---|---:|---|
| Identifier |45/120 (37.50% recall)|75 identifiers read as quantities |
| Quantity |110/120 (91.67% recall)|10 quantities read digit by digit |

The errors occur in both ASCII and Tamil digits (39 and 46 respectively).
Target roles are balanced 120/120, so target-class imbalance is not an adequate
explanation. The model predicts QUANTITY for 195/240 cases on this slice.

The same wide augmented model gets 480/480 Tamil examples correct on the old
balanced validation constructions. The drop to 155/240 on the different
field-context constructions motivates studying linguistic generalization and
role binding. It does not by itself identify whether data coverage, frozen
representations, optimization or another factor is responsible.

These errors matter for factual preservation: reading an identifier as a
quantity can discard leading zeros. They are not a measurement of Tamil
accent, intelligibility, naturalness or full TTS quality.

## 7. Research history, including negative results and evaluation repairs

The following stages explain how the current architecture was reached. Scores
from different rows often use different datasets and must not be averaged or
treated as a single learning curve. The complete chronological execution
record remains in [LOGBOOK](../../LOGBOOK.md).

| Stage | Main result | Consequence |
|---|---|---|
| Existing retrieval/grammar work inspected | Beam generation improved candidate coverage; bank gaps, contradictions and upstream tagging errors remained | Reused the infrastructure, audited source provenance, excluded closed-model corrected banks from new supervision |
| Full learned retrieval selector | Evidence 479/598; no-evidence 484/598; guarded top 479/598 under the older proxy | No reliable evidence-conditioned selection gain; later judge surface checks limited those proxy claims |
| Agentic grammar pilot and independent admission | Coverage improved, with no changed correct reading versus regex | No demonstrated accuracy improvement from that pilot |
| Source-preserving MONEY fallback |542→562/600 under repaired semantic-v3 evaluation | Practical rule-based gain; natural holdout and listening remain pending |
| First MuRIL-LoRA numerical editor | All three arms 720/720 on constructed v1; strong incumbent with fixes also 720/720 confirmation | No confirmed architecture or consistency advantage on an easy cohort |
| Harder role-scope v2 | All span-only arms 360/720; 80% relation consistency despite 50% accuracy | Consistency can be satisfied by systematically wrong decisions |
| Direct context-attention readout | Original 237, augmentation 221, consistency 274 out of 720; nearest-cue control 420 | Overfit and failed the practical control; +53 over a weak arm was not sufficient |
| Supervised attention/grounding |388/384/383 out of 720 | Auxiliary grounding also overfit; remained below 420 |
| Numeral-masked MuRIL |480/480/420 out of 720; cross-task grouping still weak | Value invariance did not establish correct role binding |
| Positional shortcut audit | V2 validation last-role control 720/720 | Suspended the old gate; old high results cannot prove scope learning |
| Balanced opposite-order training | All arms 1,320/1,440; frozen Sarvam JSON 1,388/1,440 | Order balancing helped, but small learned models remained below the strong control |
| Frozen Sarvam + learned index residual | Old validation numeric 688/689/689; context 1,425/1,425/1,426 | A learned residual helped; common numerical fixes reached 720 in every arm; incremental consistency evidence was weak |
| Shared candidate-group residual | Old validation 720 numerical and 1,434 context in all three arms | Better numerical grouping and reduced dependence on output-index corrections |
| Frozen group confirmation |718 numerical and 455/455/450 context | Confirmed raw grouping gain; exposed context and positive-execution limitations |
| Smaller frozen backbones | Canonical 4B:541 numerical/377 context; 9B:549/355 | Reduced memory, but these tested controls did not replace the stronger editor |
| Numeral visibility controls | Exposed context 4B 376→424, Sarvam 398→390 for surface→masked prompts | Masking did not establish a robust improvement over group 455; protocols differ from canonical controls |
| Source-token attention versus wide group scorer | Source heads select step 0; wide heads 720 numerical and 492/492/487 context | Tested attention recipe negative; wider linear head provides a mixed development gain |
| Descriptor-capacity audit | Nine descriptor patterns; raw rank 8; COPY-relative rank 7 | Motivates exact reparameterization of the trained wide head, without a new quality claim |

The field-context confirmation has first-role, last-role and nearest-cue
controls at 360/720, including 50% within each language. This corrects one known
shortcut, but it does not turn a small collection of constructed templates into
a representative natural-language benchmark.

Operation-offset, descriptor-offset and menu-permutation controls are also
retained. The group scorer remains 720/720 on rotated numerical menus and
1,433/1,440 on rotated context validation for augmentation/consistency, with
eleven changed context decisions. It improves robustness in that probe without
establishing full menu-order invariance. Exact loss-sensitivity audits also
find incorrect one-hot predictions with zero consistency cost; they measure
objective ambiguity, not the trained model's actual soft loss.

## 8. Execution-supervision research still in progress

The canonical lattice audit covers 10,320 rows and 32,316 programs. It finds 280
additional positive default executions in 256 numerical training rows and four
validation rows, with none in context. Native currency copying and ordinal
suffix composition explain these alternatives.

The seven-arm experiment keeps the established rank 4 head, frozen features,
source menu, executor and 800-step schedule fixed:

1. Canonical targets, original examples.
2. Canonical targets, augmentation.
3. Canonical targets, augmentation plus legacy consistency.
4. Positive-execution targets, original examples.
5. Positive-execution targets, augmentation.
6. Positive-execution targets, augmentation plus legacy consistency.
7. Positive-execution targets, augmentation plus equivalence-aware consistency.

An accepted positive set is used in cross-entropy. For the last arm, equivalent
fact/operation/group signatures are merged only in the loss view; actual plans
and inference features do not change. Legacy JS creates 300 finite one-hot
conflicts between accepted alternatives (296 training, four validation). The
quotient removes these conflicts but leaves 10,858 outside-positive zero-loss
combinations in the audited enumeration. This is not a claim that the objective
now uniquely identifies every correct decision.

Checkpoint selection uses the same equal-task positive-execution-union metric
for all seven arms. Pilot quality cannot select an arm or determine advancement.

At this snapshot:

- Compatibility `editor_execution_compat_01` /190459 completed successfully in 43
  seconds, including allocated runtime/tensor checks and the independent audit.
- Full `editor_execution_full_01` /190596 is queued, 600 seconds requested.
- The separate transfer controller will evaluate all seven successful full
  freezes on the already-exposed cohorts only after exact actual-validation
  replay and the full training audit. It has not submitted that transfer yet.

This experiment tests supervision, not a new runtime architecture. Its
additional positive labels occur in numerical examples, so it should not be
assumed to solve the Tamil field-context errors.

## 9. Compression: a representation result, not yet a measured deployment gain

The complete frozen descriptor cache has nine distinct vectors. Exact rational
row reduction and an independent integer certificate show that score
differences relative to COPY span seven dimensions. The `start:-2` feature is
always zero in the audited grammar inventory.

Let B be its 7×11 relative-score RREF basis and C the 11×7 coordinate injection
at its pivot columns. Then B C = I and every legal descriptor difference d
satisfies d C B = d. For the trained wide head:

```text
D_compact = (B U) D
U_compact = C
b_compact = b
```

In exact arithmetic this preserves candidate score differences, allowing a
common absolute score shift. The implementation computes the transformed down
map in float64 and rounds it once to float32. It reuses the unchanged rank 7
group runtime and stores 35,928 parameters instead of 1,313,547: a proposed 97.26%
head-parameter reduction. The learned weights are inherited from the trained
wide model; there is no new fitting or distillation.

`editor_compact_replay_01` /190597 is queued for 170 seconds. Its preregistered
checks cover all three wide heads on 11,760 unique old/exposed source rows per
head, or 35,280 paired decisions. Original saved validation/exposed logits must
reproduce exactly first. Admission then requires zero changed edits and maximum
COPY-relative logit drift at most 0.001. Every disagreement remains in the report.

The algebraic capacity audit is complete. Actual GPU compression/replay is
pending. Sarvam's 23.57B parameters and fresh-input inference cost remain; no
end-to-end latency improvement follows from the head parameter count.

## 10. What the research currently supports

- A measured practical MONEY fallback gain on a calibrated 600-span validation
  proxy, including eight Tamil fixes. This is a rule-based contribution.
- A trained, source-bound operation/group scorer with strong constructed
  numerical results and a raw representation gain over the earlier index head.
- A wider-head context improvement across languages on exposed development,
  accompanied by Tamil regressions and block-level uncertainty.
- A more defensible evaluation process: corrected positional shortcuts,
  execution-equivalence positives, complete-cohort reporting and frozen replay.
- An exact descriptor-capacity result that motivates testing compact inference.

It does **not** yet support a robust incremental consistency benefit, a general
Tamil-context solution, a confirmed natural-corpus held-out gain, a native
listening improvement, or a complete learned pronunciation frontend. Learned
grouping, low-rank adaptation, counterfactual augmentation, consistency and
learning from execution all have prior art. The intended contribution is their
particular source-bound combination and demonstrated generalization, not
invention of those ingredients.

Literature, including LaserTagger/FELIX/Thutmose, counterfactual and contrast-set
work, LoRA, supervised attention and execution-supervised semantic parsing, is
summarized with primary sources in [the research note](pronunciation_editor.md#prior-art-and-limits-of-the-contribution).

## 11. Reproducibility, cost and artifacts

Every allocated experiment has a unique run ID, exact command, git snapshot,
code archive digest, model/data bindings, logs and execution record. These live
under `outputs/retrieval_research/runs/RUN_ID/`. Outputs are gitignored local
artifacts; implementation and documentation are committed. Commands are
preserved in each `manifest.json`, and the actual code is in `code.tar`.

The full source/wide training run re-extracted all 10,320 historical prefix
states/logits exactly. Frozen transfer recomputed all 2,160 real validation
examples, including source tokens and masks, and reproduced 12,960 selected-head
validation decisions/logits exactly before exposed inference. The earlier
group confirmation separately reproduced 17,280 policy-row validation logits.
Independent CPU audits reconstruct complete predictions, metrics, intervals
and execution-equivalence proofs. A CPU audit does not claim to reload tensor
caches when it only checks their allocated provenance.

| Completed measurement | Value | Scope |
|---|---:|---|
| Full source/wide training allocation |1,194 seconds|Includes extraction, all six head fits and reporting |
| Its complete backbone feature extraction |781.561 seconds|10,320 old train/validation rows |
| Its six cached head loops |169.307 seconds combined|Excludes backbone prefill |
| Frozen source/wide transfer allocation |546 seconds|Actual validation verification plus exposed inference |
| Transfer validation/exposed prefill |169.021 /119.314 seconds|2,160 /1,440 rows, respectively |
| Peak allocated memory, validation/exposed transfer |48.043 /48.197 GB|Decimal bytes; includes the large frozen model |
| Completed campaign usage at snapshot |37,244 seconds = 10.34556 GPU-hours|Includes unsuccessful allocations |

All campaign jobs use one GPU. At this snapshot 76 allocations have been
submitted, 74 are finished, seven finished with a nonzero exit, and two are
queued. The user removed the GPU-hour ceiling; usage and pending reservations
are still recorded. Failed transport/runtime attempts are preserved rather
than silently replaced. None of these timings is time-to-first-audio or a
streaming latency measurement.

Important source and artifact entry points:

| Purpose | Implementation / record |
|---|---|
| Exact facts, legal plans, executor |[`facts.py`](../../../frontend/editor/facts.py)|
| Candidate-group runtime |[`group_program.py`](../../../frontend/editor/group_program.py)|
| Source-token attention runtime |[`source_program.py`](../../../frontend/editor/source_program.py)|
| Source-only prompt and prefix |[`program_choice.py`](../../../frontend/experiments/pronunciation_editor/program_choice.py),[`prefix_features.py`](../../../frontend/experiments/pronunciation_editor/prefix_features.py)|
| Matched group/source training |[`program_group.py`](../../../frontend/experiments/pronunciation_editor/program_group.py),[`program_source.py`](../../../frontend/experiments/pronunciation_editor/program_source.py)|
| Original group confirmation |[`program_group_confirm.py`](../../../frontend/experiments/pronunciation_editor/program_group_confirm.py)|
| Frozen source/wide transfer |[`program_source_transfer.py`](../../../frontend/experiments/pronunciation_editor/program_source_transfer.py)|
| Mechanical reports and independent audits |[`eval/experiments/pronunciation_editor`](../../../eval/experiments/pronunciation_editor)|
| Execution-positive targets and training |[`execution_targets.py`](../../../frontend/experiments/pronunciation_editor/execution_targets.py),[`program_execution.py`](../../../frontend/experiments/pronunciation_editor/program_execution.py)|
| Capacity and compression |[`capacity_audit.py`](../../../frontend/experiments/pronunciation_editor/capacity_audit.py),[`program_compact.py`](../../../frontend/experiments/pronunciation_editor/program_compact.py)|
| Frozen experiment protocols |[Editor README](../../../frontend/experiments/pronunciation_editor/README.md)|
| Every run's human record |[LOGBOOK](../../LOGBOOK.md)|
| Current machine state |[`campaign.json`](../../../outputs/retrieval_research/campaign.json)|
| Current resume instructions |[Research resume](part3_research_resume.md)|

The source-transfer comparison is bound by SHA256
`8f634bdeb5e50805866d2d4c56923cba09809ef2e43e9bdbc68277a16a5bd521`.
Its training bundle is
`24eb6ed7d403eed040475be9b6b6243012080b702de2436f2ce44df0865757db`.
The original group-confirmation contract is
`e6846d5d54b1337abbdf911a3a28a94e053695b30feeb5d45239a4b607acb9f8`.

To reproduce a completed result, identify its run below, read its manifest and
execution record, use its archived snapshot/model/data identities, and follow
its recorded command and independent audit. Do not run old confirmation code
against a changed checkpoint and call the result fresh. GPU work runs only on
allocated the cluster nodes, with writes confined to the owned workspace described
in [the runbook](../../cluster/cluster.md).

The latest full local verification is 1,426 passing tests and 33 skips, plus the
previously documented Tamil WFST/cardinal-reference failure. The regex renderer
script exits successfully. This existing mismatch is neither a new regression
from the experimental head nor evidence of a newly fixed Tamil pronunciation.
Allocated tensor checks are recorded separately; skipped local CUDA checks are
not counted as GPU passes.

## 12. Remaining work and evidence limits

- **Multiple numerical anchors:** the editor's one-anchor scope excludes much
  full-reply context. 492/600 inspected natural validation-span contexts contain
  more than one numerical anchor. No natural holdout has been opened to bypass
  this limitation.
- **Tamil and Hindi context generalization:** source grouping can be correct
  while the chosen interpretation is wrong. Strong training/old-validation
  accuracy does not establish transfer to new constructions.
- **Pronunciation morphology:** the numerical editor does not yet learn general
  Tamil/Hindi stem–suffix pronunciation. Dakshina train/dev inventory retains
  multiple attested transliterations and ambiguous Roman forms, but has not
  established unseen-morpheme evaluation or audio quality. 483 Hindi and 324 Tamil
  Roman inputs cross the official train/dev boundary with different native
  targets; this ambiguity must not be silently filtered away.
- **Listening:**60 blinded audio clips exist for the practical MONEY change,
  with pinned voices and TTS/ASR provenance. Hindi/Tamil listeners are currently
  unavailable. No human ratings or speech-preference training have occurred.
- **Streaming:** no learned speak/wait head, fixed-lookahead comparison, or
  measured time-to-first-audio improvement has been implemented.
- **Efficiency:** the new-input backbone remains large. Smaller-backbone and
  head-compression results cannot be substituted for end-to-end deployment
  measurements.
- **Open cases:** the reviewed source-transfer inventory covers 3,415 failed
  policy/row memberships: six positive execution proofs, 3,210 mapped to 375
  existing cases, 106 mapped to 19 new identifier cases(WC-3026–3044), and 93
  memberships representing 31 spoken-equivalence-unknown programs. The latter
  are retained as unverified rather than declared wrong from string inequality.

## 13. Newly authorized direction, after this checkpoint

The next main research question is whether broader construction coverage and
adapting Sarvam's representations improve contextual numerical interpretation,
especially Tamil identifiers. **No new Sarvam adapter has been trained at this
checkpoint.** The current architecture above still has a frozen backbone.

The proposed next architecture is:

```text
source + legal edit menu
    -> Sarvam with small trainable adapters
    -> the same candidate-group scorer
    -> the same exact executor
```

The planned comparison keeps data and head/executor choices controlled:

| Arm | Purpose |
|---|---|
| Existing frozen models | Preserve strong index/group baselines and their language tradeoffs |
| Frozen Sarvam + broader examples | Isolate the value of construction coverage |
| Sarvam adapters + the same broader examples | Isolate adaptation of the representation |
| Previous arm + factual consistency | Isolate the additional regularizer on identical examples |

Train/development splits must hold out entire construction families globally
across languages, not merely change the numbers in a fixed sentence. New
examples should vary asserted/excluded roles, negation, corrections, clause
order and distractors, with mechanically known value/zero/role interventions.
Ambiguous linguistic constructions must be identified before model selection.
The existing inspected cohorts remain development comparisons.

Primary reporting should retain Tamil identifier recall, quantity recall,
both-correct mutation pairs and family-clustered uncertainty, alongside Hindi,
English and numerical-format controls. The stronger existing Tamil index
heads must remain visible. New held-out confirmation requires frozen models
and a separate fixed protocol. Speech quality still requires actual listeners.

The queued objective experiment continues independently. The compression job
tests representation size. Neither is assumed to fix Tamil context. After
the contextual interpretation study, larger coverage goals are multiple-number
replies and lexical stem–suffix pronunciation; streaming remains optional.

## 14. Complete campaign allocation inventory at this checkpoint

The table below is transcribed from the campaign ledger. `F0` means a completed
allocation with exit 0, not a positive scientific result. `F1`,`F2`, and other
nonzero statuses remain failures with their consumed time included. `Q` means
queued and has no measured result. Exact phases, commands, requested resources,
archive hashes and resume relationships remain in each run's manifest/ledger.

<details>
<summary>Show all 76 allocations</summary>

<!-- allocation-inventory:begin -->
| Run / exact manifest | batch job | Snapshot | Status | GPU seconds used |
|---|---|---|---|---:|
|[preflight_01](../../../outputs/retrieval_research/runs/preflight_01/manifest.json)|189524.cluster|`61dc05a6`|F0|75|
|[teacher_smoke_01](../../../outputs/retrieval_research/runs/teacher_smoke_01/manifest.json)|189532.cluster|`9497dd84`|F0|76|
|[teacher_pilot_01](../../../outputs/retrieval_research/runs/teacher_pilot_01/manifest.json)|189538.cluster|`36853946`|F0|1318|
|[judge_smoke_01](../../../outputs/retrieval_research/runs/judge_smoke_01/manifest.json)|189539.cluster|`36853946`|F0|59|
|[judge_smoke_02](../../../outputs/retrieval_research/runs/judge_smoke_02/manifest.json)|189561.cluster|`50772df2`|F0|45|
|[judge_9b_smoke_01](../../../outputs/retrieval_research/runs/judge_9b_smoke_01/manifest.json)|189576.cluster|`9e5ec53e`|F1|23|
|[judge_qwen35_smoke_01](../../../outputs/retrieval_research/runs/judge_qwen35_smoke_01/manifest.json)|189604.cluster|`a8db81de`|F0|71|
|[judge_sarvam_smoke_01](../../../outputs/retrieval_research/runs/judge_sarvam_smoke_01/manifest.json)|189605.cluster|`a8db81de`|F0|244|
|[judge_sarvam_facts_01](../../../outputs/retrieval_research/runs/judge_sarvam_facts_01/manifest.json)|189648.cluster|`49b4ec88`|F-29|680|
|[judge_gemma31_facts_01](../../../outputs/retrieval_research/runs/judge_gemma31_facts_01/manifest.json)|189649.cluster|`49b4ec88`|F0|558|
|[judge_sarvam_cached_01](../../../outputs/retrieval_research/runs/judge_sarvam_cached_01/manifest.json)|189656.cluster|`e672ba41`|F0|177|
|[teacher_sarvam_pilot_01](../../../outputs/retrieval_research/runs/teacher_sarvam_pilot_01/manifest.json)|189666.cluster|`e672ba41`|F0|878|
|[judge_gemma31_guard_01](../../../outputs/retrieval_research/runs/judge_gemma31_guard_01/manifest.json)|189670.cluster|`e0085dff`|F0|443|
|[judge_bank_and_regex_01](../../../outputs/retrieval_research/runs/judge_bank_and_regex_01/manifest.json)|189702.cluster|`95b40dd4`|F0|3568|
|[e5_sources_01](../../../outputs/retrieval_research/runs/e5_sources_01/manifest.json)|189716.cluster|`b6cada4a`|F0|48|
|[reader_compat_01](../../../outputs/retrieval_research/runs/reader_compat_01/manifest.json)|189731.cluster|`18ff7873`|F0|1413|
|[agentic_pilot_01](../../../outputs/retrieval_research/runs/agentic_pilot_01/manifest.json)|189735.cluster|`a9a0cdcb`|F0|1937|
|[reader_full_01](../../../outputs/retrieval_research/runs/reader_full_01/manifest.json)|189736.cluster|`a9a0cdcb`|F0|9275|
|[judge_source_money_01](../../../outputs/retrieval_research/runs/judge_source_money_01/manifest.json)|189744.cluster|`6806c233`|F0|1261|
|[judge_money_controls_01](../../../outputs/retrieval_research/runs/judge_money_controls_01/manifest.json)|189745.cluster|`2aa151b0`|F0|224|
|[audio_money_compat_01](../../../outputs/retrieval_research/runs/audio_money_compat_01/manifest.json)|189866.cluster|`96a564b1`|F0|62|
|[audio_money_full_01](../../../outputs/retrieval_research/runs/audio_money_full_01/manifest.json)|189867.cluster|`96a564b1`|F0|134|
|[inference_compat_01](../../../outputs/retrieval_research/runs/inference_compat_01/manifest.json)|189876.cluster|`2d8d43ea`|F0|51|
|[judge_surface_controls_01](../../../outputs/retrieval_research/runs/judge_surface_controls_01/manifest.json)|189884.cluster|`369cdce6`|F0|241|
|[judge_semantic_v3_dev_01](../../../outputs/retrieval_research/runs/judge_semantic_v3_dev_01/manifest.json)|189896.cluster|`8f4544ae`|F0|872|
|[editor_compat_01](../../../outputs/retrieval_research/runs/editor_compat_01/manifest.json)|189918.cluster|`6f43fbb1`|F0|43|
|[editor_full_01](../../../outputs/retrieval_research/runs/editor_full_01/manifest.json)|189919.cluster|`0ad27dd8`|F0|274|
|[judge_source_v3_01](../../../outputs/retrieval_research/runs/judge_source_v3_01/manifest.json)|189920.cluster|`0ad27dd8`|F0|1786|
|[editor_confirm_01](../../../outputs/retrieval_research/runs/editor_confirm_01/manifest.json)|189922.cluster|`6070292b`|F0|61|
|[editor_incumbent_01](../../../outputs/retrieval_research/runs/editor_incumbent_01/manifest.json)|189923.cluster|`6070292b`|F0|30|
|[editor_context_transfer_01](../../../outputs/retrieval_research/runs/editor_context_transfer_01/manifest.json)|189925.cluster|`0d3c74de`|F0|49|
|[editor_context_full_01](../../../outputs/retrieval_research/runs/editor_context_full_01/manifest.json)|189926.cluster|`0d3c74de`|F0|242|
|[editor_context_confirm_01](../../../outputs/retrieval_research/runs/editor_context_confirm_01/manifest.json)|189931.cluster|`0d3c74de`|F0|68|
|[editor_readout_compat_01](../../../outputs/retrieval_research/runs/editor_readout_compat_01/manifest.json)|189934.cluster|`844d8196`|F0|49|
|[editor_readout_full_01](../../../outputs/retrieval_research/runs/editor_readout_full_01/manifest.json)|189937.cluster|`2b3a7bb6`|F0|284|
|[editor_program_compat_01](../../../outputs/retrieval_research/runs/editor_program_compat_01/manifest.json)|189943.cluster|`0f36cde0`|F0|92|
|[editor_program_full_01](../../../outputs/retrieval_research/runs/editor_program_full_01/manifest.json)|189945.cluster|`0f36cde0`|F0|167|
|[editor_ground_compat_01](../../../outputs/retrieval_research/runs/editor_ground_compat_01/manifest.json)|189950.cluster|`6d0882ba`|F1|12|
|[editor_ground_compat_02](../../../outputs/retrieval_research/runs/editor_ground_compat_02/manifest.json)|189951.cluster|`39a17966`|F0|60|
|[editor_ground_full_01](../../../outputs/retrieval_research/runs/editor_ground_full_01/manifest.json)|189952.cluster|`39a17966`|F0|317|
|[editor_mask_compat_01](../../../outputs/retrieval_research/runs/editor_mask_compat_01/manifest.json)|189954.cluster|`0e7bcf98`|F0|46|
|[editor_mask_full_01](../../../outputs/retrieval_research/runs/editor_mask_full_01/manifest.json)|189955.cluster|`0e7bcf98`|F0|371|
|[editor_order_probe_01](../../../outputs/retrieval_research/runs/editor_order_probe_01/manifest.json)|189956.cluster|`0ca6ed35`|F1|32|
|[editor_order_compat_01](../../../outputs/retrieval_research/runs/editor_order_compat_01/manifest.json)|189957.cluster|`0ca6ed35`|F0|49|
|[editor_order_probe_02](../../../outputs/retrieval_research/runs/editor_order_probe_02/manifest.json)|189958.cluster|`ae2d222d`|F0|62|
|[editor_order_program_01](../../../outputs/retrieval_research/runs/editor_order_program_01/manifest.json)|189959.cluster|`ae2d222d`|F0|264|
|[editor_order_full_01](../../../outputs/retrieval_research/runs/editor_order_full_01/manifest.json)|189960.cluster|`ae2d222d`|F0|378|
|[editor_residual_compat_01](../../../outputs/retrieval_research/runs/editor_residual_compat_01/manifest.json)|189965.cluster|`ea5634a1`|F0|146|
|[editor_residual_full_01](../../../outputs/retrieval_research/runs/editor_residual_full_01/manifest.json)|189967.cluster|`9201fa4a`|F0|1042|
|[editor_residual_verify_01](../../../outputs/retrieval_research/runs/editor_residual_verify_01/manifest.json)|189968.cluster|`9de2a141`|F0|275|
|[editor_residual_confirm_01](../../../outputs/retrieval_research/runs/editor_residual_confirm_01/manifest.json)|189971.cluster|`efbdbfcd`|F0|479|
|[editor_permutation_01](../../../outputs/retrieval_research/runs/editor_permutation_01/manifest.json)|189974.cluster|`671390b3`|F0|335|
|[editor_bias_01](../../../outputs/retrieval_research/runs/editor_bias_01/manifest.json)|189981.cluster|`1ca6a0ad`|F0|54|
|[editor_group_compat_01](../../../outputs/retrieval_research/runs/editor_group_compat_01/manifest.json)|189982.cluster|`2e349677`|F1|25|
|[editor_group_compat_02](../../../outputs/retrieval_research/runs/editor_group_compat_02/manifest.json)|189985.cluster|`f4887081`|F1|31|
|[editor_group_compat_03](../../../outputs/retrieval_research/runs/editor_group_compat_03/manifest.json)|189988.cluster|`18770c8a`|F0|32|
|[editor_group_full_01](../../../outputs/retrieval_research/runs/editor_group_full_01/manifest.json)|189994.cluster|`026651e3`|F0|136|
|[editor_group_order_01](../../../outputs/retrieval_research/runs/editor_group_order_01/manifest.json)|190008.cluster|`212eabdd`|F0|77|
|[editor_group_verify_01](../../../outputs/retrieval_research/runs/editor_group_verify_01/manifest.json)|190022.cluster|`edd86d5d`|F0|303|
|[editor_group_confirm_01](../../../outputs/retrieval_research/runs/editor_group_confirm_01/manifest.json)|190023.cluster|`edd86d5d`|F0|647|
|[editor_qwen4b_compat_01](../../../outputs/retrieval_research/runs/editor_qwen4b_compat_01/manifest.json)|190061.cluster|`b430a5cc`|F0|74|
|[editor_qwen9b_compat_01](../../../outputs/retrieval_research/runs/editor_qwen9b_compat_01/manifest.json)|190062.cluster|`b430a5cc`|F0|89|
|[editor_qwen4b_full_01](../../../outputs/retrieval_research/runs/editor_qwen4b_full_01/manifest.json)|190111.cluster|`bbdbb02d`|F0|395|
|[editor_qwen9b_full_01](../../../outputs/retrieval_research/runs/editor_qwen9b_full_01/manifest.json)|190113.cluster|`bbdbb02d`|F1|18|
|[editor_qwen9b_flat_compat_01](../../../outputs/retrieval_research/runs/editor_qwen9b_flat_compat_01/manifest.json)|190205.cluster|`1effa489`|F0|89|
|[editor_qwen9b_flat_full_01](../../../outputs/retrieval_research/runs/editor_qwen9b_flat_full_01/manifest.json)|190209.cluster|`bbdbb02d`|F0|487|
|[editor_value4b_compat_01](../../../outputs/retrieval_research/runs/editor_value4b_compat_01/manifest.json)|190221.cluster|`82ae05eb`|F0|71|
|[editor_value_sarvam_compat_01](../../../outputs/retrieval_research/runs/editor_value_sarvam_compat_01/manifest.json)|190222.cluster|`82ae05eb`|F0|154|
|[editor_value4b_full_01](../../../outputs/retrieval_research/runs/editor_value4b_full_01/manifest.json)|190233.cluster|`942a46c7`|F0|783|
|[editor_value_sarvam_full_01](../../../outputs/retrieval_research/runs/editor_value_sarvam_full_01/manifest.json)|190234.cluster|`942a46c7`|F0|1071|
|[editor_source_compat_01](../../../outputs/retrieval_research/runs/editor_source_compat_01/manifest.json)|190351.cluster|`29bc7925`|F0|179|
|[editor_source_full_01](../../../outputs/retrieval_research/runs/editor_source_full_01/manifest.json)|190373.cluster|`6274928a`|F0|1194|
|[editor_source_transfer_01](../../../outputs/retrieval_research/runs/editor_source_transfer_01/manifest.json)|190418.cluster|`6b66cf1b`|F0|546|
|[editor_execution_compat_01](../../../outputs/retrieval_research/runs/editor_execution_compat_01/manifest.json)|190459.cluster|`2074ba73`|F0|43|
|[editor_execution_full_01](../../../outputs/retrieval_research/runs/editor_execution_full_01/manifest.json)|190596.cluster|`0878dc26`|Q|—|
|[editor_compact_replay_01](../../../outputs/retrieval_research/runs/editor_compact_replay_01/manifest.json)|190597.cluster|`04a9d14f`|Q|—|
<!-- allocation-inventory:end -->

</details>
