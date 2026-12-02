# Pronunciation editor: what is learned and what changed

For the full [architecture, results, language breakdown and experiment
inventory](part3_research_checkpoint_2026_11_18.md), see the dated checkpoint.
The later [Sarvam adapter architecture](sarvam_role_adapter_architecture.md)
adds trainable updates inside the last two layers and preserves this group head
and executor. Its [matched results](tamil_role_generalization.md) are recorded separately.

Architecture snapshot: **2026-11-18**. This describes the established experimental
candidate-group editor in `frontend/editor/group_program.py`. The default
production frontend still uses the original tagger-and-reader pipeline.

**The editor is hybrid: edit selection is learned; candidate generation and
pronunciation execution remain rule based.** It builds on the existing readers
and research infrastructure. The previous system already had a learned MuRIL
tagger, so the change is not a transition from an entirely rule-based system.

## Before and after

| Responsibility | Original pipeline | Experimental candidate-group editor |
|---|---|---|
| Context representation | Trained MuRIL tagger | Frozen Sarvam-M instruction backbone |
| Learned decision | Token/span tags and reading language | Score a complete candidate: **operation + source interval** |
| Available actions | Tags route spans to existing readers | Source rules enumerate legal edit candidates |
| Spoken realization | Existing readers and transliteration | Exact source-bound executor using existing number readers |
| Integration | Default frontend | Opt-in numerical research prototype; language is supplied |

The major change is the **unit of the learned decision**: the editor selects an
executable operation and its group together. The original tagger also uses
context and learns span decisions. This work changes their representation and
supervision; it does not introduce context awareness for the first time or a new
Transformer architecture. The backbone also changes, so comparison with the
original MuRIL system is not an equal-capacity architecture ablation.

## Inference path

```mermaid
flowchart TD
    A["Source text + supplied reading language"] --> B["Rules enumerate legal source edits"]
    A --> C["Frozen Sarvam-M: source + language + edit menu"]
    B --> C
    B --> D["Fixed operation and boundary descriptors"]
    C --> E["Final prefix state + frozen candidate-index logits"]
    E --> F["Trained residual group scorer"]
    D --> F
    F --> G["Highest-scoring legal operation and interval"]
    G --> H["Exact executor + existing number readers"]
    H --> I["Speakable text; surrounding source copied exactly"]
    I -.-> J["Existing downstream TTS"]
```

[`facts.py`](../../../frontend/editor/facts.py) proposes bounded source groups and
the operations `COPY`, `QUANTITY`, `DIGITS`, `MONEY` and `ORDINAL` where legal.
It constructs candidate facts directly from the source: rational quantities,
currency and scale, or identifier strings retaining every zero. The network
chooses among these finite candidates; it does not freely generate boundaries,
arithmetic, fact records or spoken text. `COPY` leaves a numerical expression
unresolved and is not counted as a successful spoken fact.

The frozen model sees the sentence, reading language and a shuffled edit menu
containing each operation, character interval and source snippet. Gold facts,
correct edits and mutation metadata do not enter the prompt. The
[`feature extractor`](../../../frontend/experiments/pronunciation_editor/prefix_features.py)
reads the final shared prefix state immediately before the JSON plan-index token
and the frozen LM head's index logits. Selection is restricted to the actual
**2–10 legal candidates**; no free-form decoding is needed by this scorer.

## Exactly what is trained

For candidate `i`, the
[`group head`](../../../frontend/editor/group_program.py) computes:

```text
score_i = frozen_index_logit_i + phi_iᵀ (W_up W_down h + b)

h:       5,120-dimensional frozen prefix state
W_down:  5,120 → 4
W_up:    4 → 11
b:       11 learned offsets
```

`phi_i` is a fixed 11-entry descriptor: five operation indicators, three relative
start-boundary indicators (`-2, -1, 0`) and three end-boundary indicators
(`1, 2, 3`), measured in source atoms around the numeral. `COPY` uses only its
operation indicator. Context determines the learned weights for these features;
the residual correction is shared across candidates rather than tied to menu
slots. The frozen logits and prefix still depend on the displayed menu, so this
does not guarantee invariance to menu order.

There is **no activation between the two linear layers**. The head has
`5120 × 4 + 4 × 11 + 11 = 20,535` trainable parameters. Its output starts at zero,
initially reproducing the frozen scorer. Sarvam-M's approximately **23.57 billion
parameters stay frozen**. Training can reuse audited cached features, but
inference on new text still requires that large backbone; a small head does not
make this a small standalone model.

The later wide control uses the same linear formula at rank256, with1,313,547
trained parameters. The legal descriptor inventory has only seven independent
score differences relative to COPY. A pending, separately frozen experiment
therefore projects those existing learned weights into a rank7 head with35,928
stored parameters. Its down map and bias inherit the trained weights; a fixed
coordinate up map reconstructs the relative scores. This algebraic compression
does not turn edit selection into rules, update the backbone or train a new
model. GPU replay must establish numerical/decision preservation before it can
be treated as a working compact representation. See the
[compression protocol](../../../frontend/experiments/pronunciation_editor/README.md#frozen-learned-head-compression-replay).

## Concrete decisions and guarantees

| Source or intervention | Decision the model must learn |
|---|---|
| `₹2.5 cr` | Compare legal edits of `2.5`, `2.5 cr`, `₹2.5`, and the complete currency expression; choose the required operation and group. |
| `₹2.5 cr` → `₹7.5 cr` | Preserve currency and surrounding content while changing the amount according to the source mutation. |
| Identifier `0804` → `00804` | Select `DIGITS`, preserving the extra zero in the identifier's digit sequence. |
| The same digits described as an identifier or a quantity | Choose the operation from context; a quantity may normalize leading zeros. |

Execution validates the selected plan against the exact source and copies text
outside its interval unchanged. These guarantees are conditional on the chosen
plan: selecting `QUANTITY` for an identifier can still lose meaningful zeros;
selecting too short a group can leave a currency or scale unresolved. Exact
execution does not make every legal choice semantically correct.

## Training changes are separate from architecture changes

The matched text arms compare original supervision, ordinary counterfactual
augmentation, and the same augmentation plus consistency. The augmented arms
share examples and exposure, isolating the additional loss. Consistency compares
transformed fact records and aligned operations/groups, allowing multiple valid
spoken forms instead of requiring identical strings.

The newer seven-arm execution-supervision experiment keeps this same rank-four
head. It compares canonical targets with multiple proven-positive executions,
and legacy versus equivalence-aware consistency. Positive equivalence merges
fact/operation/group categories **only for the loss**; executable plans and
neural inputs stay unchanged. Equality with an accepted full execution is
sufficient positive evidence, while a nonmatching string is not automatically a
pronunciation error. This is an objective ablation, not another runtime
architecture. Protocols and historical experiments are in the
[experiment README](../../../frontend/experiments/pronunciation_editor/README.md).

The earlier MuRIL-LoRA editor, menu-index residual, wider rank-256 group head
(1,313,547 trainable parameters), and candidate-conditioned source-token attention
head (1,312,267) are separate experimental variants. They should not be described
as a single deployed model. The README records their individual freezes and
comparisons.

## Contribution and current limits

The research contribution being tested is **learning pronunciation grouping and
fact-preserving operation selection together over executable source edits**,
with matched tests of factual consistency. The ingredients have prior art;
novelty and practical advantage need evidence from the combination.

Completed experiments show gains in complete numerical edit records over the
earlier learned index head. They have not established better accepted spoken
output than the strongest repaired comparison, an incremental consistency
benefit, or a human listening improvement. The practical source-MONEY fallback
gain is a separate rule-based improvement. See the
[results and evidence limits](pronunciation_editor.md) for the measured
comparisons, including remaining context-role errors.

The prototype currently supports **one numerical anchor per input** with bounded
currency, scale and ordinal syntax. It is not yet a general multi-span or
stem–suffix pronunciation editor. Speech-preference training and a learned
streaming speak/wait policy remain future work. TTS is downstream, and the
production frontend has not been switched to this editor.
