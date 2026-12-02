# Inside the experimental Sarvam pronunciation editor

This is the architecture actually trained on the cluster in the Tamil construction study. It builds on the previously trained wide editor head. The production frontend still uses its existing MuRIL/tagging and rendering paths. An earlier research editor also used MuRIL; **this experiment** encodes the source with Sarvam-M. The [historical report](part3_research_checkpoint_2026_11_18.md) explains those earlier models; the [study report](tamil_role_generalization.md) gives the measurements and their limits.

On the six new Tamil construction families, retraining the existing wide head with its backbone frozen reached **155/192**, versus **131/192** before the new training. Updating internal adapters as well reached **152/192**, or **153/192** with the consistency loss. The architecture below explains both the head-only arm that performed best on Tamil and the internal adaptation that was actually tested. On the older Tamil guard, holding the trained head fixed and enabling the ordinary adapter did change the result: **188→193/240**.

## From a sentence to a spoken edit

```mermaid
flowchart TD
    A["Source text and reading language"] --> B["Enumerate legal edits around one numerical anchor"]
    B --> C["Prompt: source, language and numbered candidate menu"]
    C --> D["Sarvam-M: 40 transformer layers"]
    E["Optional learned query/value updates in layers 38 and 39"] --> D
    D --> H["Final prefix state: 5,120 values"]
    H --> V["Frozen LM output weights: original scores for menu indices"]
    H --> W["Trained wide head: 11 group/operation weights"]
    B --> G["11 descriptors per candidate"]
    V --> S["Add original score and candidate correction; choose highest legal score"]
    G --> S
    W --> S
    S --> R["Execute source-bound edit and copy surrounding text"]
    R --> T["Spoken-form text"]
```

1. The [candidate generator and executor](../../../frontend/editor/facts.py) find one numerical anchor and enumerate programs over adjacent source tokens. A legal program has an operation, source character offsets, a token group relative to the anchor, and a fact. Quantities and money values use exact rational numbers; money also carries currency and the plan retains the source scale. Identifiers store digit **strings**, including leading zeros. The operation inventory is COPY, QUANTITY, DIGITS, MONEY and ORDINAL. A given source offers only the legal subset. The new role corpus offers COPY, QUANTITY and DIGITS.
2. The [prompt builder](../../../frontend/experiments/pronunciation_editor/program_choice.py) shows the source, reading language and a numbered menu containing each operation, source substring and offsets. A fixed source-derived shuffle determines index order. The active role, target edit, construction name, pairing and answer are **not** input features. The row ID is bookkeeping. The [prefix encoder](../../../frontend/experiments/pronunciation_editor/prefix_features.py) uses the actual tokenizer to find the shared prefix immediately before the plan-index token. It requires two to ten legal choices and ten distinct one-token index continuations. It refuses oversized inputs rather than silently truncating them.
3. Sarvam-M produces the final prefix state. The original output matrix gives a logit for each of ten index tokens. The group head supplies a correction for each *actual* candidate, and the largest legal score wins. There is no free-text decoding or model-written replacement number.
4. The deterministic executor realizes the selected plan and copies the text outside its source span. For example, DIGITS applied to `00804` keeps the five digits; QUANTITY interprets the value as 804. The executor cannot recover the intended meaning when the learned selector chooses the wrong role. This produces written input for a downstream TTS system, not audio.

## What the new parameters do

The base is a 40-layer Mistral-family Sarvam-M with hidden width 5,120, 32 query heads, eight key/value heads and head width 128. All **23,572,403,200 original parameters** stay frozen. In the adapted arms the [training implementation](../../../frontend/experiments/pronunciation_editor/role_adaptation.py) makes four learned updates: query and value projections in zero-indexed layers 38 and 39.

For one projection, the original output `W₀x` receives the residual `2 × B(Ax)`. Each update has rank 8 and no dropout. The factors and their matrix products are float32; the residual is cast back to the base projection's dtype before addition. The base runs in bfloat16. A is Kaiming-initialized and B starts at zero, so enabling the new modules initially leaves the historical output unchanged.

| Projection, in each of the last two layers | A shape | B shape | Trainable parameters per layer |
|---|---:|---:|---:|
| Query: 5,120 → 4,096 | 8 × 5,120 | 4,096 × 8 | 73,728 |
| Value: 5,120 → 1,024 | 8 × 5,120 | 1,024 × 8 | 49,152 |

Across both layers that is **245,760** adapter parameters. Key/output projections, feed-forward layers, embeddings, normalization and LM output weights stay frozen. Changing the last layers can change the final state `h`. That affects both branches in the diagram: the original LM index logits are computed from the *changed* state, and so are the descriptor weights.

The existing [wide head](../../../frontend/editor/group_program.py) has **1,313,547** trainable parameters: a 256 × 5,120 down projection, an 11 × 256 up projection and an 11-value bias. For candidate `j` its score is:

```text
descriptor_weights = up(down(h)) + bias
score[j] = LM_index_logit[j] + dot(descriptor[j], descriptor_weights)
```

The descriptor has five operation indicators, three possible relative starts and three possible relative ends. COPY uses just its operation indicator. The descriptor itself has no menu-index, target label or number-value slot. The encoded prompt still contains the source, digits and positioned menu; descriptor design alone does not guarantee invariance to those cues. The earlier wide model learned only this head. An adapted arm trains the same head and the four internal updates together: **1,559,307** trainable parameters, about **0.0066%** of the original backbone count. This does not reduce the cost of loading the 24B model.

## How the comparison is trained

All four arms start from the same trained wide-augmentation head. The head-only arms use two versus six wording families. The adapter arms both use six families and the same adapter initialization. All train for 288 updates in the same seed-4 order. An update contains four role examples (two roles crossed with two numerical forms) and one older numerical training pair, for **1,152 construction and 576 rehearsal presentations per arm**. Numerical rehearsal is common to every comparison. The ordinary loss is half construction cross-entropy and half rehearsal cross-entropy, where a target may admit multiple equivalent *canonical* source programs.

Only the fourth arm adds `0.5 × (JS_fact + JS_operation/group) / 2` on four construction edges per update. The loss compares probability masses after applying the known factual intervention: changing the value, adding a zero, or switching between identifier and quantity. It does not require identical spoken strings. This term enforces relationships; it cannot by itself tell a consistently correct reading from a consistently inverted one. The [exact counterexample and observed pair outcomes](tamil_role_generalization.md#follow-up-is-the-lexical-window-too-short) explain why the ordinary supervised arm is essential.

Every arm uses AdamW (head LR 0.00002; adapter LR 0.0001), weight decay 0.01, about 5% warmup, linear decay and gradient clip 1. The fixed final checkpoint is evaluated; there is no early stopping or selection on the new development families. The stored checkpoint contains the wide head and, for the adapted arms only, its eight small A/B tensors. The base checkpoint and old heads are referenced by hash.

## What verifies the architecture

- On allocated CUDA, the zero-initialized update must reproduce the historical prefix state and scores on fixed probes. The optimizer may not contain an original base parameter. Its identity, version and no-gradient state are checked throughout fitting boundaries. Each adapted arm must exhibit nonzero adapter gradient and a changed adapter tensor.
- Each trained checkpoint is reset and reloaded before evaluation; both probe vectors must reproduce exactly. Disabling all adapters after fitting also has to reproduce the original probe state and LM logits. These are explicit probe equalities, not an assertion that every possible sentence was tested.
- The full comparison includes the frozen prefix and seven original learned controls, plus the four fitted arms. It checks original decisions on two older 720-row guards and evaluates all 576 new construction rows. The independent CPU audit re-executes the saved decisions. A [separate component replay](../../../eval/experiments/pronunciation_editor/ROLE_COMPONENT_REPLAY.md) holds the trained head fixed to measure the contribution of enabling its adapter on cached **old** guards.

This architecture has one numerical anchor, a bounded menu, full provided text context and a deterministic verbalizer. It has no learned streaming commitment, pronunciation-preference head, voice input or listening supervision. Generalization to new contexts, other role vocabulary or human listeners requires evidence separate from successful training and from earlier natural-text judge scores.
