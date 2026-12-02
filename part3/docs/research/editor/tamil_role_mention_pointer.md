# Tamil role mention pointer: architecture, controls and evidence

**Question.** The [previous broad head](tamil_role_generalization.md) scored
155/192 on six new Tamil constructions, including 69/96 identifier and 86/96
quantity readings. In each sentence both possible field names appear; an
instruction says which field owns the number. For instance, “the value came
*from* item count and went *to* reference code; read it under its destination”
calls for a digit-by-digit reading. Swapping the two names changes the answer
without changing the digits. The model must read the relation, not merely find
the field names. The experiment asks whether giving the model a representation
of each field *in this sentence* adds information beyond its full-sentence head.

**Result.** On the same 192 Tamil constructions the frozen broad head remains
best: **155/192 (80.7%)**. Training the pointer on real mention states gave
**134/192 (69.8%)**; training it on mean states gave **147/192 (76.6%)**.
The real-mention pointer correctly read 13 more identifiers (69→82/96), but
34 fewer quantities (86→52/96). It lost overall on each of the six construction
families and dropped from 189 to 174/240 on the older Tamil context set.
The cluster job **190687** finished in 363 seconds; an independent CPU check
reconstructed all 6,048 decisions. The [full comparison](tamil_mention_full_result.md)
gives the paired intervals and other languages. Keep the broad head as the
experimental reference; this pointer did not qualify for a fresh confirmation.

Holding the *same trained pointer* fixed tells a different, narrower story.
Using real states instead of means fixed 12 readings and regressed seven
(129→134/192); swapping the two states gave 93/192. The pointer did use the
input, but this small benefit within one checkpoint did not outweigh the
loss against the original head or the separately trained matched control.
None of these figures measures speech naturalness.

Two actual exposed Tamil examples from the preceding study illustrate both
directions of the tradeoff. The source
“பதிவு செய்யப்பட்ட மதிப்பு 091763. பதிவு «மொத்த எண்ணிக்கை» புலத்திலிருந்து
«அடையாளக் குறியீடு» புலத்தை அடைந்தது. சென்றடைந்த புலத்தின்படி படிக்கவும்.”
directs the reader to the destination, the identifier field. The initial
wide head chose a quantity; the broad head chose DIGITS and produced
“பூஜ்யம் ஒன்பது ஒன்று ஏழு ஆறு மூன்று”. On the route to the **quantity** field
in `role_constructions_v1:dev:route:ta:1:0:QUANTITY:1`, the initial head had
correctly treated `038979` as 38,979; the broad head switched to DIGITS and
spelled out the leading zero. Both are examples of text execution, not
recorded listener judgments.

**What stays fixed.** The practical MuRIL tagging/regex frontend still serves
as before. This research branch uses the bare 23,572,403,200-parameter Sarvam-M
instruction model. It also freezes the 1,313,547-parameter broad head trained
in the cluster job 190627. It does not load that study's attention adapters. The
existing source parser, shuffled legal menu, execution rules, and spoken
realizations are unchanged. The new trainable component can change only the
relative scores of two existing operations. It cannot write digits or words.

```mermaid
flowchart TD
    A["Source text + language"] --> M["Enumerate legal edits and construct the existing prompt"]
    A --> L["Locate both field names; do not select an answer"]
    M --> B["Frozen Sarvam: full-prompt state and source token states"]
    B --> H["Frozen broad head: original legal edit scores"]
    L --> E["Bind both character spans to actual tokenizer offsets in the source field"]
    B --> E
    E --> R["Mean token state for each mention"]
    B --> Q["Shared query from full-prompt state"]
    R --> P["Shared key per mention"]
    P --> S["Compare two query–key scores"]
    Q --> S
    H --> V["Adjust DIGITS and QUANTITY; keep other scores"]
    S --> V
    V --> O["Highest-scoring legal edit → deterministic spoken form"]
    L -->|Missing or ambiguous| F["Use frozen broad scores unchanged"]
    H --> F
    F --> O
```

**From characters to a choice.** The locator matches exactly one standalone
occurrence of each known field name. For Tamil these are `அடையாளக் குறியீடு`
and `மொத்த எண்ணிக்கை`. Extra occurrences, incomplete words and unsupported
number syntax abstain. The inference prompt includes the original source,
language and legal menu only. The loader substitutes a neutral row ID because
the corpus IDs encode the answer. It converts character spans through JSON
escaping and actual tokenizer offsets in the top-level source field; repeated
strings in the instructions or menu cannot become mention features.

Let **h** be the 5,120-dimensional final prompt state, and **m₁**, **m₂** the
mean final-layer states of the tokens overlapping the identifier and quantity
phrases. A mention's token states see only their causal prefix. **h** sees the
rest of the sentence, including instructions that come after both mentions.
Here “prefix” is the serialized **prompt**, not just the prefix of the natural
reply: the legal menu comes before the source text, includes the numeral, and
its order is seeded from the entire source. A mention state can therefore
reflect this information even if the numeral appears later in the raw reply.
Both experimental arms share the prompt and broad scores, but the comparison
cannot by itself attribute a difference exclusively to the neighbouring words.
The [earlier menu-order control](tamil_role_generalization.md) was weak; this
architecture still cannot be interpreted as a streaming commit policy.
The shared linear maps **Q** and **K** are 32 × 5,120 each, without biases:

```text
u₁ = dot(Qh, Km₁) / sqrt(32)        u₂ = dot(Qh, Km₂) / sqrt(32)
d  = (u₁ − u₂) / 2
DIGITS   score = original DIGITS score   + d
QUANTITY score = original QUANTITY score − d
COPY and other legal scores retain their original values.
```

All **327,680** new parameters are learned by cross-entropy on a legal factual
edit. Q starts at zero, so the initial predictions reproduce the frozen broad
head exactly. K starts from the same seeded initialization in both conditions.
There is no extra human role annotation: the mechanical target already tells
us whether the span is an identifier or quantity. The architecture changes
what the model can use to make that choice. It is not a word-by-word TTS
duration model and does not control pause placement.

**What makes the comparison informative.** The *actual* arm uses the two
mention vectors from this source. The *prototype* arm swaps in two means from
training only, matched by language, role type and first/second position.
It still sees the same full-sentence state, role types, order, broad head
scores and loss. Both arms use one pass of the same cells, rank, optimizer and
initialization. The third control is the unchanged broad head. Frozen
decisions are replayed before fitting, all comparisons use the final step,
and every predicted fact is executed against the source. The mean-mention
control tests the incremental value of the local representations; even a win
does not prove that a particular token *caused* a decision. See [the pilot
protocol](../../../frontend/experiments/pronunciation_editor/ROLE_MENTION_POINTER.md)
and [the predeclared full comparison](../../../frontend/experiments/pronunciation_editor/ROLE_MENTION_FULL.md).

**Prior work and scope.** [Pointer Networks](https://arxiv.org/abs/1506.03134v1)
use attention to choose positions in an input; [Lee et al.](https://aclanthology.org/D17-1018/)
score contextual spans and antecedents for coreference. Neither is evidence
about this Tamil pronunciation task. The tested contribution is narrower:
can ranking two *source* mentions improve selection of a fact-preserving
**executable pronunciation edit** beyond a strong full-prompt model and a
control with exactly the same capacity? The literal locator covers these
authored roles; performance on arbitrary phrases, spontaneous text and new
voices remains unknown.

**Evidence before full scoring.**

| Check | Result | What it tells us |
|---|---:|---|
| Tamil source coverage | 192/192 new construction rows, 240/240 old context rows | Both spans locate; active role is first exactly half the time |
| Older numerical guard | 0/720 eligible across languages | Use previous head unchanged; its accuracy remains 718/720 if replay matches |
| CPU local-word selector, broad training | 104/192 Tamil vs 96/192 using means | Local context alone is much weaker than the 155/192 full-sentence head |
| The cluster pilot 190667 | 141 s on one A100, exit 0; 48.03 GB peak | Both 327,680-parameter arms learned for 36 steps; independently reloaded |
| Independent CPU replay | 576 source bindings, zero changed decisions in 144 prior development rows (48 Tamil) | Broad legal scores matched within 0.00000382; no fitted pilot scores on development |

Before observing the full pointer results, a [fixed-checkpoint diagnostic](../../../eval/experiments/pronunciation_editor/ROLE_POINTER_INTERVENTION.md)
also separated the 192 Tamil examples by where the numeral occurs. There are
48 examples in each role × position cell. For identifiers before both field
names, the original wide head → trained broad head changed **20→36/48**;
for identifiers after both names, **15→33/48**. Quantity recall changed
**48→41/48** before and **48→45/48** after. Thus the identifier gain holds
in both placements. Script and mutation type also vary across these cells;
this does not isolate a causal effect of moving a numeral.

**Coverage on actual validation text changes the interpretation.** Before the
full GPU result, a [source-only scope audit](../../../eval/experiments/pronunciation_editor/role_mention_scope.py)
reconstructed the raw reply from every previously exposed validation span and
verified the original text hashes. Of **383 Tamil-English spans in 361 distinct
replies**, **zero** replies contained either exact field name in any of the
three supported languages, even after NFC normalization and case folding.
The same was true on the 203 distinct Hindi-English replies. Across the two
pairs there were **0/564** eligible distinct replies (**0/600** span
contexts). In Tamil-English, **291/361** replies also contained multiple
numerical anchors. This is an observation on raw validation words, before
transliteration; it is not a new held-out reading or audio score.

Even a successful pointer on the six authored constructions would therefore
not improve this natural validation set via the current source locator.
For a practical successor, let the tagger propose **which numeral** to read,
retain its full reply context, and score contextual cues without requiring
the two fixed field names (allow one or no explicit cue). Freeze the detector
on training sources; measure eligible coverage, introduced errors and
fallbacks on fresh sources. A broader dictionary or blind transliteration of
these same two phrases is not supported by this audit. The [full scope
counts](../../../outputs/retrieval_research/diagnostics/role_mention_natural_scope_v1/report.json)
separate spans, unique replies, language pair and reading language.
The [natural-span follow-up](tamil_natural_anchor_scope.md) tests a concrete
alternative on those raw sources and shows why partial fact overlap is an
overly optimistic coverage measure.

The [full result page](tamil_mention_full_result.md) records the failed 190676
attempt and its corrected job **190687**. The design uses all 1,152 training rows (288 updates per arm),
576 exposed development rows, and the two prior 720-row guards. No fresh
confirmation, natural held-out replies or listener ratings enter this study.
The [pilot audit](../../../outputs/retrieval_research/runs/editor_role_mention_pilot_01/out/independent_mention_pilot_v1.json)
and the [local diagnostic](../../../outputs/retrieval_research/diagnostics/role_mention_lexical_v1/report.json)
preserve the numerical evidence above.

**Reproduce the CPU checks.** From the root of the nested Part 3 repository:

```bash
DATA=dataset_generation/data/pronunciation_editor/out
RUNS=outputs/retrieval_research/runs
DIAG=outputs/retrieval_research/diagnostics
.venv/bin/python -m frontend.experiments.pronunciation_editor.role_mentions \
  --data-root "$DATA" --out "$DIAG/role_mention_coverage_v1/report.json"
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m eval.experiments.pronunciation_editor.role_mention_audit \
  --run "$RUNS/editor_role_mention_pilot_01" --data-root "$DATA" \
  --out "$RUNS/editor_role_mention_pilot_01/out/independent_mention_pilot_v1.json"
```

The first command rechecks source eligibility. The second binds the local
archive and checkpoints to the completed cluster execution and replays the
initial head and fitted training probes. The lexical control and direct
intervention write to fresh diagnostic directories; their individual protocols
specify the train/test boundaries. The collector only pulls the two already
recorded full attempts, runs the CPU audit and fixed-checkpoint intervention,
and writes the result card. It cannot submit another run.
