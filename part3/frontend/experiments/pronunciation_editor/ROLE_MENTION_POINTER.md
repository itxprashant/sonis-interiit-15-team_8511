# Next experiment: locate the source mention that governs the number

Protocol 2026-11-18, after [the full construction result](../../../docs/research/editor/tamil_role_generalization.md)
and before running the mention experiment. The frozen broad head scored 155/192
on Tamil (69/96 identifiers, 86/96 quantities). The adapter lowered identifier
recall. We will test whether an explicit representation for each source role
mention can preserve the gains while reducing role reversals.

**Source contract.** Locate the two known role phrases using source text and
language only; ignore target facts, construction IDs and row IDs. Return both
character spans indexed by role type, including their order. Abstain on missing
or repeated terms. Learn the *active* mention; do not hand-code a selector from
word order, construction or distance. Separately derive its training label
from the existing factual operation. This is a new representation of the same
label, not new independent annotation. Measure eligibility per language and
cohort, even when an older guard has no matching role phrase.

**First allocation is a compatibility and learning pilot.** Use the full
study's exact bare Sarvam checkpoint and the frozen trained broad head
(`0619f51484b7c6c2def20347b35559b4c712929b9bec5c1ff27160ac08fb67a2`).
Choose one replicate per language/family using (family index + language index)
modulo repeats; take both orders and all four rows per ordering. This yields
144 broad-train and 144 exposed development rows. Preserve source order and
the original eight-row development batches. No source or target enters an
inference prompt besides what the preceding experiment already permitted.
Bind each matched phrase to the actual tokenizer offsets **in the source
field**, never to a repeated substring in the displayed menu or system
instructions. Pool the final states of overlapping source tokens. The two
mention representations are causal prefix states; also use the full-prompt
state so text after a mention can inform the decision. Archive the two pooled
vectors and full state per row. Verify full forward parity on a real batch and
the old broad head's executed development decisions and legal logits on all
144 rows before any fitting (zero changed decisions; max absolute error 0.001).

**Matched representations.** Freeze Sarvam and the broad head. Compare a new
rank-32 shared mention scorer with (a) the actual source mention vectors and
(b) mean training vectors for that language, role type and mention order.
The latter keeps role identity, order, full-sentence state, parameter count
and objective but removes the context at that particular mention. No validation
vectors in the means. Compute query and key projections, a scaled dot product
per role, and add half their difference to DIGITS and subtract it from QUANTITY;
COPY and other edits retain their original scores. Zero-initialize the query so
the initial decisions exactly reproduce the broad head. Use identical seed-4
initialization, shuffled training cells, step count, optimizer and canonical
edit CE in both arms. The pilot runs one pass over 36 four-row training cells,
AdamW LR 0.0002, decay 0.01, clip 1; verify nonzero gradients and exact
checkpoint reload. Do not score fitted pilot arms on development or use pilot
accuracy as an admission criterion. No changes to existing model files.

Size the one-A100 pilot at 240 s, rounding up to ten seconds from
1.25 × (155 s prior pilot wall + 288/2,016 × 170.957 s measured full frozen
reference + 5.362 s report). Retain the original 600 natural held-out spans
sealed. A successful pilot establishes feasibility only. The full matched
comparison would require frozen inputs, all training/development constructions,
all old guards including fallback coverage, family intervals, and a separate
measured allocation after review. No automatic confirmation or production change.
