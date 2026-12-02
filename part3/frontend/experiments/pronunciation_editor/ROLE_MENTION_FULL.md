# Fixed full comparison: does the governing mention improve Tamil?

Written after source eligibility was measured and before observing a fitted
pointer on any development or guard example. The [pilot](ROLE_MENTION_POINTER.md)
establishes source binding, reproducible baselines and training feasibility.
Only submit the full comparison after independently auditing a successful
pilot; a pilot training loss is not an admission criterion.

**Primary comparison.** Use the same 1,152 broad training rows in all six
existing training constructions across English, Hindi and Tamil. Train the
two rank-32 pointers from scratch, using a common seed-4 zero-query
initialization, one shuffled pass over all 288 four-row cells, AdamW
0.0002/0.01 and gradient clip 1. Keep the trained 155/192 broad head and the
bare Sarvam model fixed. The actual arm uses both mentions' token means in
that source. The matched control substitutes training means by role identity,
language and whether that role occurs first or second (192 mentions per
bucket). Both retain the same full-prompt state. Do not use validation to
choose a step, scale, threshold or model. There is no numerical rehearsal:
the pointer cannot fire on any example in the previous numerical guard and
the original broad head cannot move. This differs from earlier broad-head
training, which did include rehearsal.

**Verification before fitting.** Use the same eight-row feature batches as
the completed study on the 576 exposed construction rows and 720 older context
rows. For each of the 288 pilot sources verify all pooled/full hidden states,
the original index logits, source spans and reference broad-head scores against
the pilot; source states and original index logits must be identical, broad
scores within 0.001 and all legal argmax decisions unchanged. Check the 1,296
eligible development/context decisions against the 190627 broad head, allowing
up to 0.001 absolute legal score drift and zero changed decisions. The 720
ineligible numerical rows must reuse that run's complete hash-pinned predictions
and be re-executed from their saved legal choices.

**Frozen measurements.** Report factual complete edits per language, identifier
and quantity, six Tamil construction families, prior context/numeric guards,
leading-zero identifier recall, fixes/regressions, and both-correct versus
relation-satisfied scores on each of the three source-mutation types. Compare
actual minus prototype and actual minus frozen broad, with the fixed 4,000
draw family bootstrap over six constructions; report family effects regardless
of direction. These are descriptive exposed-development comparisons.

For a separate fresh confirmation to be justified, the actual arm must beat
both controls on Tamil with both family-interval lower bounds positive, improve
Tamil identifier recall above 69/96 without lowering quantity below 86/96,
preserve English and Hindi construction accuracy and older Tamil context
against the frozen broad head, and reproduce every numeric guard decision.
No fresh confirmation or listening is part of this run. The 600 natural
held-out spans remain sealed. With only two named role phrases per language
these results cannot establish open-vocabulary generalization.

The full allocation is measured from the completed pilot, using its startup
and reporting wall, 2,448/288 times the frozen feature-loop time, eight times
the two fit loops, and a 25% margin. Round up to the next minute and document
the actual request. Archive both fitted checkpoints, trajectories, sufficient
feature arrays, predictions, and cohort-order bindings for CPU replay.
