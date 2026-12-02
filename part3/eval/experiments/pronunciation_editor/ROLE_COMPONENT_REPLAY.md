# What does the trained adapter contribute with the head held fixed?

Specified 2026-11-18 during job 190627, before its full scores/checkpoints
were collected. The primary four-arm protocol remains unchanged. Its comparison
of training the head alone vs training the head and adapters together includes
co-adaptation. A separate, no-fitting intervention can isolate dependence on
the adapter in a given trained checkpoint on the **two older exposed guards**.

Use the existing source-only 1,440-row Sarvam cache from the old group
confirmation (`c972060a664f5fc3e44abbb3c799e785824e2c078dfd8e55992e1df3468e777c`).
Its row manifest and exact model/logit controls are already frozen. There is no
frozen activation cache for the 576 new development rows in this protocol.
On CPU, scored with the original wide source-group formula, first replay all
three historical wide heads against their original legal score vectors and
decisions on every guard. Require exact source menu/bindings, no changed
decisions and max absolute logit error at most 0.001 with float32 CPU arithmetic.
When the independent full-run audit passes, require the same parity on both newly
trained head-only checkpoints vs their allocated predictions. Do not proceed
on partial coverage or parity failure. No use of fresh confirmation.

For each of the two **adapted** full checkpoints, keep the trained head fixed,
but supply the cached *unmodified backbone hidden state and LM index logits*.
Compare its adapter-off decisions against the corresponding allocated adapter-on
predictions. Count all paired fixes/regressions, per-language and per-role
recalls, and retain each legal score/plan. This tests a within-checkpoint
intervention, not the hypothetical result of retraining that head without
adapters or a causal claim about new Tamil constructions. Report both arms
regardless of direction. No new GPU allocation, model selection, speech score,
or change to the primary admission rule.
