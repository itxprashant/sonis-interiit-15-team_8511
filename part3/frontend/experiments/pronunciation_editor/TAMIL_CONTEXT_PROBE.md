# Can the existing MuRIL encoder transfer to new Tamil cue words?

On the double-role replies, the learned evidence + typed-year editor passed
96/96 with familiar cues, 96/96 with new inflections, and 20/96 with wholly
different cue heads. Test a change to the *representation*, keeping the
512 original balanced training targets, local window, decision threshold and
practical output rules fixed. This is distinct from the earlier masked MuRIL
program-choice study: these are numeric role choices in ordinary clauses,
without literal English field descriptors or an instruction prompt.

Replace the numeral with the public MuRIL tokenizer's single [MASK] token.
Keep at most the same five tokens on either side of the same clause. Do not
send the raw numeral, other clause, gold role, split, or template ID to
the encoder. Deduplicate identical masked source contexts. Keep the public
encoder frozen, with the same weight checksum as the live spelling reranker.
Compare (1) mean raw input token embeddings of the context words, (2) the
final contextual state at [MASK], (3) the mean of the final context-word
states. Exclude special tokens and the target mask from both means. Empty
means are zero. Verify singleton-versus-batch extraction on independent
contexts. First run a source-only compatibility sample on the cluster.

For each representation apply a train-fitted per-dimension standardization
and the same L2 logistic regression (C=1, seed 4, tolerance 1e-8); no tuning
or encoder update. Compare posterior confidence >=.70 and agreement at the
same threshold after subtracting the logit of the empty [MASK] clause.
The best earlier character model with the same checks is the control;
do not select a winning arm on the primary data and relabel it as fresh.

Score all 576 already-exposed ordinary development sites, the prior 144 hard
stress controls and 96 neutral/matched controls. Also freeze 96 new authored
comparisons *before fitting*: four previously unused whole ID heads (a gate
password, lock passcode, file index number, ticket serial number) versus four
count heads (seats, pages, requests, passengers). Use three carrier frames
and four matched digit strings per pair/frame. Tamil compounds may share
characters with training cues; report per-head results and genuine errors
and abstentions. For all arms also replay complete 288 authored replies and
69 original eligible natural replies using the existing archived practical
GPU outputs, with identical alignment, equivalent-reading, grouped-digit
and typed-year safeguards. With no human labels on broad natural text,
report intervention counts there, not accuracy.

Frozen before any new GPU feature extraction or fitting: 451 unique masked
strings (source SHA `9904827c5bbe96a491a83514a7e00f9ffcaaa27f23e82e4d2ba1cba67de382b7`);
12 train-only compatibility strings; 96 fresh rows SHA
`7408971878e7e9e59f6c6ca14af47a26c9495dcbe08ea6fb86b939208ec2532c`.
Require float32, batch/singleton maximum absolute drift <= 0.001, no truncated
words, identical public MuRIL weights, and no labels on the encoder invocation.

Before seeing the pilot or fitting any head, also send the 96 fresh *raw
complete replies* to the already validated practical frontend (separate
allocation and code path). This permits a full-output comparison on the
new heads themselves. Numeric strings are visible only to the incumbent
renderer/executor; they never enter the contextual role features.

[Khanuja et al., *MuRIL: Multilingual Representations for Indian Languages*](https://arxiv.org/abs/2103.10730)
describe the pretrained encoder. This experiment asks whether that existing
representation changes a particular downstream decision; it is not a novel
encoder or an extension to MuRIL pretraining. The build's older masked
program-choice result did not solve context binding on a different task
([checkpoint, §6](../../../docs/research/editor/part3_research_checkpoint_2026_11_18.md)).
