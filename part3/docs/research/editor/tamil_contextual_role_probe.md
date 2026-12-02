# Frozen public MuRIL features for Tamil numeric roles

Does a pretrained representation of the words around a number transfer to cue words absent from the Tamil role training set? We kept the existing frontend, executor, training data and output safeguards fixed. Only the experimental role selector changes. All policies saw the same real practical outputs for each reply.

## Complete text sent to the speech model

The fresh 96 replies cover four code/count cue pairs, three frames and four matched numerical substitutions. “All four” counts wordings for which all four digit substitutions pass the factual reading check. The older 288-reply test requires two different readings of the same digits per reply. Natural changes are counts relative to the money-only frontend, not quality scores.

| Role selector | Fresh ID /48 | Fresh count /48 | Fresh total /96 | All four /24 contexts | Older both /288 | Older unseen /96 | Natural changed /69 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Practical frontend | 26 | 34 | 60 | 4 | 34 | 8 | 0 |
| Character model | 48 | 20 | 68 | 16 | 204 | 12 | 31 |
| Character + evidence agreement | 32 | 34 | 66 | 7 | 212 | 20 | 0 |
| Noun-head lookup | 26 | 34 | 60 | 4 | 182 | 8 | 0 |
| Input embeddings | 46 | 30 | 76 | 17 | 218 | 26 | 12 |
| Input embeddings + agreement | 26 | 37 | 63 | 6 | 98 | 10 | 1 |
| Contextual mask state | 42 | 48 | 90 | 21 | 266 | 74 | 16 |
| Contextual mask + agreement | 42 | 41 | 83 | 17 | 256 | 64 | 14 |
| Contextual word mean | 46 | 41 | 87 | 20 | 253 | 62 | 24 |
| Contextual mean + agreement | 26 | 43 | 69 | 9 | 100 | 23 | 1 |

Each matched pair uses the very same digit string as a code and a quantity. The practical frontend got every zero-prefixed ID and every nonzero-prefixed quantity right, but just two nonzero-prefixed IDs. The contextual probes do not see this surface cue.

| Selector | ID with zero /24 | ID without /24 | Count with zero /24 | Count without /24 | Both uses of same digits /48 |
|---|---:|---:|---:|---:|---:|
| Practical frontend | 24 | 2 | 10 | 24 | 12 |
| Character model | 24 | 24 | 8 | 12 | 20 |
| Character + evidence agreement | 24 | 8 | 10 | 24 | 18 |
| Noun-head lookup | 24 | 2 | 10 | 24 | 12 |
| Input embeddings | 24 | 22 | 12 | 18 | 28 |
| Input embeddings + agreement | 24 | 2 | 13 | 24 | 15 |
| Contextual mask state | 24 | 18 | 24 | 24 | 42 |
| Contextual mask + agreement | 24 | 18 | 17 | 24 | 35 |
| Contextual word mean | 24 | 22 | 19 | 22 | 39 |
| Contextual mean + agreement | 24 | 2 | 19 | 24 | 21 |

## What the selector itself chose

A role must be correct without credit for the incumbent on abstention. Explicit negatives test whether the model declines to intervene, regardless of how the underlying frontend pronounces the number. The arithmetic below is not a proxy for listening preference.

| Selector | Fresh distinct wordings: right / wrong / abstained (24) | Unsupported choices in hard contexts /80 | Unsupported choices in neutral controls /48 |
|---|---:|---:|---:|
| Character model | 15 / 6 / 3 | 64 | 48 |
| Character + evidence agreement | 6 / 0 / 18 | 52 | 0 |
| Noun-head lookup | 0 / 0 / 24 | 0 | 0 |
| Input embeddings | 16 / 3 / 5 | 76 | 48 |
| Input embeddings + agreement | 5 / 0 / 19 | 40 | 0 |
| Contextual mask state | 21 / 0 / 3 | 76 | 42 |
| Contextual mask + agreement | 17 / 0 / 7 | 64 | 30 |
| Contextual word mean | 20 / 1 / 3 | 72 | 42 |
| Contextual mean + agreement | 9 / 0 / 15 | 40 | 6 |

## Reproduction and limits

The public MuRIL encoder stayed frozen. Its source-only GPU run was **190773.cluster**; assigned features from the separate pilot and full runs matched to maximum absolute drift 6.705523e-08. The 451 distinct input strings hide every numeral; 96 distinct training contexts supplied 512 balanced labeled sites. The fresh 24 contexts have no exact training overlap. Every representation used the same train-only standardization and regularized logistic fit. Only the contextual inputs and public, pre-existing pretraining differ from the character model. No pretrained weights were updated.

The code-control cases include Tamil compounds that share fragments with familiar terms. See the [interpretation, independent device replay, and three natural telephone failures](tamil_whole_reply_readers.md#what-the-frozen-muril-context-actually-improves). The 96 rows are not independent recordings or a representative Tamil corpus. Natural replies have no general role gold; an unchanged reply is not an independently proved correct one. No listening test was performed.

The [protocol](../../../frontend/experiments/pronunciation_editor/TAMIL_CONTEXT_PROBE.md) was frozen before fitting. The [research architecture](tamil_frontend_architecture.md) describes the underlying practical system. [Full result with source decisions and final text readings](../../../outputs/retrieval_research/diagnostics/tamil_context_actual_v1/report.json) · [per-head and paired counts](../../../outputs/retrieval_research/diagnostics/tamil_context_actual_v1/comparisons.json) · [checked opposite-role cases](../../../outputs/retrieval_research/diagnostics/tamil_context_actual_v1/case_map.json).
