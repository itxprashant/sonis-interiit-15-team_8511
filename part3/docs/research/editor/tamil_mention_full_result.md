# Tamil learned pointer: full comparison

This is the result page for the [architecture and pilot](tamil_role_mention_pointer.md).
The study compares a frozen broad head with two matched learned pointers,
one using real mention states and one using training-only mean states. All
figures below refer to constructed or previously exposed text. The separate
[natural eligibility audit](tamil_natural_anchor_scope.md) found no raw
Tamil-English validation reply with either fixed field name; even a positive
constructed result would need a different practical span detector.

The first attempt, 190676, stopped before training (297 s): the live and
serialized source span coordinates used tuples and lists. On all 288 pilot
rows this was the only mismatching field; canonical lists reproduced all
records. The corrected 190687 run checks the actual tokenizer on those rows
before its full forward, retaining every original criterion and tolerance.

<!-- 190687 result start -->

The cluster **190687.cluster** finished successfully in **363 s**. The independent NumPy replay re-executed **6,048** choices.

Source-bound complete edit accuracy, one seed, six exposed construction families. No listening or natural held-out score.

| Frozen head + | Tamil /192 | ID /96 | Qty /96 | Leading-zero ID /60 | Hindi /192 | English /192 | Old Tamil /240 | Numeric /720 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| broad_head | 155 | 69 | 86 | 42 | 127 | 154 | 189 | 718 |
| actual | 134 | 82 | 52 | 49 | 110 | 139 | 174 | 718 |
| prototype | 147 | 76 | 71 | 47 | 116 | 134 | 182 | 718 |

| Tamil paired comparison | Fixed | Regressed | Family interval (percentage points) |
|---|---:|---:|---|
| actual-broad_head | 22 | 43 | -13.54 to -8.33 |
| actual-prototype | 19 | 32 | -9.90 to -3.12 |
| prototype-broad_head | 15 | 23 | -7.81 to -1.04 |

Predeclared eligibility for a separate confirmation: **False**.
Additional exact permitted-reading proofs: 0; other program misses are in unverified.jsonl.

Same trained weights, actual Tamil mentions vs training means: 134 vs 129/192, 12 fixed and 7 regressed. Swapping both states negated the correction.

[Full scores and intervals](../../../outputs/retrieval_research/runs/editor_role_mention_full_02/out/independent_mention_full_v1.json) · [Fixed-weight intervention](../../../outputs/retrieval_research/diagnostics/tamil_pointer_fixed_full_v1/report.json)

<!-- 190687 result end -->
