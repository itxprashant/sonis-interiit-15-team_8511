# final_v7 rescore: current taggers vs old and new gold (validation)

## Summary

- m_ind: micro F1 old gold 82.9, new gold in 14 tags 89.8 (+6.8), new gold in v16 leaves 89.6. Biggest per-class shifts (14-tag): RANGE +32.6, MEASURE +27.3, CARDINAL +24.1, FRACTION +19.0, DATETIME -8.3.
- L_final: micro F1 old gold 83.2, new gold in 14 tags 90.2 (+7.0), new gold in v16 leaves 90.1. Biggest per-class shifts (14-tag): RANGE +32.3, MEASURE +27.7, CARDINAL +25.5, FRACTION +19.1, DATETIME -7.0.
- The models emit v16 leaves (TITLE, SHORT, SCORE); the 14-tag rows map them down with TO14 on both sides.
- Old-gold spans: `span_runs` over the runner's gold labels; new-gold spans: the v7 `spans` field (adjacent same-leaf facts stay two spans).

## m_ind
`outputs/v5_renderer/bench/mind_val/labels_tagger.json`, 1187 validation rows. Exact span = same start, end and class.

### Exact-span F1 per class (14-tag space unless noted)

| class | old gold n | old F1 | new gold n | new F1 | dF1 | v16 n | v16 F1 |
|---|---|---|---|---|---|---|---|
| ABBREVIATION | 533 | 83.9 | 549 | 88.3 | +4.4 | 0 | 0.0 |
| CARDINAL | 175 | 59.1 | 173 | 83.2 | +24.1 | 135 | 80.6 |
| DATETIME | 491 | 88.3 | 464 | 80.0 | -8.3 | 464 | 80.0 |
| EMAIL | 219 | 97.0 | 217 | 97.0 | -0.0 | 217 | 97.0 |
| FRACTION | 199 | 69.6 | 132 | 88.6 | +19.0 | 132 | 88.6 |
| ID | 634 | 82.5 | 537 | 89.7 | +7.2 | 537 | 89.7 |
| LETTERS | 372 | 75.2 | 415 | 76.6 | +1.4 | 415 | 76.6 |
| MEASURE | 293 | 66.6 | 284 | 93.9 | +27.3 | 284 | 93.9 |
| MONEY | 409 | 89.8 | 392 | 95.6 | +5.8 | 392 | 95.6 |
| NAME | 548 | 92.0 | 515 | 94.5 | +2.5 | 515 | 94.5 |
| ORDINAL | 188 | 98.9 | 185 | 98.7 | -0.3 | 185 | 98.7 |
| PHONE | 222 | 93.3 | 234 | 96.8 | +3.6 | 234 | 96.8 |
| RANGE | 281 | 63.5 | 207 | 96.1 | +32.6 | 207 | 96.1 |
| SCORE | 0 | 0.0 | 0 | 0.0 | +0.0 | 38 | 87.4 |
| SHORT | 0 | 0.0 | 0 | 0.0 | +0.0 | 306 | 78.2 |
| TITLE | 0 | 0.0 | 0 | 0.0 | +0.0 | 243 | 98.0 |
| MICRO | 4564 | 82.9 | 4304 | 89.8 | +6.8 | 4304 | 89.6 |

Micro P / R / F1:

- old gold (14 tags): gold 4564, predicted 4310, exact 3679; P 85.4 R 80.6 F1 82.9
- new gold (v7 -> 14 tags): gold 4304, predicted 4310, exact 3866; P 89.7 R 89.8 F1 89.8
- new gold (v7 leaves, 16-leaf output): gold 4304, predicted 4310, exact 3861; P 89.6 R 89.7 F1 89.6

Span-lang accuracy on exact matches (language of the first token):

- old gold (14 tags): 95.5% of 3679
- new gold (v7 -> 14 tags): 94.8% of 3866
- new gold (v7 leaves, 16-leaf output): 94.9% of 3861

### Gold spans lost at the tagger, by class

| class | old gold lost / n | new gold (14) lost / n | v16 lost / n |
|---|---|---|---|
| ABBREVIATION | 112 / 533 | 99 / 549 | 0 / 0 |
| CARDINAL | 65 / 175 | 19 / 173 | 21 / 135 |
| DATETIME | 61 / 491 | 85 / 464 | 85 / 464 |
| EMAIL | 6 / 219 | 5 / 217 | 5 / 217 |
| FRACTION | 90 / 199 | 23 / 132 | 23 / 132 |
| ID | 137 / 634 | 40 / 537 | 40 / 537 |
| LETTERS | 76 / 372 | 97 / 415 | 97 / 415 |
| MEASURE | 100 / 293 | 16 / 284 | 16 / 284 |
| MONEY | 53 / 409 | 21 / 392 | 21 / 392 |
| NAME | 51 / 548 | 20 / 515 | 20 / 515 |
| ORDINAL | 1 / 188 | 0 / 185 | 0 / 185 |
| PHONE | 7 / 222 | 5 / 234 | 5 / 234 |
| RANGE | 126 / 281 | 8 / 207 | 8 / 207 |
| SCORE | 0 / 0 | 0 / 0 | 0 / 38 |
| SHORT | 0 / 0 | 0 / 0 | 100 / 306 |
| TITLE | 0 / 0 | 0 / 0 | 2 / 243 |
| all | 885 | 438 | 443 |

### 15 commonest kinds of new-gold miss (v16 leaves)

| # | gold leaf | kind | predicted | count | example (id, span) |
|---|---|---|---|---|---|
| 1 | LETTERS | edges | LETTERS (merge/shift) | 49 | `abbr:ta-en:048` [7:8] PNR-ல |
| 2 | SHORT | leaf | LETTERS | 46 | `abbr:hi-en:006` [9:10] T&C |
| 3 | DATETIME | edges | DATETIME (merge/shift) | 45 | `abbr:ta-en:023` [6:8] 15/09 தேதியில |
| 4 | SHORT | missed (no predicted span) | O | 32 | `abbr:hi-en:001` [4:5] Teh. |
| 5 | LETTERS | leaf | ID | 31 | `comi_lid_test:0bd631f65ee4` [7:8] कोड:PBH) |
| 6 | DATETIME | edges | DATETIME (split) | 30 | `comi_lid_test:0bd631f65ee4` [9:11] 05:00PM बजे |
| 7 | LETTERS | missed (no predicted span) | O | 13 | `abbr:hi-en:010` [17:18] NACH |
| 8 | NAME | missed (no predicted span) | O | 12 | `abbr:ta-en:028` [1:2] ஆக்னஸ், |
| 9 | ID | leaf | CARDINAL | 12 | `abbr:ta-en:045` [1:2] 13306 |
| 10 | ID | edges | ID (merge/shift) | 12 | `grid:hi-en:008` [0:4] UP 43 AR 4440 |
| 11 | SHORT | edges | SHORT (merge/shift) | 11 | `abbr:hi-en:011` [7:8] C/o |
| 12 | FRACTION | missed (no predicted span) | O | 10 | `balance:hi-en:0022` [9:10] ¼ |
| 13 | ID | leaf | PHONE | 9 | `abbr:ta-en:027` [7:8] 813640192111 |
| 14 | MEASURE | edges | MEASURE (merge/shift) | 8 | `balance:hi-en:0092` [20:22] do din |
| 15 | NAME | edges | NAME (merge/shift) | 7 | `grid:hi-en:049` [1:2] Rubina, |

## L_final
`outputs/v5_renderer/bench/lfinal_regex/labels_tagger.json`, 1187 validation rows. Exact span = same start, end and class.

### Exact-span F1 per class (14-tag space unless noted)

| class | old gold n | old F1 | new gold n | new F1 | dF1 | v16 n | v16 F1 |
|---|---|---|---|---|---|---|---|
| ABBREVIATION | 533 | 83.9 | 549 | 88.1 | +4.2 | 0 | 0.0 |
| CARDINAL | 175 | 59.4 | 173 | 84.9 | +25.5 | 135 | 83.5 |
| DATETIME | 491 | 87.8 | 464 | 80.8 | -7.0 | 464 | 80.8 |
| EMAIL | 219 | 97.0 | 217 | 97.0 | -0.0 | 217 | 97.0 |
| FRACTION | 199 | 69.5 | 132 | 88.5 | +19.1 | 132 | 88.5 |
| ID | 634 | 83.8 | 537 | 90.7 | +6.9 | 537 | 90.7 |
| LETTERS | 372 | 74.9 | 415 | 76.6 | +1.7 | 415 | 76.6 |
| MEASURE | 293 | 66.6 | 284 | 94.2 | +27.7 | 284 | 94.2 |
| MONEY | 409 | 89.8 | 392 | 96.1 | +6.3 | 392 | 96.1 |
| NAME | 548 | 93.6 | 515 | 96.0 | +2.4 | 515 | 96.0 |
| ORDINAL | 188 | 98.4 | 185 | 98.1 | -0.3 | 185 | 98.1 |
| PHONE | 222 | 92.9 | 234 | 96.0 | +3.1 | 234 | 96.0 |
| RANGE | 281 | 63.8 | 207 | 96.1 | +32.3 | 207 | 96.1 |
| SCORE | 0 | 0.0 | 0 | 0.0 | +0.0 | 38 | 87.4 |
| SHORT | 0 | 0.0 | 0 | 0.0 | +0.0 | 306 | 77.6 |
| TITLE | 0 | 0.0 | 0 | 0.0 | +0.0 | 243 | 98.4 |
| MICRO | 4564 | 83.2 | 4304 | 90.2 | +7.0 | 4304 | 90.1 |

Micro P / R / F1:

- old gold (14 tags): gold 4564, predicted 4285, exact 3681; P 85.9 R 80.7 F1 83.2
- new gold (v7 -> 14 tags): gold 4304, predicted 4285, exact 3873; P 90.4 R 90.0 F1 90.2
- new gold (v7 leaves, 16-leaf output): gold 4304, predicted 4285, exact 3870; P 90.3 R 89.9 F1 90.1

Span-lang accuracy on exact matches (language of the first token):

- old gold (14 tags): 95.7% of 3681
- new gold (v7 -> 14 tags): 94.9% of 3873
- new gold (v7 leaves, 16-leaf output): 94.9% of 3870

### Gold spans lost at the tagger, by class

| class | old gold lost / n | new gold (14) lost / n | v16 lost / n |
|---|---|---|---|
| ABBREVIATION | 115 / 533 | 103 / 549 | 0 / 0 |
| CARDINAL | 66 / 175 | 18 / 173 | 19 / 135 |
| DATETIME | 64 / 491 | 82 / 464 | 82 / 464 |
| EMAIL | 7 / 219 | 6 / 217 | 6 / 217 |
| FRACTION | 91 / 199 | 24 / 132 | 24 / 132 |
| ID | 133 / 634 | 39 / 537 | 39 / 537 |
| LETTERS | 78 / 372 | 98 / 415 | 98 / 415 |
| MEASURE | 100 / 293 | 15 / 284 | 15 / 284 |
| MONEY | 49 / 409 | 15 / 392 | 15 / 392 |
| NAME | 46 / 548 | 16 / 515 | 16 / 515 |
| ORDINAL | 3 / 188 | 2 / 185 | 2 / 185 |
| PHONE | 5 / 222 | 4 / 234 | 4 / 234 |
| RANGE | 126 / 281 | 9 / 207 | 9 / 207 |
| SCORE | 0 / 0 | 0 / 0 | 0 / 38 |
| SHORT | 0 / 0 | 0 / 0 | 103 / 306 |
| TITLE | 0 / 0 | 0 / 0 | 2 / 243 |
| all | 883 | 431 | 434 |

### 15 commonest kinds of new-gold miss (v16 leaves)

| # | gold leaf | kind | predicted | count | example (id, span) |
|---|---|---|---|---|---|
| 1 | SHORT | leaf | LETTERS | 50 | `abbr:hi-en:006` [9:10] T&C |
| 2 | LETTERS | edges | LETTERS (merge/shift) | 48 | `abbr:ta-en:048` [7:8] PNR-ல |
| 3 | DATETIME | edges | DATETIME (merge/shift) | 43 | `abbr:ta-en:023` [6:8] 15/09 தேதியில |
| 4 | LETTERS | leaf | ID | 31 | `comi_lid_test:0bd631f65ee4` [7:8] कोड:PBH) |
| 5 | SHORT | missed (no predicted span) | O | 29 | `abbr:hi-en:001` [4:5] Teh. |
| 6 | DATETIME | edges | DATETIME (split) | 29 | `comi_lid_test:0bd631f65ee4` [9:11] 05:00PM बजे |
| 7 | LETTERS | missed (no predicted span) | O | 15 | `abbr:hi-en:010` [17:18] NACH |
| 8 | FRACTION | missed (no predicted span) | O | 15 | `balance:hi-en:0022` [9:10] ¼ |
| 9 | ID | leaf | PHONE | 12 | `abbr:ta-en:013` [5:8] 9063 3060 5203 |
| 10 | SHORT | edges | SHORT (merge/shift) | 11 | `abbr:hi-en:011` [7:8] C/o |
| 11 | ID | leaf | CARDINAL | 11 | `abbr:ta-en:045` [1:2] 13306 |
| 12 | NAME | missed (no predicted span) | O | 9 | `abbr:ta-en:028` [1:2] ஆக்னஸ், |
| 13 | ID | edges | ID (merge/shift) | 8 | `grid:hi-en:053` [4:8] 23 BH 2481 MO |
| 14 | MEASURE | edges | MEASURE (merge/shift) | 7 | `balance:hi-en:0041` [5:8] 2 1/2 ghante |
| 15 | NAME | edges | NAME (merge/shift) | 7 | `balance:ta-en:0328` [1:3] ஆக்னஸ் ராமச்சந்திரன், |

