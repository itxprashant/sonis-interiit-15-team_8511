# build_data report

real (v1sub) labelled 60000, kept 59826; drops {'eval fact value': 52, '8-gram overlap with eval': 121, 'not ok': 1}; synthetic labelled 59993, kept 59317; drops {'eval fact value': 626, '8-gram overlap with eval': 50}
eval 8-grams 28105, eval fact values 1199
v5_real_train 58554, v5_synth_train 57080, v5_dev 3509, v1sub_rule16 58554, gemma_v1_rule16 296335
rule changes: {'PLAIN->SHORT': 13715, 'word-joined -> RANGE': 1369, 'RANGE->SCORE (slash)': 190, 'dropped: 8-gram overlap with eval': 612, 'dropped: eval fact value': 164, 'dose->SCORE': 1}

| class | real v5a | synth v5a | v1sub rule16 | gemma_v1 rule16 |
|---|---|---|---|---|
| NAME | 19427 | 7702 | 19310 | 93264 |
| LETTERS | 13573 | 15276 | 13982 | 53322 |
| CARDINAL | 12377 | 14627 | 13528 | 26614 |
| DATETIME | 10401 | 15965 | 10529 | 20528 |
| MEASURE | 9921 | 20347 | 10308 | 20420 |
| ID | 7426 | 24693 | 7147 | 14395 |
| MONEY | 5558 | 12038 | 5249 | 10303 |
| SHORT | 3883 | 12552 | 2408 | 11072 |
| RANGE | 2625 | 13669 | 2459 | 5020 |
| ORDINAL | 2005 | 4660 | 1901 | 3864 |
| PHONE | 1577 | 4676 | 1554 | 3049 |
| TITLE | 1099 | 2898 | 859 | 1472 |
| EMAIL | 938 | 2914 | 939 | 1936 |
| SCORE | 522 | 3544 | 69 | 122 |
| FRACTION | 34 | 1619 | 38 | 67 |

rows with no span: real 19.6%, synth 0.9%
