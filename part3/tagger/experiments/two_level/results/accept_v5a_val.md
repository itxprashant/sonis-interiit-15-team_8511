# prompt v5a acceptance on validation (1187 of 1187 rows labelled ok)

| group | class | n | v3e tag_ok % | v5a tag_ok % (rows labelled) |
|---|---|---|---|---|
| fact | DATETIME | 462 | 98.7 | 98.9 (462) |
| fact | EMAIL | 218 | 99.5 | 99.5 (218) |
| fact | ID | 497 | 98.8 | 99.2 (497) |
| fact | MONEY | 389 | 97.7 | 97.9 (389) |
| fact | PHONE | 221 | 99.5 | 100.0 (221) |
| fact | RANGE | 208 | 47.6 | 99.0 (208) |
| name | NAME | 595 | 87.6 | 87.6 (595) |
| other | ABBREVIATION | 401 | 27.4 | 75.3 (401) |
| other | CARDINAL | 163 | 66.3 | 76.7 (163) |
| other | FRACTION | 198 | 67.2 | 68.2 (198) |
| other | ID | 124 | 49.2 | 45.2 (124) |
| other | LETTERS | 261 | 78.5 | 82.8 (261) |
| other | MEASURE | 194 | 98.5 | 95.9 (194) |
| other | ORDINAL | 187 | 84.5 | 96.8 (187) |
| **fact** | all | 1995 | 93.4 | 99.0 (1995) |
| **name** | all | 595 | 87.6 | 87.6 (595) |
| **other** | all | 1528 | 63.2 | 78.6 (1528) |

Residual v5a misses (projected to 14 classes):
- NAME 74: 69 are names inside an email / UPI token (the whole token is EMAIL; token-level tags cannot split it). Scorer-definition limit.
- FRACTION 63: 60 are a fraction before a unit (`2½ kg`, `1/2 litre`), tagged MEASURE; the gold calls the number FRACTION.
- other ID 68: product / model names and seat / gate / token numbers (`S24PLUS`, `gate 2`, `seat 42`): gold calls them ID, v5a CARDINAL or PLAIN.
Decision (00:16 IST): v5a accepted; Gemma jobs continue unchanged.
