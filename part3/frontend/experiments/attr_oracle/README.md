# attr_oracle (tagger v6, goal 2, 2026-11-19)

**Question.** If the tagger gave the renderer the gold v6 subclass context (`ORDINAL.fem`, `ID.as_number`, `SCORE.by`), how many more
spans would the regex renderer read right on eval validation? This is the ceiling for the whole level-2 effort.

**Inputs.** `outputs/holy/v5_val_base` (items, xlit caches); gold attributes from `python -m tagger.experiments.attr_v6.gold_attrs`
(F1 rules: derived by code from the accepted readings of `others`, never trained on); gold labels moved to v16.

**Run.** `python -m frontend.experiments.attr_oracle.run [--labels runs/<arm>/labels_tagger.json ...]` (CPU, ~1 min per arm).

**Criterion.** Attributes are worth a level-2 head only if the gold ceiling is clearly above seed noise (goal-1: ~1.7 pt e2e others)
and no class loses.

**Result (11:20).**

| labels (e2e validation) | facts | names | others | reply |
|---|---|---|---|---|
| gold16 | 96.1 | 90.6 | 90.8 | 95.1 |
| gold16 + gold attrs | 96.1 | 90.6 | **91.2** | 95.1 |
| e2_v5_plus_v1 (goal-1 best tagger) | 95.4 | 90.6 | 88.7 | 94.5 |
| e2_v5_plus_v1 + gold attrs | 95.4 | 90.6 | 89.0 | 94.5 |

+8 others spans, 0 losses: 2 ORDINAL fem (15TH, 18TH), 2 Devanagari 5वां/11वां fem, 2 Section 498A, 2 more. Most of the 26 fem /
40 as_number gold spans are already read right by today's rules. The first run had 4 losses (as_number broke v12.0.3, iOS 17.5,
S24PLUS); `identifier.as_number` now declines digit-separator-digit words and keeps model words. Without attributes the renderer
is byte-identical to HEAD on validation (1,187 replies, two label sets).

**Update (12:45).** After the `attr_ok` shape guards (as_number 1-3 digits, no fleet codes; a written masculine 5वां stands): gold16 +
gold attrs 91.1 (+4: 15TH, 18TH, Section 498A x2, 0 losses); gold16 + Gemma attrs 90.9 (+1, 0 losses; raw Gemma attrs were 90.4 / facts
95.6 before the guards). Run with `--labels outputs/tagger_v6/gold16_gemma/labels_tagger.json`.
