# plain fixes ablation

**Question.** What did "plain fixes" (`bae5208`, `79e62c9`, `338d03b`) cost or gain: short forms expanded only when the tagger said
ABBREVIATION, units spoken only inside MEASURE / FRACTION (or glued, `5kg`)?

**Old route** (`RIME_PLAIN_FIXES=0`, default unset = current): (1) `route.to_reader_labels` ends by expanding short forms on every plain word
(`plain.expand_short_forms`); (2) `plain.spell_units` again speaks a unit word right after a NUM / AMT fact whatever its tag
(pre-v5 unit table only, no `unit_words.tsv`). Caveat: both run on the CURRENT lexicon (`short_forms.tsv`, much larger since `c62f74e`),
so the old route here is more aggressive than the historical one. Tamil plural of the unit comes from the new table.

**Inputs.** eval validation, 1,187 replies. decode = gold tags, e2e = tagger labels (V2 in `outputs/holy/v5_val_base`).
**Rerun / add a column:**

```
.venv/bin/python -m frontend.experiments.plain_fixes_ablation.run_table --arms plain --labels <v5 dir>/labels_tagger.json
```
(`--base` = a finished bench dir with items.json and xlit_*.json; `--arms source` for the source_reader table; ~35 s per run.)

## Result (validation, 2026-11-19, V2 labels)

| arm | decode facts / names / others | reply | e2e facts / names / others | reply |
|---|---|---|---|---|
| old route (`RIME_PLAIN_FIXES=0`) | 95.6 / 90.8 / 88.7 | 94.9 | 93.9 / 90.6 / **85.3** | 92.7 |
| plain fixes (current) | 95.6 / 90.8 / 88.7 | 94.9 | 93.9 / 90.6 / **75.3** | 92.7 |

Moved classes: e2e ABBREVIATION 86.8 -> 44.4, LETTERS 92.3 -> 92.0. Nothing else moves, decode (gold tags) is identical.

**Reading.** On gold tags the two routes are the same, so plain fixes do not help when the tagger is right. They cost 10 points of
e2e "others" because the V2 tagger finds ABBREVIATION with 27% recall: short forms it calls PLAIN are no longer expanded. No fact
or name moved, and no PLAIN / MEASURE class moved, so the "12 MG Road" kind of harm that motivated the change does not show
in validation. The two switches are not separated here (only short forms move). Re-check with the v5 tagger (better
ABBREVIATION/SHORT recall) before deciding.

## Result with a v5 tagger (validation, 2026-11-19 03:55, labels of `e2_v5_plus_v1`, `tagger/experiments/two_level`)

| arm | decode facts / names / others | e2e facts / names / others | reply e2e |
|---|---|---|---|
| old route (`RIME_PLAIN_FIXES=0`) | 95.6 / 90.8 / 88.7 | 94.8 / 90.6 / **87.8** | 94.3 |
| plain fixes, no plain short forms (`RIME_PLAIN_SHORT=0`) | 95.6 / 90.8 / 88.7 | 94.8 / 90.6 / **86.2** | 94.3 |
| **new default**: plain short forms + unit guard | 95.6 / 90.8 / 88.7 | 94.8 / 90.6 / **87.8** | 94.3 |

The v5 tagger finds most short forms (SHORT), but the plain-word expansion still adds 1.6 e2e others (ABBREVIATION 85.0 -> 91.0,
LETTERS 90.4 -> 91.6). All 31 changed replies read by hand: 30 expand a short form the tagger left plain (`Hb`, `Cap.`, `Syp.`, `Vill.`,
`கி.மீ.`, `மு.ப.`, `தொ.பே.`, `COD`, `docs`), 1 reads `GHANTE` as घंटे instead of है; none reads worse. **Decision:** the short-form half
of the old route is back as the default (`route.py`, off with `RIME_PLAIN_SHORT=0`); the unit half of the plain fixes (no unit word after
a number outside MEASURE / FRACTION) stays, since it never moved a score and guards `12 MG Road`. Two adapter goldens changed
(`A/c no.` -> "Account number", `8% p.a.` -> "per annum"). Decided on validation; the test split run (M8) is the check.
