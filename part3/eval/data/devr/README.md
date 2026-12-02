# dev-R: the renderer's development set

1,312 Gemma-written agent replies (629 hi-en, 683 ta-en). It is harder than `eval/data/clean/`, but every row should still be a
reply that a deployed agent could believably send. Built so the renderer can be tuned without reading the eval set.
Plan and design: `eval/generator/DEVR_PLAN.md`.

| slice | hi-en | ta-en | what it tests |
|---|---|---|---|
| contrast | 282 | 306 | a surface whose reading depends on context (`130/85` BP vs address, `5th` kist vs floor, `4.30` time vs price); 210 complete pairs |
| dense | 147 | 183 | 4-7 spans per reply that interact (time ranges, scale + per-unit, codes next to counts), long-tail domain formats |
| core | 200 | 194 | all classes in hard registers (terse SMS, lowercase, IVR, all caps, formal notices) |

`tune` 923 / `hold` 389 (`splits.json`). Tune the renderer on `tune` only. Read `hold` once per phase gate, with the arm fixed
in advance.

## Files

- `final.jsonl`: one row per reply. `facts` (DATETIME / ID / MONEY / PHONE / RANGE / EMAIL, each with a `value` dict),
  `others` (CARDINAL / MEASURE / FRACTION / ORDINAL / ABBREVIATION / LETTERS / PLAIN), and `planted` (the brief's targeted
  surfaces with meaning, family, decision labels). Every span has `readings` (accepted spoken forms), `preferred`, and
  `dropped` (readings removed by a gate, with the reason).
- `fact_fixes.jsonl`: single-reading fixes from the v7 relabel (118), applied by `python -m eval.curation.fact_fixes devr`; each has `old`, `new`, `action` and a `why`.
- `stats.md`: counts by slice, pair and split, planted meanings, decisions, domains, registers.
- `catalogue.json`: the contrast families and meanings the briefs were drawn from.
- `audit_r1.jsonl`, `audit_r2.jsonl`: the G7 hand audits (150 rows each, disjoint, stratified by slice x pair x family).
- `rare_tokens.md`: Devanagari and Tamil reading words that appear once in the whole set, used for the spelling review.

## How it was made

1. **Gemma 4 31B** (greedy, seed 4) writes replies from briefs. Each brief fixes the domain, register, pair and the spans to plant.
2. Gemma then runs the gates: a realism critic (G2), a blind meaning check (G3), tagging, normalisation, and a value check of
   every reading (G4).
3. **Code gates** (`eval/generator/readings.py`, `settle_row`, run by the check stage and again at freeze):
   - planted checks
   - years, clocks, fractions, durations and counts held to their sampled value
   - `k` is a thousand only on count surfaces
   - `N*` is "not out", never "star"
   - a clock window is never read as hours
   - a planted ordinal must precede a noun of the right gender
   - misspelling list (built from the rare-word review)
   - slash abbreviations (`w/o`, `c/o`, `s/o`, `d/o`, `a/c`) must expand correctly
   - stray spans with no digits that read as themselves are removed
4. Dedupe against the eval set, the handwritten slice and the training data (G6).
5. Hand audit (G7, below). A row is dropped if no reading of one of its facts survives, or if the audit rejects its text.

The whole run (1,327 briefs, 1,319 rows passed) is on the cluster under `workdir/member_a/devr_out/`. To rebuild these files from it,
run `python -m eval.generator.devr_freeze <run_dir> --audit-round 2`. An existing audit file is never overwritten.

## Audit (G7)

The gate allows at most 5% defective rows and no wrong values. Fixes go through code, never through hand edits.

- **Round 1** (`audit_r1.jsonl`, 150 rows) found 12 defective (8.0%), over the gate. Ten were wrong alternate readings or classes, two
  were text no agent would send. Every one got a code gate (see `status_after_repair` in the audit file) and the two text rows were dropped.
- **Round 2** (`audit_r2.jsonl`, a fresh disjoint 150) found 6 defective (4.0%), under the gate. All six were repaired in code or dropped, so no
  audited row carries a wrong value. 25 minor notes (awkward but valid alternates, e.g. "दो दशमलव दो शून्य लाख" for 2.20 lakh) are
  noted in the audit and not fixed.

Known soft spots:
- Some `preferred` readings for decimal lakh amounts are literal ("one point two zero lakh"). A spoken-lakh alternate is
  always in `readings`.
- Alternate readings sometimes mix scripts.
- Score on `readings`, not on `preferred` alone.
