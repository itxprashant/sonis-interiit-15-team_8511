# bhojpuri: the local plumbing run on a Bhojpuri sentence set

**Question.** Does a Bhojpuri set (the 400-sentence xlsx, Devanagari) run through the frontend, and what does the Hindi-proxy renderer
say on the rows that hold a fact? **Inputs.** The xlsx (not in the repo; outputs go to the ignored `outputs/bhojpuri/`).
**Criterion.** None: there is no gold spoken form, so this is a plumbing check, never a score.

```
python -m eval.experiments.bhojpuri.build "<xlsx>"     # -> outputs/bhojpuri/sentences.jsonl (id, text, has_digit, lang=bho)
python -m eval.experiments.bhojpuri.local_run           # -> outputs/bhojpuri/local_run.jsonl (labels, spoken)
```

Needs `pip install -e ".[frontend]"` (the renderer builds its rule book with `starlark-pyo3`).

**What stands in for what.** `tagger/rule_chunker.py` (regex tier 1) replaces the m_ind tagger, which needs the cluster weights and has no
Bhojpuri head. Every span is labelled `.hi`. The renderer has no Bhojpuri rules: `Lang.BHO` starts from Hindi
(`shared.semiotic.verbalizer_base`), so the run reads with `hi-en`. Years come out as plain cardinals because the chunker types a bare
number `CARDINAL`.

**Not done here (needs the cluster or a native).** m_ind tagging, the questionnaire answering loop, a `bho` rule pack, and any check that the
Hindi readings are Bhojpuri (for example बाईस vs the Bhojpuri form).

## Synthetic set with numbers (`synth.py`, `run_synth.py`)

The 400 real sentences hold only 10 digit rows, so the classes are not exercised. `synth.py` builds 947 rows (60 per class for
CARDINAL, YEAR, DATE, TIME, MONEY, RANGE, PHONE, ID, EMAIL; 120 MEASURE; 56 ORDINAL; 39 FRACTION; 36 LETTERS; 36 NAME; 120 dense rows with
two facts), 70/30 validation/test by class. Exact token labels (`B-MONEY.hi`...), a `facts` list with surface and token span.

```
python -m eval.experiments.bhojpuri.synth [per_class]   # -> outputs/bhojpuri/synth.jsonl (seed 4 via rng_for; deterministic)
python -m eval.experiments.bhojpuri.run_synth           # tag (chunker vs exact labels) + render, per class -> synth_run.jsonl
```

**Provenance (PS section 9).** No model wrote a sentence: Bhojpuri carrier frames are code, slots are seeded generators, labels are exact by
construction. The frames were written by a non-native, so a Bhojpuri speaker must read them (verb forms) before the set is quoted.
**Known limits.** No gold spoken form. Ordinals like `4था` are Hindi-style suffixes; the renderer reads `4था` as चारथा (a miss to
turn into a wrong case once a native fixes the form). The chunker stand-in types bare years, times, ranges and fractions as
CARDINAL, so its tag-exact column is low by design; the render columns use the gold labels.

## Bench adapter (`to_bench.py`)

`python -m eval.experiments.bhojpuri.to_bench` -> `eval/data/bhojpuri/final.jsonl` (rebuilt, never hand-edited; run `synth` first).
The bench reads it with `SET=bhojpuri SPLIT=validation|test`. There is no `bho` pair in the runner: rows are `pair: hi-en` (Bhojpuri as the
Hindi proxy), `lang_actual: bho`. Gold readings are PROVISIONAL Hindi words from the old reading library (independent of the span
renderer); a native must replace the ones that differ. Local check: `stage_items` loads all validation rows (654 hi-en).
