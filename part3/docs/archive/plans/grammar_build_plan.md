# Plan: building WFST grammars for the facts that matter

> **Update 2026-11-03 (read first).** This plan was written against the agent-written 500-reply eval and the p3 markup, which are now
> **obsolete** (`docs/tags.md`, AGENTS.md). Changes since: (1) the test bed is the **real, Gemma-tagged `gemma_v1` data**
> (`frontend_pipeline/eval/spans/`); grammars are developed on its `dev` split and measured once on `test_in` / `test_b` / `test_c`.
> (2) **MEASURE always includes the unit** (number + unit is one span). (3) Real formats have a far heavier tail than the eval
> suggested (top-100 shapes cover only 69% of MEASURE), so grammars are **compositional** and a **deterministic fallback**
> (`normaliser/wfst/fallback.py`) guarantees a reading for every span: coverage is 100% by construction and the number to optimise is
> the **grammar-proper share**. (4) **Generate then truncate by weight**: a grammar produces its whole weighted lattice (a date: 145
> readings) and `nbest` keeps the lowest-cost k. (5) The grammars of section 4 are built (`normaliser/wfst/{cardinals,money,clock,dates,
> ordinals,measure,percent,ranges,codes,letters}.py`, one entry point `normaliser/wfst/api.py`); results and the comparison with Member B's
> regex frontend: `experiments/wfst_grammar_run/` and `docs/reports/wfst_grammars_real_data.pdf`. Sections 1-9 below are kept as the
> original reasoning; where they cite the 500 replies or p3 specs they are superseded.

Status: planned 2026-11-02, grounded in two experiments: `experiments/fact_inventory` (what matters, how varied, how wide)
and `experiments/grammar_spike_money` (does a factored grammar reproduce the reference exactly, and what does it cost).
Context: `docs/plans/wfst_bert_rerank.md` (why n-best), `docs/normaliser.md` (what exists), `experiments/LOGBOOK.md`.

## 1. What matters, with evidence

Sources: the 500 agent-written eval replies (1,155 facts), the 425-row token gold (190 real sentences), and a regex census of the
109k-row real pool (social / code-mixed text, **not** agent messages, so it shows what real writers produce, not what an agent emits).

| class | eval facts | real text (pool, per 1k rows) | gold-425 spans (real / all) | distinct written shapes (eval) | top-5 shapes cover | accepted readings per fact (mean / p90 / max) | depends on |
|---|---|---|---|---|---|---|---|
| MONEY | 304 (26%) | 13.2 symbol + 4.3 word | 8 / 224 | 56 | 59% (top-20: 85%) | 26 / 44 / 54 | cardinal, scale words, half-quantity words |
| NUM | 214 (19%) | (counts everywhere) | 70 / 135 | 11 | 95% | 3 / 3 / 5 | cardinal, decimals, ordinals |
| ID | 210 (18%) | phone 8.2 | 2 / 187 | 103 | 36% | 5 / 7 / 7 | letter and digit names |
| DATE | 196 (17%) | 2.7 text + 1.4 numeric | 40 / 285 (DATETIME) | 31 | 73% (top-10: 85%) | 61 / 109 / 109 | cardinal, ordinal, month tables, year styles |
| TIME | 183 (16%) | 24 (noisy) | (in DATETIME) | 37 | 50% (top-20: 90%) | 17 / 24 / 27 | cardinal, quarter words, period words |
| PCT | 32 (3%) | 5.8 | (in MEASURE) | 13 | 69% | 12 / 18 / 18 | cardinal, decimals, quarter words |
| UPI | 16 (1%) | | | 10 | 69% | 6 / 8 / 8 | letter names |
| MEASURE | 0 (units live outside the fact in the p3 markup) | 13.9 | 29 / 123 | n/a | n/a | n/a | cardinal, unit tables |
| ORDINAL, RANGE, FRACTION, PHONE, EMAIL | few | ordinal 6.4, range and fraction noisy | 5 to 25 each | | | | cardinal, tables |

How to read it:
- **Priority = share of eval facts x variety x dependency.** MONEY, DATE and TIME are 59% of eval facts, have the widest formats and need the
  shared number library; NUM is already covered by the cardinal grammar plus small additions; ID, PHONE, EMAIL and UPI are 20% of facts but are
  character-level and format-agnostic (a long tail of shapes does not matter for a grammar that spells characters).
- **Eval vs real text disagree about MEASURE.** The eval has none (the p3 markup keeps units outside the fact) while real text and the 425 gold have many
  (durations like `9 din`, `99%`, `9 gb`). The pipeline needs both, so MEASURE is a real target even though the 500-reply eval cannot score it.
- **Formats have a head and a tail.** NUM: 5 shapes cover 95%. DATE: 10 shapes cover 85%. TIME: 20 shapes cover 90%. MONEY: 20 shapes cover 85%
  (the tail is scale words, paise, glued punctuation, `/-`, `k`). Cover the head first and measure the tail.
- **The accepted-reading sets are wide** (up to 109 per date), because they are a *product of independent choices* (section 2). A production n-best of
  k = 5 is a different object from the accepted set used for checking.

Real-world coverage is the weak point of this evidence: all 190 real gold sentences contain only 40 DATETIME and 8 MONEY spans, and the eval is agent-written.
Section 6 lists the data that would close this.

## 2. What the MONEY spike showed (design findings)

Scope: whole-rupee amounts, three languages, `normaliser/wfst/money.py`.

1. **The reference's accepted set is a product of independent choices**: number language (hi/en/ta) x alternative number forms ("eleven hundred",
   "पच्चीस सौ", "ढाई हज़ार") x currency word and spelling x word order. A factored grammar reproduces it **exactly**: 0 mismatches on 1,892 values (1 to 99,999,999),
   and the canonical reading of each language is always at cost 0.
2. **Keep the stages separate and compose them with the input.** One monolithic FST had 269,064 states and 9.7 s compile time (the number grammar is copied once per
   core x word x order arm). Three stages (PARSE 28, NUMBERS 8,780, CURRENCY 172 states) compile in 1.7 s and answer in about 1.2 ms per fact. This is the Kestrel
   tag-then-verbalise split (crash course section 7): reordering is cheap when stages are composed left to right.
3. **The variety is in the parse stage.** On the 304 real eval amounts, the first narrow version reproduced the reference set for 247 (81%). Of the rest, 29 are scale words,
   5 are paise and **23 were parse gaps** in plain amounts: `.00` decimals, a bare number with no currency sign (the tagger already called it an amount), and the `k` suffix.
   All three were fixed in the PARSE stage in under an hour without touching NUMBERS or CURRENCY: the rerun covers **270 of 304 (89%) with zero parse failures**; the remaining 34 are exactly the two features left out on purpose (scale words, paise).
4. **Dependencies are shared**: the alternative number forms need the Hindi half-quantity words (डेढ़, ढाई, साढ़े N), which are the FRACTION table. Build the number-word library (decimals,
   ordinals, quantity and fraction words) once, before the classes that use it.
5. **Glued punctuation is not the grammar's job** (`₹9,999,`, `₹999.`): strip it in a tokenisation step before parsing.
6. **Accepted set vs n-best**: the same stages give both. All paths with weights ignored = the automatic checker / covering grammar (crash course section 13.5). Weighted shortest paths = the ranked list the context scorer reranks.

## 3. Architecture and conventions (all classes)

```
surface --tokenise/strip--> PARSE (per class) --digits/fields--> NUMBERS / TABLES --words + marker--> VERBALISE (per class) --> readings
                                                                   (shared libraries)        weights = hand costs now, learned later
```
- **Where**: `normaliser/wfst/<class>.py` exposing `stages()`, plus `accept_set(stages, text)` and the shared `nbest`. Shared libraries: `numbers.py` (cardinal done; add decimal,
  ordinal, quantity/fraction words, digit strings), `tables.py` (TSV loaders), curated tables in `normaliser/data/tables/` (NeMo/Kenpath imports are a starting point, not truth).
  Suggested names: `money.py` (done, narrow), `clock.py` (time; avoids shadowing the stdlib `time`), `dates.py`, `percent.py`, `measure.py`, `ordinal.py`, `spell.py` (ID, phone, email, UPI).
- **Fact interface**: keep the reference's spec dicts (`{"type": "amount", "v": ..., "scale": ...}`), so grammars can be compared with `p3lib`. A separate adapter in `frontend_pipeline` maps the 14 shared classes to them.
- **Weights**: canonical reading per language at cost 0; alternative spelling, order or number form +1; mixed languages +2; rare forms +2. These are priors for the BERT scorer, not tuned values.
- **Fallback chain**: grammar parse fails -> `p3lib` renderer -> spelled digits. Never emit a digit or symbol.
- **Export**: pynini is needed to build, not to run; add `normaliser/wfst/compile.py` to write `.far` files for runtime, and stage pynini wheels for the cluster (no internet).
- **Rules from the repo**: paths from `shared/paths.py`; each experiment in `experiments/<name>/` with a README first and a LOGBOOK entry; tests next to the code in `normaliser/wfst/tests/`.

## 4. Per-class build specs (in priority order)

Each class ships: PARSE for the head formats, all readings the reference accepts, the 3 languages, a differential test, and a coverage report. "v1" = head formats and the canonical set; "v2" = the tail.

| # | class | v1 scope (from the shape census) | v2 scope | tables / data needed | effort (person-days, rough) |
|---|---|---|---|---|---|
| 0 | **shared number library + coverage tool** | decimals (`4.5`), ordinals (st/th/वां/ஆம்), quantity and fraction words (सवा/साढ़े/डेढ़/ढाई/पौने, இரண்டரை, "half"), digit strings; a script that runs every class over the eval and prints the E0-style coverage table | negatives, ranges of numbers | quarter-word tables (en/hi/ta), ordinal suffix and agreement tables | 4 |
| 1 | **MONEY** | done for whole rupees (+ `.00`, bare, `k`). Add scale words (lakh, lac, l, cr, crore), paise, `/-`, per-unit (`/kg`, `/month`), Tamil short forms | foreign currencies, word amounts ("rupees five hundred") | currency tables curated (NeMo en 39 / hi 9 / ta 15 rows are uncurated), scale words per language | 3 |
| 2 | **TIME** | `9 pm`, `99:99`, `99 am`, `9:99 pm`, `9 baje`, `99 baje`, `99:99 hrs` (top-7 shapes = 90% at 20); readings: Hindi quarter forms (साढ़े चार बजे / चार बजकर तीस मिनट), English (four thirty / half past four / sixteen thirty), Tamil (நான்கரை மணி / நாலரை மணி), period words, AM/PM spellings | `7.40` (time or decimal: needs the tagger), 24 h with seconds, ranges ("9 to 5") | hour and minute word tables, period words, Tamil clock forms (**speaker review**) | 4 |
| 3 | **DATE** | `99 MON`, `99/99/9999`, `9 MON`, `99/99`, `99th MON`, `99-99-99`, `MON 99`; readings axes: language of day / month / year, order, "of", "the", year style (twenty twenty-seven / two thousand twenty-seven / दो हज़ार सत्ताईस), ordinal vs cardinal day, month name forms (hi, en, ta, abbreviated) | ISO, year only, native month names, `dd-mm-yy` ambiguity (day-first vs month-first policy) | month tables (have), day ordinals, year readings; Tamil date forms (**speaker review**) | 5 |
| 4 | **NUM / ORDINAL / FRACTION** | decimals, ordinal suffixes, `3/4` | negatives, ranges | from step 0 | 2 |
| 5 | **PCT** | `99%`, `9.9%`, "percent" words; readings with quarter words (सवा सात प्रतिशत) | `% p.a.`, per-annum | percent words | 1 |
| 6 | **MEASURE** | curated unit tables (km, kg, g, ml, l, gb, mb, min, hrs, days, din, %, degC) with singular / plural and the number-language x unit-language lattice; durations | compound units (km/h), Tamil case suffix, `C` / `m` / `min` ambiguity (tagger) | **curate** NeMo units (`m` maps to "M", singular only), plural forms | 4 |
| 7 | **ID / PHONE / EMAIL / UPI** | character spelling with grouping policy, letter names, "at the rate / dot", digit-by-digit | "double / triple" styles, URLs | letter-name tables (have) | 3 |
| 8 | **RANGE** | two endpoints joined by to / से / முதல்…வரை, score formats (`156/3`, `2-1`) | | almost no gold: needs a handful of real examples | 2 |
| 9 | **LETTERS / ABBREVIATION** | lexicon-driven (`normaliser/lexicon.py`): spell letters, expand titles; ties go to the scorer | open-vocabulary expansion with an LM | speaker-reviewed lexicon, labelled sentences | 3 (+ data) |
|  | **tooling and integration** | `compile.py` (FAR export), fallback chain, adapter to the 14 classes, pipeline eval with the new grammars | | | 4 |

Total about 35 person-days; with 2 to 3 people, 3 to 4 weeks. Estimates are rough: the MONEY spike (one narrow class, tests, one experiment) took about half a day, but real classes have wider formats and Tamil forms that need speaker review.

## 5. Testing and measurement (every class)

1. **Differential, generated**: sample (written, spec) pairs with the repo's own slot samplers (`sample_amount`, `sample_time`, `sample_date`, ...) at scale (thousands per class); assert that
   the grammar's all-paths set **equals** `accepted(spec)` and that the canonical reading of each language is at cost 0.
2. **Shape tests**: the top-20 written shapes per class from `experiments/fact_inventory/results/inventory.json` must all parse. When a new tail shape appears, add it.
3. **Coverage on real facts**: parse coverage and set equality on the 1,155 eval facts, and on the gold-425 spans (real sentences first), reported per shape and per reason of failure (the spike's table).
4. **No leaks**: no output contains a digit or symbol; failures fall back, never pass through.
5. **Budgets**: compile under 30 s per class, one FST component under about 50k states, under 5 ms per fact, memory noted. Re-measure after each class (the monolithic mistake is easy to repeat).
6. **Exit criteria per class**: at least 98% of eval facts parsed; 100% set equality on covered eval facts; at least 99.5% on the generated grid; all top-20 shapes pass.
7. **Regression**: a small version of each test in pytest, the large grid in the experiment run. The existing `normaliser/tests/run_all.sh` keeps guarding the reference.

## 6. Data and review we need

| need | why | how |
|---|---|---|
| 150 to 300 **real agent messages** (bank, telecom, rail, delivery), scrubbed | all evidence here is agent-written or social text; the real distribution of formats and glued punctuation is unknown | collect with consent or write by hand from real examples; **eval-only**, like NeMo / Svara / Proteno (repo rule) |
| **Native-speaker review** of Tamil and Hindi dates, times, quarter words, honorifics | the oracle (`p3lib`) is our own rule set; a shared mistake is invisible | a one-hour review per language per class, recorded in the table files |
| a written **convention** for when a fact is read in which language (TIME first) | label noise limits the BERT scorer (see the report) | decide, then relabel |
| curated **unit and currency tables** | imported tables have errors | curate once, test every row class |
| a few **tail-format** samples per class (scale words, `k`, `lac`, paise, `hrs`, `/-`) | the head is covered by the shapes, the tail by guesses | collect from messages above |

## 7. Results of the spike after the parse fixes

Rerun after fixing the three PARSE gaps (`.00`, optional prefix, `k` suffix). Details in `experiments/LOGBOOK.md` (2026-11-02 grammar_spike_money).

| measure | value |
|---|---|
| value grid, accepted-set mismatches | 0 / 1,892 |
| canonical reading at cost 0, hi / en / ta | always |
| compile time, stage sizes | 1.7 s; 28 + 8,780 + 172 states |
| ms per fact | 1.26 |
| eval amounts, set identical | **270 / 304 (89%)**; the other 34 are scale words (29) and paise (5), out of scope by design |
| eval amounts, parse failures | 0 (was 23 before the fixes) |
| PARSE stage size | 42 states (was 28) |

## 8. Risks

- **Reference as oracle**: `p3lib` is ours; a shared error passes every differential test. Mitigation: speaker review, plus the real-message eval.
- **Tamil morphology** for dates, times and scale words (sandhi, case suffixes): the cardinal worked as rewrite rules, but dates and times add vocabulary and agreement. Budget review time.
- **Ambiguity is the tagger's** (`7.40`, `1/2`, `St.`): a grammar must not guess; give the tagger the examples.
- **State explosion** if stages are merged or Tamil is crossed with order and spelling: keep the staged design and check sizes.
- **Dependencies**: pynini is not installed on the cluster; stage wheels or ship `.far` files.
- **Label sets**: the grammars use the p3 spec dicts; the 14 shared classes need an adapter (and MEASURE has no p3 spec at all).
- **Time**: about 35 person-days is optimistic if review loops are slow; keep TIME, DATE and MONEY first so a partial result is still useful.

## 9. Immediate next steps

1. Promote `money.py` from spike to v1: add scale words (lakh, lac, l, cr, crore) and paise, the only two uncovered features in the eval (about 2 days).
2. Build the shared number library and the coverage tool (step 0), then TIME and DATE in parallel.
3. Start the real-message collection and the Tamil / Hindi review in week 1; they gate step 2 and 3 exit criteria.
