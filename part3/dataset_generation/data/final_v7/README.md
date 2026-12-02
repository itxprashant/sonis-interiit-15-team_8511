# final_v7

Training data for the final tagger run (plan `docs/plans/final_tagger_run.md` §4-5, schema `shared/tags_v7.py`, conventions
`docs/plans/final_tagger_conventions.md`). Question: which rows, read again by two open models under the v7 conventions, plus mined real
text and generated replies for the thin leaves and context values, train the final tagger (variants A / B, `tagger/experiments/final_v7/`)?
Provenance per step: [`MANIFEST.md`](MANIFEST.md). Run log: `tagger/experiments/final_v7/STATE.md`, `docs/LOGBOOK.md`.

```
lint.py          stored training rows -> schema v7 (rows_v7.jsonl) + a convention lint (flags only)
sets.py          rows_v7 -> the three label sets: read (re-tag: lint hits + a 20% sample), value (value pass only), eval (blind test-gold read)
prompt.py        labelling prompt v7a (16 tags + lang, conventions B / C written in); B_s4's labels
lang_rule.py     the reading-language rules 0-3 for number facts as code (`rule_lang`); fixes.py and `eval/curation/lang_rule.py` use it
fixes.py         F1-F4: deterministic fixes reconcile applies to every kept row (number-span lang by rules 0-2, `No.` + number SHORT, lowercase acronyms LETTERS, lists split)
label.py         labelling client (stdlib): pass 1 tags + langs, pass 2 subhead values (JSON constrained to allowed values)
reconcile.py     stored vs Gemma vs Qwen -> train_v7.jsonl, v5dev.jsonl, synth_dev.jsonl, dropped.jsonl, reconcile.md (--mine, --gen)
mine.py          shape filters over the licensed harvest pool + Sangraha ta -> mine.jsonl (real rows; both models must agree)
cells.py         target cells for generated replies: code-sampled values (slots), minimal pairs, script-vs-language contrasts
write.py         Gemma writes K=5 replies per brief (write); plan check + LID + contamination + dedup + skeleton cap (rows);
                 Gemma naturalness 1-5 (judge); >= 4 (keep) -> gen.jsonl. `dry` prints prompts
gates.py         renderer gate on reconciled generated rows (every fact must be readable under its label; failing forms listed)
swaps.py         value swaps over existing training rows (count / id_contrast / mixed_fraction / dot_clock / decimal_contrast), code only -> swaps/*.jsonl
prompt_v7b.py    labelling prompt v7b = v7a + endterm edits (NAME = any proper noun, mixed fraction, 4-5 digit count, h.mm clock, Bhojpuri); label.py --prompt v7b
prompt_v7c.py    labelling prompt v7c = v7b + C2 conventions (product / model, Unicode math, homographs); label.py --prompt v7c
gazetteer.py     Wikidata (CC0) gazetteer fetch + `slot_values` for generation cells (section below)
name_swaps.py    NAME spans swapped for gazetteer entries (persons; with --categories also places / orgs / brands / works)
name_pass.py     NAME pass (prompt n2): which tokens are proper nouns, one short answer per row, Gemma and Qwen
name_merge.py    merge the NAME pass into stored rows (a token becomes NAME only where both models agree)
relabel_fix.py   deterministic mislabel fixes (tab / aap / maa / abhi) over the merged set + lang-consistency report of the audit's homographs
jobs/label.sh   cluster: serve Gemma or Qwen, label TASKS (eval / read / value / mine / gen)
jobs/gen.sh     cluster: serve Gemma, write + rows + judge + keep
jobs/name.sh    cluster: serve one model, run name_pass.py on the train / dev sets
jobs/reconcile_new.sh  cluster: reconcile the endterm / C2 generated cells (SFX=c2)
jobs/assemble.sh, assemble_c2.sh  cluster: name_merge + swaps + name_swaps into data_fix/ / data_c2/
tests/           pytest: label parsing, reconcile votes and modes, generator slots / plan check / gates, fixes, swaps, name swaps / merge, endterm and C2 cells (`test_endterm.py`, `test_c2.py`)
```

Order: lint -> sets -> label.sh (both models) -> mine -> label.sh mine -> gen.sh -> label.sh gen -> reconcile (--mine --gen) -> gates
-> Sonnet audit of 1,000 rows (<= 5% errors) -> upload train_v7.jsonl + v5dev.jsonl. Outputs live in `outputs/final_v7/` (ignored) and on
The cluster `$W/final_v7/`; nothing here is published (AGENTS.md).

Rules: training text comes from open models (Gemma 4 31B, Qwen3.8-27B), licensed corpora or code; no `claude_synth*` row passes
reconcile (asserted). Eval rows never train: mined and generated rows pass an 8-gram + shared-value filter against validation, test,
hand-written, dev-R, Bhojpuri and the tagger regression suite (`mine.eval_guard`). RNG namespaces: `final_v7_mine`, `final_v7_synth`, `final_v7_sets`, `final_v7_reconcile`, `final_v7_swaps`, `final_v7_name_swap` (seed 4).

## Value swaps (swaps.py, endterm Stage 2)

`python -m dataset_generation.data.final_v7.swaps train_v7.jsonl OUT_DIR [--per-family 3000] [--heldout PATH]` copies existing training
rows and changes one fact value by code (labels stay exact): CARDINAL before a count noun or after total -> 1,000-99,999; ID after an
ID cue -> 4-5 digits (capped at the count family's size, so count:id is 1:1); bare `a/b` FRACTION and `a/b unit` MEASURE -> mixed `w a/b`
(one span, later spans shift); `h:mm` DATETIME with a time cue -> `h.mm`; `d.dd` decimals beside a unit / percent / currency -> another
`d.dd` with mm <= 59. One file per family + `stats.md`; ids `swap:<family>:<orig id>:0`, source `swap`, file `swaps`. Dropped: claude rows,
rows with a held-out word (`tagger/tests/regress/heldout_vocab.json`, skipped if absent), and rows where the renderer cannot read the swapped
span (`gates.render_fails`). RNG `final_v7_swaps` (seed 4). The original row stays in the set.

## Proper-noun gazetteer + name swaps (convention #9: NAME = any proper noun)

`gazetteer.py` builds a licensed gazetteer from Wikidata (CC0): `python -m dataset_generation.data.final_v7.gazetteer fetch [OUT_DIR]`
(default `outputs/gazetteer/`, ignored; `--dry` prints the queries, `--only SUBSTR`, `--force`). Read-only SPARQL GETs, one every few
seconds, retry on 429 / timeout with a higher sitelinks threshold; a finished file is kept on re-run, so an interrupted fetch resumes.
One `<category>.tsv` per list (`qid en hi ta sitelinks category country [hi_src ta_src]`; v1: hi / ta are the item's own labels, empty when missing):
persons by nationality (25 countries, ~150 each), Indian cities / states / landmarks, world cities, countries, Indian companies,
global companies and brands, Indian universities, government bodies, international organisations, Hindi / Tamil films, books and
series. Labels that are short (< 3), bracketed, lower-case common words (`frontend/data/en_words.txt`) or function words
(`function_words.tsv`) are dropped. `OUT_DIR/SOURCES.md` records the queries, date, licence and counts. GeoNames is not used.
`slot_values(category, script, rng, gaz_dir, top=400)` (person | place | org | brand | work; latin | devanagari | tamil) hands later generation
cells a seeded gazetteer value for a brief slot. Since v2 every entry of a category has the same chance: the `top` entries of each file of the
group are pooled and one is drawn uniformly (v1 picked a file first, so each of the 11 states came up far more often than one city; `top=None`
= every entry; the `org` group also draws `org_intl` and `org_world_gov`). The draw is one `rng.choice`, so a run is deterministic given the
caller's rng, but it is not the same sequence as v1's. `cells.pn_value` and `name_swaps.py` only call it or read the files, and need no change
(name swaps draw persons per nationality, not through `slot_values`).

**Gazetteer v2 (2 Dec; `GAZETTEER_DIR` / `name_swaps.py GAZ_DIR` point at it, the v1 folder `$W/final_v7/gazetteer` is untouched):**
files have two more columns, `hi_src` and `ta_src` (free strings; this fetch writes `label|alias|wiki|mr|ne`, empty when nothing was found).
A missing hi / ta spelling is filled from Wikidata only, in this order: the label, an alias (`skos:altLabel`), the hi / ta Wikipedia article
title (a sitelink, a trailing `(disambiguator)` cut), for hi the `mr` then the `ne` label (Devanagari only). A value must be in the right script
and unbracketed (a Latin "hi label" counts as missing); among several aliases the one whose word count is nearest the English label's wins.
The labels come with the ranking query; the rest is one light `VALUES` query per 150 rows still missing a spelling. No transliteration, no
model. `load_file` reads the 7-column v1 files, the 9-column v2 files and ignores further columns. Fixed lookups: `place_in_states` was typed
with Q131541 (a Wikimedia list article), now Q12443800 (state of India) + Q467745 (union territory); the ranking now runs in a label-free
sub-select, which is what the timed-out queries needed. New files: `org_in_space` (type Q17505024 space agency, India) and `org_world_gov`
(government agency, space agency, independent agency of the US government, government organisation, by sitelinks): NASA and ISRO are typed
`space agency`, not `government agency`. Tests: `tests/test_gazetteer_v2.py`. Counts per file and source: `OUT_DIR/SOURCES.md`.

`name_swaps.py IN.jsonl GAZ_DIR OUT_DIR [--per-family N] [--variants K] [--heldout JSON]` replaces NAME spans (<= 3 tokens, one script,
pure letters) with gazetteer persons of other nationalities in the span's own script (Latin: en label, Devanagari: hi, Tamil: ta;
only persons that have a label in that script are drawn). Leading / trailing punctuation, glued suffixes (`Kamal-க்கு`, `Priya-ji`,
`Rahul's`) and a lower / UPPER pattern are kept; token count may change, so tags, langs and later spans are shifted (tested
`replace_span`). A name repeated in one row gets one replacement. Ids `nswap:<orig id>:<k>`, source `name_swap`, output
`OUT_DIR/name_swaps.jsonl` + `stats.md`; `claude*` rows are skipped and names containing a word from
`tagger/tests/regress/heldout_vocab.json` are never drawn (skipped if absent). Persons are drawn uniformly over nationalities then over
the 150 most popular entries; RNG `final_v7_name_swap` (seed 4). Tests: `tests/test_name_swaps.py` (fake gazetteer, no network).

`aksharantar_names.py` fills empty hi / ta spellings from Aksharantar (AI4Bharat transliteration pairs, CC-BY / CC0; no model, no LLM).
`lexicon` reads `hin.zip` / `tam.zip` (scp'd read-only from `R/data/aksharantar/` into `outputs/aksharantar/raw/`) and writes
`outputs/aksharantar/lex_{hi,ta}.tsv` (Latin word -> native spellings with count, score, subsets; best = highest count, then score,
then lexicographic), the filters of `spelling_ranker/data/lex.py` (Hindi `Existing` dropped) and `name_pairs_{hi,ta}.tsv` (the named-entity
subsets `Wikidata`, `AK-NEF`, `AK-NEI`; a plain lexicon, not gazetteer entries). `fill IN_DIR OUT_DIR` composes an empty hi / ta from the
`en` label word by word (spaces and hyphens kept), only when every word maps (an initial or a digit word blocks the entry), writes
`aks` in hi_src / ta_src and never overwrites a value; both the 7- and the 9-column files are read, 9 are written. `heldout GAZ_DIR...`
composes the entries that have a Wikidata label (src `label`) while ignoring it: coverage, exact match and CER per script into
`outputs/aksharantar/heldout_{hi,ta}.tsv` (`qid en label aks`) and `heldout_stats.md`. `merge BASE OUT --aks DIR [--gemma DIR
--gemma-heldout FILE]`: a Wikidata value always wins; for the rest the method with the lower held-out CER on the same entries wins per
script; the loser stays in `hi_alt` / `ta_alt`; `SOURCES.md` has counts per source, file and script. Tests:
`dataset_generation/tests/test_aksharantar_names.py`.

`wiki_lists.py` selects and crawls Wikipedia list pages (`enumerate`, `select`, `links`; resumable, raw responses cached in
`outputs/wiki_lists/cache/`, ignored). `enumerate` reads the public titles dumps (enwiki titles "List of ...", ta / hi titles holding the
word for list). `select` keeps the enwiki lists by keyword rules in code (`lists.tsv`: title, matched rule, tier, India hint; tier 0 =
India-named lists on localities, stations, malls, brands, pharma, apps, channels, newspapers and Tamil / Telugu film people, then tiers 1-3)
and every ta / hi list page (`lists_{ta,hi}.tsv`). `links` reads each list's linked article titles through the API (50 enwiki lists per
call, 10 ta / hi). What ran (2 Dec): 1,500 of the 1,681 tier-0 enwiki lists (224k links, 67.7k distinct titles), 730 of 2,230 ta lists
(33.6k titles), 810 of 1,829 hi lists (47.8k titles). The enwiki API gave about 12 responses a minute to this egress (429 with Retry-After
40-55 s, more workers or hosts did not help). The `entities` / `build` stages (title -> QID and entity data through the Wikidata Query
Service, then type filter, dominant-type filter and 9-column files with the `org_global_wl_in_brands` routing) are written and unit-tested
but were not run to the end: WDQS answered 429 / 503 and then rate-limited the IP, so the crawl was stopped. The entity table and
`gazetteer_wd/` come from the Wikipedia SQL dumps instead (these lists' links are the input); `wiki_lists.py` keeps `classify_title`,
`read_lists` and the keyword rules for that. Tests: `tests/test_wiki_lists.py`.

`wiki_dumps.py` builds `outputs/wiki_lists/gazetteer_wd/` from the Wikipedia SQL dumps (no WDQS, no `api.php`: plain GETs of the public dump
files only, 2 connections per host, `curl -C -`, sha1-checked; enwiki and tawiki from the 2026-11-01 dump through the listed mirror
ftp.acc.umu.se, hiwiki from the 2026-12-01 dump). `download | parse | links | classify | write | all [--tier3]`, resumable, cache in
`outputs/wiki_dumps/` (ignored). `parse` streams the gz tables (column order read from each dump's CREATE TABLE and asserted; current
pagelinks is `(pl_from, pl_from_namespace, pl_target_id)` with titles in `linktarget`); `links` filters pagelinks with a small C program
(built on first use) to the list pages (redirecting "List of ..." titles are followed), joins `linktarget`, resolves redirects, and maps ta / hi
articles to enwiki through their `en` interlanguage link. `classify` is rules in code: the enwiki short description types an entity
(head noun; a plural head or "Type of ..." drops it as a class, not a name); its type must match the group of a linking list (ta / hi lists:
their dominant type); no description needs two lists of one group AND a hi / ta article title; every content word of the label is
capitalised; a single ordinary English word is dropped. India = an Indian word in the description (or the title) else world when it names a
foreign country or demonym (country names from the links of enwiki "List of sovereign states" and the demonyms page, demonyms from the
dump's own descriptions), else only when every linking enwiki list is an India list; the `india` column of `lists.tsv` is not used. hi / ta
= the article titles (`wiki`); no Wikidata labels. Files, counts, rules, checksums and licence: `SOURCES.md` in the output; tier 3 only with
`--tier3`, into a separate `gazetteer_wd_t3/`. Tests: `dataset_generation/tests/test_wiki_dumps.py`.

`spell_names.py` (job `jobs/spell_names.sh`, Gemma 4 31B-it fp8 via vLLM, temperature 0, seed 4) fills the hi / ta cells that stay empty
with a Gemma spelling (`gemma` in hi_src / ta_src, never over a Wikidata value): 25 names per request, JSON out, a deterministic check
(pure script, word count within 1, length ratio) rejects bad ones. Few-shot lines are Wikidata labels picked by `rng_for`. The same prompt is
run on entries that have a Wikidata label: `heldout_{hi,ta}.tsv` (`qid en label gemma`), exact match and CER in the output's `SOURCES.md`.
`run --in DIR --out DIR --url ... [--phase gen|merge] [--shard i/n]`. Each shard asks the most important names first (`priority`: the
held-out sample, then the India files, then by sitelinks rank within the file, hi and ta interleaved), so a shard cut by its walltime keeps
the most-linked names and a rerun on the same OUT asks only the rest. Tests: `tests/test_spell_names.py`.

## Endterm generated cells + prompt v7b

`cells.NEW_CELLS` (separate from `CELLS`, so the v7 run's briefs and ids do not change): `count_vs_id` (4-5 digit count, CARDINAL, vs
order / OTP / PIN / booking / ticket number, ID; minimal pairs share the digits), `mixed_fraction` (bare `3 1/2` FRACTION vs with a unit
MEASURE), `dot_clock` (`h.mm` + baje / am / subah / shaam / मணி / காலை, DATETIME, vs `2.45 kg`, `₹2.45`, `7.45%`), `and_between` (two
quantities joined by aur / और / and / மற்றும், two facts, vs a real range with se / से / to / முதல் / `-`), `bhojpuri` (Devanagari
Bhojpuri replies with counts, money, dates, clock times, fractions, measures, names; function words from the core list and
`frontend/data/bhojpuri_function_words.tsv`; pair `hi-en`, rows carry `lang_actual = bho`), `proper_nouns` (people of many nationalities,
places, organisations, brands, apps, works; values from `gazetteer.slot_values`, persons from `names.tsv` when the gazetteer is
missing). Weights are kept rows wanted (1,500 each; bhojpuri 3,000; proper_nouns 4,000), K=5 replies per brief, so `--n 6500` is about
13,000 kept rows. Held-out vocabulary (`tagger/tests/regress/heldout_vocab.json`) is excluded from slot values (`cells.guard`) and
`write.py rows` drops any generated reply holding one (all cells). The held-out `pm` means a reply with PM is dropped; dot-clock briefs
use baje / am / subah / shaam. Select with `write.py ... --cells new|a,b` or `jobs/gen.sh` `CELLS=new|a+b` (work dir `gen_new`, output
`$W/final_v7/data_new/gen.jsonl`). No contrast row for "a common word that looks like a name" is generated: a PLAIN slot is not a plan leaf.

`prompt_v7b.py` (VERSION v7b) = v7a + 10 edits: NAME = any proper noun (person of any nationality, place, organisation, brand, app,
product, work; a product number keeps its class; days, months, festivals, languages, nationalities and common words used as words PLAIN;
lang hi / ta for Indian names and places, en for English brands and foreign names), bare mixed number = one FRACTION, 4-5 digit count =
CARDINAL (ID only with an ID word or a leading zero), `h.mm` + time cue = DATETIME, "and" between quantities (Bhojpuri `आ`) = two facts,
Bhojpuri function words PLAIN. `label.py --prompt v7a|v7b|v7c` (default v7a) swaps the tag-pass system text and the recorded `label_prompt`;
`jobs/label.sh` takes `PROMPT=` and `DATA_SFX=_new`. Tests: `tests/test_endterm.py`.

## C2 mix (training-data mix after the C1 regression; plan `docs/plans/endterm_tagger_renderer_fixes.md`)

C1 fixed the count / ID, clock and Bhojpuri families but left the proper-noun product numbers, fractions with units, Unicode math and
the homograph mislabels. C2 adds, on top of `data_fix/` (never overwriting it or `data/`):

- `prompt_v7c.py` (VERSION v7c, 5 edits on v7b, each must match once): products and models (brand / series / suffix NAME, model number CARDINAL when
  digits only, ID when letters are glued, never MONEY / MEASURE without a currency mark or a unit word, NAME lang en for non-Indian brands); Unicode
  math (vulgar fractions alone FRACTION / with a unit MEASURE, glued mixed `2½` one span, fraction slash, superscript units and degrees inside MEASURE,
  spaced sign = own PLAIN token and the number keeps its class, glued sign + number = one token in the number's class, `±2 kg` one MEASURE span);
  homographs (a romanised Hindi / Tamil word is PLAIN hi / ta even when spelled like an English word; the sense decides; `Tab.` before a dose stays SHORT).
  `label.py --prompt v7c`, `label.sh PROMPT=v7c`.
- `swaps.py --families new|all`: `unicode_fraction` (any of the 15 vulgar fractions, glued mixed `2½`, spaced `2 ½`, fraction slash `1⁄2`, on FRACTION
  and fraction-MEASURE spans; fractions in the held-out `symbols` list are never drawn), `superscript_unit` (`sq ft` / `sqft` / `m2` -> `ft²` / `m²`,
  spaced or glued, 4 variants per candidate), `unit_variety` (slash / mixed fraction MEASURE: the unit is redrawn from `measure_units.tsv` in the row's
  script, 65% from fraction-taking units, held-out units excluded; half the amounts become mixed), `mixed_contrast` (a whole number and a fraction that must
  stay two facts: `3, 1/2`, `3 aur 1/2`, and where a postposition follows, a dated `tareekh 3/4` DATETIME or a scored `marks 3/4` SCORE.out_of). Caps `NEW_CAPS`;
  every row passes `gates.py`; the held-out words and symbols are never used (`--heldout`).
- `relabel_fix.py IN OUT --stats`: `tab` (SHORT / LETTERS / DATETIME with a Hindi follower -> PLAIN hi; `Tab. 500 mg`, `1/2 tab` stay), `aap` (not the party AAP),
  `maa` (one-token NAME only; MAA is the Chennai code), `abhi` (lower-case, or capitalised beside Hindi grammar without a title / name cue), and a language report
  for the audit's top homographs. Finding: most of the audit's `aap` LETTERS (31 of 34) and `maa` LETTERS (82) are the real acronyms AAP (party) and MAA (airport
  code); the rules leave those and fix only the function-word contexts (local counts in `data_c2/relabel_fix.stats.md`).
- `name_swaps.py --categories`: NAME spans the gazetteer knows as place / org / brand / work are swapped inside their category (lang: Devanagari hi, Tamil ta,
  Latin en for world entries, the pair's native language for Indian ones). Only in rows the NAME pass changed (`name_merge`) and never for a label that is also a
  person's name; unknown spans in those rows are skipped; rows the pass did not touch keep the person swap. `--categories-any-row` (local tests) lifts the marker rule.
- `cells.C2_CELLS`, `write.py --cells c2` (or `c2:a,b`, own RNG namespace): `products_models` 4k (phones / series / gadgets / synthetic medicine brands; pairs vs
  `₹` amounts, `mg` doses and counts), `unicode_math` 3k (fractions, glued mixed, slash, superscript units, degrees, spaced vs glued signs, `a x b = c` vs `Brand x
  Brand`), `homographs` 4k (a romanised word in its Hindi / Tamil sense and its English sense; PLAIN slots with a planned lang; Latin script only), `bhojpuri` 10k
  (six words from `bhojpuri_function_words.tsv` minus held-out beside the five core words), `proper_nouns` 4k. Weights are kept rows, `--n 12500` briefs is about 25,000
  rows. Slots may be `exact` (the agreed span must equal the planned one) or PLAIN; `reconcile.plan_check` enforces both. Medicine brand names are SYNTHETIC (syllable
  tables; no licensed list): see `MANIFEST.md`.

**submit chain** (from the repo root on the cluster, code synced to `$W/rime_fix`; the gazetteer is in `$W/final_v7/gazetteer`; `data_fix/` exists from `assemble.sh`):

```
# 1. generate (Gemma writes; resumable, re-send on timeout)         -> $W/final_v7/gen_c2/, $W/final_v7/data_c2in/gen.jsonl
submit -v RIME=$W/rime_fix,CELLS=c2 dataset_generation/data/final_v7/jobs/gen.sh            # smoke: -q debug -l walltime=00:30:00 -v CELLS=c2,N=40,OUTTAG=smoke
# 2. label with both models under prompt v7c (after 1; 2a and 2b run in parallel)  -> $W/final_v7/labels_c2/gen.{gemma,qwen}.jsonl
submit -v RIME=$W/rime_fix,MODEL=gemma,TASKS=gen:tag+value,PROMPT=v7c,DATA_SFX=_c2in,OUTTAG=c2 dataset_generation/data/final_v7/jobs/label.sh
submit -v RIME=$W/rime_fix,MODEL=qwen,TASKS=gen:tag+value,PROMPT=v7c,DATA_SFX=_c2in,OUTTAG=c2 dataset_generation/data/final_v7/jobs/label.sh
# 3. reconcile (after 2a + 2b) + renderer gate                       -> $W/final_v7/data_c2/gen/train_v7.jsonl (+ synth_dev, dropped, reconcile.md, gates.md)
submit -v RIME=$W/rime_fix,SFX=c2 dataset_generation/data/final_v7/jobs/reconcile_new.sh
# 4. assemble (independent of 1-3; needs data_fix)                   -> $W/final_v7/data_c2/{train_v7.jsonl,v5dev.jsonl,synth_dev.jsonl,swaps/,name_swaps/}
submit -v RIME=$W/rime_fix dataset_generation/data/final_v7/jobs/assemble_c2.sh
# 5. train with the TRAIN list
#    data_c2/train_v7.jsonl data_c2/swaps/*.jsonl data_c2/name_swaps/name_swaps.jsonl data_c2/gen/train_v7.jsonl   (dev: data_c2/v5dev.jsonl)
```

Smoke check before step 2: read `data_c2/gen` plan-drop counts in `reconcile.md` (`plan_disagree`, `plan_span`, `plan_lang`): a family dropped above ~60% needs its
cue text or its prompt edit looked at, not more briefs. Local dry run: `python -m dataset_generation.data.final_v7.write dry --cells c2 --total 40`.
