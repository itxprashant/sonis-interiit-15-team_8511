# Part 3 eval sets

Every set is one flat folder with the same file names. **Use `clean/`.**

Splits of `clean` (field `split`; iterative stratification over span class x pair, so every class is split about 70/30; seed 4):

| split | hi-en | ta-en | use |
|---|---|---|---|
| `validation` | 614 | 573 | 70 %: tune and debug on this |
| `test` | 264 | 247 | 30 %: the frozen benchmark (`eval/runner`); never tune on it (`splits.json` keeps the ids of dropped rows, so it lists 1,708 ids for 1,698 rows) |

The mid-term set is `handwritten/`. The renderer's development set is `devr/` (1,312 harder Gemma-written replies with their own
`tune` / `hold` split; tune the renderer there, then read `validation`): `devr/README.md`.

Span classes are the tagger's 14 (`shared/semiotic.py`). Facts are MONEY, DATETIME, PHONE, ID, EMAIL and RANGE.
`others` are CARDINAL, ORDINAL, FRACTION, MEASURE, LETTERS, ABBREVIATION, ID (non-official codes) and PLAIN (a spoken
symbol). `kind_v1` keeps the original label where it was mapped (`validate.base_kind`).

| Set | Rows | What it is | Made by |
|---|---|---|---|
| `raw/` | 1,218 | The Gemma 31B build of 2026-11-04, oversampled 1.5× for a 400 hi-en + 400 ta-en target. Frozen: never edited. | `eval/generator/run.py` on the cluster (job 150009) |
| `raw_balance/` | 740 | The `balance` slice of 2026-11-05: replies built to carry the scarce classes (`eval/generator/BALANCE_PLAN.md`). Frozen: never edited. | `eval/generator/run.py --set balance` (job 152557) |
| `clean/` | 1,698 | **Current.** `raw` + `raw_balance` plus the human reviews, the patches and the code rules; failed rows excluded. Rebuilt, never hand-edited. | `python -m eval.curation.clean` |
| `handwritten/` | 100 | Hand-written mid-term rows (50 hi-en + 50 ta-en): rows 1-25 adversarial banking / health / travel / government (passes 1-3), rows 26-50 other agent situations (coding agent, smart home, sport, weather, markets, recipes, legal, ...; pass 4). Revised after a native Tamil review (`human_ta_review.txt`) and an LLM (Gemini) review applied row by row (trims to what an agent would say aloud, label fixes), with user overrides; 292 facts, 57 names. | `python -m eval.handwritten.build`, then `python -m eval.curation.latin_codes handwritten` |
| `hard/` | 26 | `hard_v1`: attack rows written by Claude (13 hi-en + 13 ta-en; `eval/handwritten/rows_pass5.py`) on forms the span renderer read wrong with gold tags: night and noon times, bracketed area codes, wrapped hours, day ranges, ISO timestamps, seconds / inches / IU / pace / 4K. `decode_report.md` is the span renderer's reading of every row; score with the bench (`SET=hard SPLIT=all`). | `python -m eval.handwritten.attack --write` (rows in `eval/handwritten/rows_pass5.py`), then `python -m eval.curation.latin_codes hard` |
| `senses_probe/` | 5,536 | dev-S v2, the P2 sense resolver's test set: one ambiguous span per row with its gold sense (4,824 gold; Qwen written, a fresh blind Qwen call must agree; natural slice read by Gemma + Qwen; no sarvam). Frozen 22 Nov 2026; `human.jsonl` (team answers) is not in the repo. `senses_probe/README.md` | a generator that was removed (branch docs/audit @ `b88b2bc`; `docs/archive/README.md`) |
| `bhojpuri/` | 929 | Bhojpuri template rows in the clean-row schema (654 validation + 275 test, all `pair: hi-en`, `lang_actual: bho`); the readings are provisional Hindi words. Read with `SET=bhojpuri SPLIT=validation\|test`. Rebuilt, never hand-edited. | `python -m eval.experiments.bhojpuri.to_bench` |
| `reviews/` | – | Review exports from `eval/curation/review.html`, read by `clean`. | you |
| `csv/` | – | Flat CSV exports of `clean`, `handwritten` and `hard` (`<name>_sentences.csv`, `<name>_spans.csv` with every fact and other span and its readings), UTF-8 with BOM for Excel. Derived: rebuild after any set changes. | `python -m eval.curation.export_csv` |

`labels_v7/` (val, test, devr, hw; `<set>.decisions.jsonl` are the per-row decisions, `stats.md`): the v7-schema gold overlays that never edit the frozen sets (`python -m eval.curation.labels_v7 build`; `GOLD=v7`).

`labels_v7n/` (val, test, devr, hw; `REVIEW.md`, `stats.md`): the v7 gold overlays `labels_v7/` with the NAME convention #9 (NAME = any proper noun) applied by the training merge rule (Gemma and Qwen agree, stored tag PLAIN; disputed tokens keep their label). Derived: `python -m eval.curation.labels_v7n build NAMES_DIR`. Score against it with `GOLD=v7n` (`eval/runner/README.md`); `labels_v7` stays for old runs.

Files in each set:

- `final.jsonl`: one row per reply. Fields (in `clean`, `split` is validation/test):
  - `id, slice, split, pair, text, tokens, tags, langs`
  - `facts[]`, `others[]`, `names[]`: each with `surface, cls|kind, value, preferred, readings, forbidden`
  - `normalised, status, flags, human`
- `handwritten/` only: `submission/` is the bundle in the problem-statement layout: `inputs/<pair>.jsonl` (`{id: "<pair>:<n>", text}`),
  `answers/<pair>.jsonl` (per reply `facts` as `{span, start, end, readings}` with no class, and `names` as `{span, start, end, recording}`),
  `answers/names/` for the recordings. `name_recordings.md` is the order and pronunciation to record them in; `name_rerecord.md` the
  later additions (13 new names, 12 clips dropped).
- Name clips: 16 kHz mono PCM16, cut from the speaker's long takes ("number, pause, name") at the middle of the pauses with up
  to 0.15 s lead and 0.30 s tail, 15 ms fades; each checked by ASR to hold the whole name and no number. The raw takes are not in git
  (the user keeps them). When re-cutting: average stereo channels (do not sum: it clips), and expect the Tamil take to need ASR name
  times because some numbers run into the name.
- Editing rows: keep the 50 + 50 count, keep at least some IDs / phones / emails (an LLM review tends to cut them all as "too long"),
  rebuild with `python -m eval.handwritten.build` then `python -m eval.curation.latin_codes handwritten`, and update `name_rerecord.md` when a name is added or cut.
  `viewer.html` is a self-contained page to read every row with its spans and readings.
- `stats.md`: counts (`clean/`, `raw/`, `raw_balance/`, `devr/`, `labels_v7/`, `labels_v7n/`).
- `clean/` only:
  - `patches.jsonl`: every hand or audit edit, each with a `why`.
  - `changes.jsonl`: what each build changed.
  - `review.csv`: a spreadsheet review queue.
  - `splits.json`: each row's split, pinned.
  - `fact_fixes.jsonl`: single-reading fixes from the v7 relabel (37), turned into patches by `python -m eval.curation.fact_fixes val --patches`.
  - `diversity.md`, `dedupe_proposal.json`: the output of `python -m eval.curation.diversity`.

**Mixed-script codes.** For an ID or LETTERS span of a hi-en / ta-en row whose surface has a Latin letter and a digit, `readings` also lists
the Latin-letter, native-digit form: letters and label words as the English reading wrote them, digits said in the reply's language (one at a time, in groups
of two, or as a cardinal): `Section चार सौ अट्ठानवे A`, `C बाईस`, `seat இரண்டு மூன்று C`. Why: Appendix B of `docs/reference/Evaluation.md` (IDs row) accepts letters
as English letter names and digits "one at a time or in natural groups of two, in either language", and a reading may "mix them the way a speaker would";
the gold had only all-English and all-native forms. Made by `eval/curation/latin_codes.py` (a `clean` rule; dev-R: `devr_freeze` and
`python -m eval.curation.latin_codes devr`). Only `readings` grow; `forbidden` stays authoritative (no added reading says a forbidden one). The
hand-written slice (+265 readings) and `hard/` (+29) get them too: after rebuilding either, run `python -m eval.curation.latin_codes handwritten` (or `hard`).

## How to change the set

1. Review: run `cd eval && python3 -m http.server`, open `localhost:8000/curation/review.html`, then use Export.
2. Save the export in `reviews/`. Put fixes in `clean/patches.jsonl` (one JSON line per row; format in `eval/curation/clean.py`).
3. Run `python -m eval.curation.clean`. It refuses to write if a change breaks `validate.check_gold`.

## Provenance of `raw`

- **Model:** `google/gemma-4-31B-it`, snapshot `3548789868c5356dbf307c98e6f609007b82b3eb`, vLLM bf16, greedy, seed 4, thinking off.
- **Code:** `9a01f12` plus the uncommitted generator changes of 2026-11-04 (now `eval/generator/`).
- **Prompt sha1s:** WRITE `315ba4e711`, NORMALISE `072cc12f2b`, CHECK `7d56ee1589`, RECHECK `bd277570c5`.
- **Tags:** Member B's v3e.
- **Full run directory:** with intermediates and the model-call cache, on the cluster at `workdir/member_a/eval_set_out/`. A local copy, gitignored, is in `eval/out/v1/`.
