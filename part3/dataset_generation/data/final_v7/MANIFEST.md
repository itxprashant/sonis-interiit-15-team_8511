# final_v7 MANIFEST (PS §9 provenance; plan §5.5)

Every training sentence and label of the final run comes from an open model, a licensed human-written source or deterministic code.
Claude wrote code, rules, briefs and audits only. Counts are filled in as each step lands (STATE.md has the running log).

## Models

| role | model | checkpoint | serving |
|---|---|---|---|
| labeller 1, writer, judge | Gemma 4 31B it | `google/gemma-4-31B-it` snapshot `3548789868c5356dbf307c98e6f609007b82b3eb` | vLLM, fp8, max-len 16384, 64 seqs |
| labeller 2 | Qwen3.8-27B | `Qwen/Qwen3.8-27B` revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` (the cluster folder equals it file by file) | vLLM, bf16, thinking off |

## Prompts (sha1[:10])

| step | prompt | sha | settings |
|---|---|---|---|
| label (tag + value) | `prompt.py` SYSTEM + `label.py` VALUE_SYSTEM | b18d02a12a | temperature 0, seed 4 (retry 0.3, seed 5) |
| write | `write.py` SYSTEMS (3 phrasings) | 30fedd9255 | temperature 0.7 / 0.8 / 0.9 / 1.0 per brief, seed md5(brief_id), top_p 0.95 |
| judge | `write.py` JUDGE | 10340a8255 | temperature 0, seed 4, JSON score 1-5, keep >= 4 |
| label under v7b (endterm cells) | `prompt_v7b.py` SYSTEM + `label.py` VALUE_SYSTEM (`label.py --prompt v7b`) | 42ab7d799a | as the v7a label row |
| label under v7c (C2 and C3 cells) | `prompt_v7c.py` SYSTEM + `label.py` VALUE_SYSTEM (`label.py --prompt v7c`; C3: `label.sh PROMPT=v7c DATA_SFX=_c3in OUTTAG=c3`) | 3a5fdf1d61 | as the v7a label row; max_tokens tag 14n+64, value 16k+32 (JSON-constrained), NAME pass 12+6·min(n,40); thinking off |
| NAME pass (convention #9) | `name_pass.py` SYSTEM + EXAMPLES (VERSION n2), Gemma and Qwen | 5b9047e3f3 | temperature 0, seed 4 (retry 0.3, seed 5); `name_merge.py` keeps a NAME only where both models agree |

## Data per step (rows)

| step | input | output | notes |
|---|---|---|---|
| lint / sets | stored v5 / v6 training rows | read 46,405 / value 102,735 / eval 3,118 | claude_synth dropped |
| mine | licensed pool corpora (not CuCom, not Bhojpuri) + Sangraha ta | 12,745 candidates (ta-en 9,849, hi-en 2,896) | cap 2,500 per shape, rng `final_v7_mine` |
| generate | 8,000 briefs x 5 (cells.py, rng `final_v7_synth`) + top-up briefs for short (cell, pair, script) groups | 36,643 judged replies (`gen.jsonl`; 922 rows with a duplicate id renamed `id~sha1(text)[:6]`) | job 210493; gates `plan`, `script_ok`, `lid_ok`, roman cap, then the Gemma judge >= 4 |
| reconcile | lint / sets rows + 12,745 mined + 36,643 generated; Gemma and Qwen labels, the stored label as a third vote | `train_v7` 127,947 (`gemma_v5_synth` 53,355, `v7gen` 16,589, `*_v7mine` 4,960, real stored 53,043), `v5dev` 1,877, `synth_dev` 1,361; 67,343 dropped | generated rows: kept 17,092 (503 to `synth_dev`), models disagree 18,257, plan disagree 1,223, plan lang 71; synthetic ID spans capped at 15,000 |
| gates / audit | 1,000 reconciled rows; 500 `v7gen` rows | `v7gen`: 23 of 500 rows with an error (4.6%), 16 audible (3.2%): pass (<= 5%) | Sonnet readers only checked rows (no text, no label written); fixes are deterministic code (`fixes.py`). Number-span `lang` by neighbour count (rule 3) not applied |

## Value swaps (code over existing rows)

`swaps.py` (rng `final_v7_swaps`, seed 4, per-family cap 3,000): no model and no new text. Each row is an existing training row (not claude,
not eval) with one number changed by code; the tokens around it are untouched. Families: count, id_contrast, mixed_fraction, dot_clock,
decimal_contrast. Counts per run: `swaps/stats.md`. Provenance is that of the source row plus deterministic code.

The v7b / v7c / n2 prompts hold a few words of `tagger/tests/regress/heldout_vocab.json` as examples (list: `tagger/tests/regress/README.md`); the held-out filter applies to the generated and swapped rows, not to prompt text.

## Gazetteer and name swaps

| item | source | licence | notes |
|---|---|---|---|
| `gazetteer.py` lists | Wikidata Query Service (https://query.wikidata.org/sparql), queried 2026-11-29 / 30, labels `en` / `hi` / `ta` | CC0 1.0 | query text per category in `outputs/gazetteer/SOURCES.md`; names are never typed by us; GeoNames not used |
| `aksharantar_names.py` fill (hi / ta of gazetteer entries Wikidata lacks) | Aksharantar (AI4Bharat, https://huggingface.co/datasets/ai4bharat/Aksharantar; a copy on the cluster `R/data/aksharantar/`, read only), all splits of `hin` / `tam`; Latin -> native word pairs, no sentences | CC-BY (manually collected), CC0 (mined from Samanantar / IndicCorp, existing sources), per the dataset card | subsets used: Dakshina, Wikidata, AK-NEF, AK-NEI, AK-Freq, Samanantar, IndicCorp; Hindi `Existing` dropped (sizes in `outputs/aksharantar/lexicon_stats.md`); lookup only, no model; src `aks`; the name-pair subsets are written to `name_pairs_*.tsv`, not added to the gazetteer |
| `wiki_lists.py` gazetteer (entities from Wikipedia list pages) + `spell_names.py` Gemma spellings | enwiki "List of ...", ta / hi Wikipedia list pages (membership only, CC BY-SA 4.0, no text kept); every name and hi / ta label from Wikidata (CC0); empty hi / ta filled by Gemma 4 31B-it (`google/gemma-4-31B-it`, fp8, vLLM, snapshot hash in the output `SOURCES.md`) | Gemma: temperature 0, seed 4, thinking off, JSON out, 25 names per request, prompt text and Wikidata-label few-shot lines in `SOURCES.md` of the output folder (`gazetteer_wl_gemma`) | size, reject rate and exact match / CER against Wikidata labels per script: see that `SOURCES.md` and the LOGBOOK entry; Gemma values are tagged `gemma` in hi_src / ta_src; no Claude-written names |
| `wiki_dumps.py` gazetteer (`gazetteer_wd/`: persons, places, organisations, brands, products, works) | Wikipedia SQL dumps (enwiki / tawiki 2026-11-01, hiwiki 2026-12-01; page, page_props, langlinks, pagelinks, linktarget, redirect; plain GET downloads from dumps.wikimedia.org and the mirror ftp.acc.umu.se, sha1-checked); CC BY-SA 4.0; list pages from `wiki_lists.py` choose entities, short descriptions type them, values are article titles (hi / ta from interlanguage links or the native list's own article, src `wiki`) | rules in code, no model, no Wikidata labels (WDQS was rate-limited); seed 4 for the audit samples (`rng_for`) | per-file counts, hi / ta coverage, per-tier and per-wiki counts, checksums, rules and the audited precision per file: `outputs/wiki_lists/gazetteer_wd/SOURCES.md` and the LOGBOOK entry; names are never typed by us |
| `spell_names.py` on `gazetteer_wd` (`$W/final_v7/gazetteer_wd_gemma/`, 2 Dec; read by `frontend/data/name_lexicon.tsv` in the reference spellings' gaps) | Gemma 4 31B-it (`google/gemma-4-31B-it` snapshot `3548789868c5356dbf307c98e6f609007b82b3eb`, fp8, vLLM) spells every empty hi / ta cell of `gazetteer_wd`: temperature 0, seed 4, thinking off, JSON out, 25 names per request; prompt and reference few-shot lines in that folder's `SOURCES.md` | Apache-2.0 (the model; no data licence of its own) | filled hi 758,026 of 766,073 empty cells, ta 741,179 of 762,804 (rejects: script, word count, length ratio); held out against 30,000 reference titles per script: hi exact 0.385, CER 0.270; ta exact 0.240, CER 0.317; values tagged `gemma` in hi_src / ta_src; `stats.json` and the LOGBOOK entry of 2 Dec 13:25; no Claude-written names |
| `name_swaps.py` rows | existing `train_v7.jsonl` rows with NAME spans (claude rows skipped) + gazetteer persons | rows keep their own provenance; names CC0 | no model involved; seed 4, rng `final_v7_name_swap`; ids `nswap:*`, source `name_swap` |

## Endterm generated cells (Gemma writes; Gemma + Qwen label under prompt v7b)

| item | generator | settings | notes |
|---|---|---|---|
| `count_vs_id`, `mixed_fraction`, `dot_clock`, `and_between`, `bhojpuri`, `proper_nouns` replies | Gemma 4 31B (`google/gemma-4-31B-it`, fp8, vLLM) via `write.py` | K=5 per brief, temperature 0.7-1.0 per brief (seed from the brief id), 3 system phrasings, max 1,200 tokens | briefs, slot values and gates are code (`cells.NEW_CELLS`, rng `final_v7_synth`, seed 4); slot values: code samples and the Wikidata gazetteer (CC0) / `names.tsv`; the brief texts are written by us, no training sentence is |
| labels of those rows | Gemma and Qwen3.8-27B, prompt v7b (`prompt_v7b.py`, sha in `label_prompt`) | temperature 0, seed 4 (retry 0.3 / 5) | a row is kept only if plan and both models agree (`reconcile --gen`) |

## C2 mix (30 Nov; docs/plans/endterm_tagger_renderer_fixes.md)

| item | generator | settings | notes |
|---|---|---|---|
| `relabel_fix.py` | deterministic code over `data_fix/train_v7.jsonl` | no model, no new text | `tab` / `aap` / `maa` / `abhi` rows re-tagged PLAIN hi where the context says the Hindi word; rows record `relabel_fix`; counts and examples in `data_c2/relabel_fix.stats.md` |
| `swaps.py` new families `unicode_fraction`, `superscript_unit`, `unit_variety`, `mixed_contrast` | code over existing rows | rng `final_v7_swaps`, seed 4; caps 3,000 / 600 / 3,000 / 1,200 (`NEW_CAPS`) | values: the 15 Unicode vulgar fractions minus held-out symbols, superscript forms of the row's own area units, units drawn from `frontend/data/measure_units.tsv` (65% fraction-taking units, 35% the whole table, in the row's script, held-out units excluded), cue words from code tables; every row passes `gates.py` |
| `name_swaps.py --categories` | existing NAME spans + Wikidata gazetteer (CC0) places / organisations / brands / works | rng `final_v7_name_swap`, seed 4 | non-person swap only in rows the NAME pass changed and only when the gazetteer knows the span (and the label is not also a person's name) |
| C2 cells `products_models`, `unicode_math`, `homographs` (+ `bhojpuri` 10k, `proper_nouns` 4k) | Gemma 4 31B via `write.py --cells c2`, same settings as the endterm cells | briefs from `cells.C2_CELLS` (rng `final_v7_synth` + `c2`, seed 4); K=5 | **SYNTHETIC NAMES:** no licensed list of medicine brands is available, so the medicine brand names in `products_models` are made up by code from syllable tables (`cells.med_brand`: `MED_PRE` + `MED_MID` + `MED_SUF`); the slot carries `synthetic=True` and the row `synthetic_names=True` (lost at reconcile; the ids `v7g:products_models:*` identify the cell, about 40% of its briefs are medicines). Phone brands and series are code tables of generic maker / series words, gadget brands come from the Wikidata gazetteer; model numbers, strengths and prices are code-sampled; held-out brands, symbols and words never appear |
| labels of the C2 rows | Gemma and Qwen3.8-27B, prompt v7c (`prompt_v7c.py`, sha in `label_prompt`) | temperature 0, seed 4 (retry 0.3 / 5) | a row is kept only if plan and both models agree; slots may be `exact` (span must equal the plan) or PLAIN with a planned lang (homographs) |

Salvage (30 Nov, `salvage.py`): generated rows that `reconcile` dropped are kept by deterministic rules, so for these rows the
"kept only if plan and both models agree" above does not hold. Rule 1: the two models agree off-plan; rule 2: the span language is
decided by the v7 language rule (`lang_rule`); rule 3: the plan is the third vote; rule 4 (`--gemma-wins`): a divergence no other rule
settles takes Gemma's read when it fits every planned slot. The labels are still one open model's read (or code), chosen by code;
In C3's training data (counted 1 Dec, job 234759): C2's salvage is 8,061 rows, rules 1-3 run by hand on 30 Nov and kept only
where the renderer gate passes (8,587 salvaged, commit 913671d8; the later rule 4 rows of 9b86df76 are not in it); C3's salvage is
11,507 rows, rules 1-4 (`--gemma-wins`, `reconcile_new.sh SALVAGE=1`) with no renderer gate after.

## C3 mix (1 Dec; the shipped tagger C3 = `runs/C3/ckpt_8000.pt`)

| item | generator | settings | notes |
|---|---|---|---|
| `surgery.py` rules A-D (`jobs/surgery.sh`, `data_c2` -> `data_c2f`) | deterministic code | no model, no RNG | rule D dropped 147 rows; rule A relabelled 37 vehicle numbers (`HR 26 SK 3344`) as DATETIME clocks: fixed in c335c5c9, after C3 was trained, so C3's data holds them |
| `clock_date_swaps.py` `hrs_clock`, `slash_date` (`jobs/cdswaps.sh`) | code over agent rows of `data_c2f` / `train_v7` | rng `final_v7_swaps`, seed 4, cap 2,000 per family | 895 rows in C3's data (`hrs_clock` 203, `slash_date` 692); **no held-out-vocabulary filter, eval guard or renderer gate** (unlike `swaps.py`) |
| C3 cells (`cells.C3_CELLS`: `hrs_clock`, `slash_date`, `short_forms`, `date_formats`, `money_formats`, `phone_id`, `run_times`, `roman_letters`) | Gemma 4 31B via `write.py --cells c3` (jobs 227628-30), same settings and gates as the C2 cells (eval guard and held-out filter in `write.py rows`) | briefs rng `final_v7_synth` + `c3`, seed 4; K=5 | 8,776 generated + 11,507 salvaged rows in C3's data; labels by Gemma and Qwen3.8-27B under v7c, reconciled, then salvaged (rules 1-4). `c3_filter.py` came after C3: its salvaged rows keep Roman numerals after a heading word as ID (348) / LETTERS (142) against 805 CARDINAL |
| C3 training | `tagger/experiments/final_v7/train.py --init runs/B_s4/ckpt_30000.pt` (run `C2fw_s4`, copied to `runs/C3`) | 8,000 steps, encoder lr 2e-5, head lr 1e-3, batch 32, seed 4 | 8 training files (`runs/C3/meta.json` `args.train`, counted by job 234759): `data_c2f/train_v7` 127,860, `swaps/` 13,509 (9 families), `swaps2/` 895, `name_swaps` 10,927, `data_c2f/gen` (C2 cells) 20,796, `data_c2f/salvage` 8,061, `data_c3/gen` 8,776, `data_c3/salvage` 11,507: 202,331 read, 333 dropped by the row check, `n_train` 201,998; dev 1,874 |

The C3 pick read 7 sets that include test (spans won / lost against B_s4, `docs/results.md`), and the planner's D19-D27 were written
from C2f-warm's losses on the same sets: the test numbers of C3 are not a read-once test.

## C8 mix (2 Dec; the shipped tagger, a LoRA adapter on MuRIL-large = `runs/tagger_lora_large_r64/ckpt_adapter.pt`, and C8L = `runs/C8L/ckpt_8000.pt`)

| Step | Model / tool | Settings | Rows |
|---|---|---|---|
| encoder pretraining run `enc_muril-large-cased_lr2e-5_s4` | `train.py`, encoder `google/muril-large-cased` @ `ace319f0` (the cluster copy saved as fp16 safetensors) | from scratch, 30,000 steps, variant B, batch 32, seed 4 | the C3 mix: 201,998 (333 dropped) |
| spoken-as language relabel (`spoken_lang.py`) | Gemma 4 31B (above), prompt `spoken_lang.py` SYSTEM `7f8a8a69c0` | temperature 0, seed 4; en -> native flips only, minus homographs, suffix words and an English-noise list | 993 words moved over the C3 + C4 mixes |
| C4 unit-shape swaps (`swaps.py` families dims, elec, money_multi, times, unit_caps) | code, exact labels | seed 4 | 1,177 + 1,500 x 4 |
| C4 cells (dimensions, products, technical / scientific units, several amounts) | Gemma 4 31B writes (`write.py`, `cells.C4_CELLS`); Gemma and Qwen3.8-27B label under `prompt_v7d.py` (`fc663cf3cb`); reconcile + salvage | as the C3 cells | 8,489 + salvage 10,762 |
| C5 cells (Indian words inside English sentences) | Gemma 4 31B writes (`cells.C5_CELLS`); Gemma and Qwen label under v7d; reconcile + salvage; spoken pass; `c5_filter.py` | as the C3 cells | 10,244 -> 6,765 |
| C8L training | `train.py --init` the run above, on the C8 data | 8,000 steps, seed 5, variant B, batch 32 | n_train 235,174 (235,524 read, 350 dropped; dev 1,874) |
| the shipped adapter, run `LLs_r64n_lr2e-4` | `train.py --lora 64 --lora-alpha 128 --lora-train-norms` on the frozen MuRIL-large (the cluster copy), on the C8 data; `tagger/export_adapter.py` keeps the trained tensors | 30,000 steps, lr 2e-4 (heads 1e-3), seed 4, variant B, batch 32; the step picked on dev: 22,000 | n_train 235,174 (dev 1,874), the same rows as C8L's |

Per file (all under `final_v7/spoken/`, i.e. after the relabel): data_c2f/train_v7 127,860; swaps 13,509; swaps2 895; name swaps
10,927; C2 cells 20,796 + salvage 8,061; C3 cells 8,776 + salvage 11,507; C4 swaps 7,177; C4 cells 8,489 + salvage 10,762; C5 6,765.
C8L, and then the adapter (+12 spans against C8L, one seed), were picked on the 7 sets (span won / lost with today's code,
`docs/LOGBOOK.md` 2 Dec), which include test: their test numbers are not a read-once test either.

