# Homograph audit

**Question.** Words spelled the same in romanised Hindi / Tamil and in English (`tab`, `to`, `the`, `do`, `main`, `me`, `hi`, `sun`,
`ipo` ...) can be read with the wrong language's sounds. The PS counts that as a primary failure ("Right language"). Where does it
happen: in the tagger's language label, or in a renderer / table path that ignores that label?

**Inputs** (local, not committed): `/tmp/sfa/runs/fix_{clean,bho}_val.labels_tagger.json` (B_s4 labels), gold
`eval/data/labels_v7/val.jsonl` and `eval/data/bhojpuri/final.jsonl`, `/tmp/bho/train_v7.jsonl` (127,947 rows; open-model labels,
used for the vocabularies), `frontend/data/*.tsv`, `en_words.txt`.

**Run.** `PYTHONPATH=. python -m eval.experiments.homograph_audit.audit [--skip-render]` writes `outputs/homograph_audit/`
(ignored): `summary.md` (read this), `tagger_errors.json`, `collisions.json`, `homographs.json`, `bypass_prevalence.json`,
`span_probes.json`. `python -m eval.experiments.homograph_audit.propose_rows` writes `proposed_regress_rows.jsonl`.

## Method

1. **Tagger.** Latin-script words whose gold tag is PLAIN and whose B_s4 label is a plain one (EN/HI/TA); a word is an error when
   "gold native vs gold en" differs from the tagger's. Forms are lower-cased with edge punctuation stripped. 10 clean-validation
   rows are skipped (token count differs). A form is a **homograph** when it is in `en_words.txt` and has >= 20 hi/ta PLAIN
   occurrences in train_v7; a **true homograph** has >= 10 occurrences in both readings (241 forms).
2. **Table collisions.** Every Latin key of short_forms (en/hi/ta rows, `re:` families), acronyms, acronym_caps, units, unit_words,
   measure_units, name_titles, titles, symbol_words, the `short_sense` lexicon and the weekday abbreviations, kept when the form has
   >= 5 hi/ta PLAIN occurrences in train_v7 (112 forms). Each is rendered (`frontend.renderer.render.render` and the planner's
   `render`, no transliterator) in a short real all-PLAIN context from train_v7 (else a synthetic one, and a capitalised
   sentence-initial one), with the target tagged hi/ta and tagged en, against a dummy word in the same place. **Bypass** = the word
   changes although the tagger called it Hindi / Tamil and the table has no row for that language.
3. Regression rows: `proposed_regress_rows.jsonl` (58 rows, 29 forms; test rows, never training data; note they are not
   `heldout_vocab` words, so `tagger/tests/regress/build.py`'s held-out check does not apply: add them as a separate family
   `homograph_lang` with the word's expected lang at `word_index`).

## Findings

**Tagger language errors (clean validation, 14,115 Latin PLAIN words; Bhojpuri has no Latin PLAIN words).**

| | words | rate |
|---|---|---|
| gold hi/ta, B_s4 EN | 71 of 7,286 | 0.97% |
| gold EN, B_s4 hi/ta | 21 of 6,829 | 0.31% |
| both | 92 of 14,115 | 0.65% (in 71 of 1,187 replies) |
| true-homograph forms only (2,339 tokens) | 57 | 2.4% (native -> EN 41 of 353 = 11.6%; EN -> native 16 of 1,986 = 0.8%) |

Many "errors" are gold-label convention, not mis-reads: 21 of the 92 sit in all-caps replies, where English loanwords
(`REFUND`, `CLAIM`, `NETWORK`) are gold hi, and `number`, `bill`, `total`, `pay` are gold hi in Hindi sentences. The real
Hindi/Tamil words read as English are few (`afsos`, `aadhaar`, `ges`, `madurai`, `main` as English 3x the other way). The top forms:
gold native / said EN: number 11, bill 5, notes 3, daily 2, aadhaar 2, pay 2, afsos 2, total 2, bad 2, news 2, bus 2; gold EN / said
native: share 4, main 3, tiger 2, part 2, dose 2 (full top-60 lists with examples: `summary.md`). None of the 71 hit an `en` row of
short_forms.tsv on validation, so the `tab` -> "tablet" harm is invisible in this set.

**The training labels are inconsistent for the homographs** (train_v7 Latin PLAIN tokens, native / en): to 1,914 / 6,330; me 2,727 / 2,439;
hi 2,087 / 1,199; is 840 / 5,859; do 680 / 1,281; the 275 / 7,179; main 3,820 / 141; tab 256 / 75; pass 292 / 221; door 276 / 219;
number 159 / 6,080 (a loanword labelled hi 2.5% of the time); `sir` 92 / 11,523. Worse, a Hindi word is sometimes tagged a fact
class: `tab` SHORT en 63 times (14 of them `Tab tak ...`, 7 lowercase, so the SHORT reader expands it), `fir` LETTERS 195 times (as against 474
plain Hindi `phir`; the acronym is real, so this one needs context), `aap` LETTERS 34, `maa` LETTERS 82, `abhi` NAME 29.
These rows teach the tagger to expand or spell a Hindi word.

**Table collisions (112 forms with >= 5 hi/ta occurrences; most are keys of span-only tables such as units and measure_units, where the
tagger's span decides, so only the items below are plain-word paths).**

- **Bypass in a plain word (fires although the tagger said hi/ta): weekday abbreviations.** `Sun`, `Sat`, `Thu` (and `Mon Tue Wed Fri`) are
  read as the weekday by `untagged("SHORT", any_word = True, when = ... fullmatch("(Mon|...|Sun)"))`
  (`frontend/renderer/rules/common/PLAIN.star:21-22`, reached from `frontend/renderer/plain.py:76`) for any PLAIN word, whatever its lang:
  `Sun lijiye ji` (hi) -> `रविवार lijiye ji`; `Sat Sri Akal ji` -> `शनिवार Sri Akal ji`; Tamil `Thu neenga` -> `Thursday neenga`.
  `sun` (listen) is 38 hi/ta vs 28 en in train_v7; `thu` 37 ta; `sat` 9 hi. Rare in the data (9 capitalised tokens in 127,947 train rows, none
  in validation) but certain when it occurs, since a sentence-initial `Sun` is capitalised.
- **Bypass in a SHORT span:** `frontend/renderer/render.py:392-393` (`_link_resolver`, `short_form`): when the span's own language has no row it
  retries the table with `"en"`. A span tagged `B-SHORT.hi` or `.ta` on `Tab` / `Ur` / `Num` therefore expands to `Tablet` / `Your` / `Number`
  (`Tab tak aap` -> `Tablet tak aap`). This is the same retry that was removed from `plain.py`. It matters only while the tagger labels a Hindi
  word SHORT (the 14 `Tab tak` rows above are in the training data), so it needs a tagger fix too.
- **Language-keyed (correct) but wrong when the tagger errs:** `short_forms.tsv` en rows `tab`->tablet, `ur`->your, `num`->number, `vs`->versus.
  Tagged EN, a Hindi/Tamil `tab` (256 vs 75 in train), `ur` (Tamil ur = village; 39 vs 64), `num` (31 vs 8) are expanded
  (`frontend/renderer/plain.py:98`). The en row `no` -> number (`cue_or_num`) is guarded by a digit or ID cue. `tab` is `always`; `ur` is `chat`. The
  hi/ta rows (`kr`, `pta`, `rhe`, `yr` hi; `nhi`, `rha`, `bht` ...) fire only when tagged hi/ta: correct.
- **Sanitizer, all-caps replies only** (`frontend/common/sanitize.py:321`, `:335`, `_case_tables`): Hindi/Tamil words in the acronym list or that
  are short with no vowel keep their capitals, so the tagger sees an acronym: `FIR` (phir, 474 train), `AP`, `PR`, `YRR`, `KNJM`, `BHT`,
  `SMJH`, `THN`, `KRN`, `MTLB`, `SHYD`, `GHR`, `BJP`/`DMK`/`TVK` (real acronyms). 45 forms with >= 5 hi/ta uses. `lexicon.is_shouted_word`
  and the `short_forms` abbr list only affect case. Nothing in the sanitizer changes a word's meaning.
- **No lang-blind use found for:** acronyms.tsv / acronym_caps.tsv (LETTERS spans and `codes.is_word`: tagger decides; but the table holds
  Hindi/Tamil words that become spelled when the tagger says LETTERS: `fir`, `ipo` (Tanglish "now", 314 ta vs 8 en), `hal`, `pan`, `pin`, `mi`, `odi`),
  `codes.shouted_words` (LETTERS span only), units / unit_words / measure_units / unit tables (MEASURE spans), name_titles / titles (TITLE / dotted
  `Dr. Mehta`, `plain.py:90`: dotted, capitalised, before a capital: safe), `symbol_words` (symbols only), the planner (spans only),
  `LiveXlit.for_reply` (`pipeline.py:95`: keyed to the pair language) and `word_need` (`pipeline.py:66-69`).
- **The mechanism of the failure:** `word_need` converts only words labelled with the pair's own language. A Hindi word labelled EN stays in
  Latin and is read by the English TTS; no second check exists. So every tagger EN error on a Hindi word is a wrong-language word in the audio.

## Recommendations (ranked by words / replies affected)

1. **Tagger data: language of homographs** (all 92 validation errors; 6% of replies; 2.4% of true-homograph tokens, 11.6% of the Hindi/Tamil
   ones). Add paired target / contrast training rows (contexts: `tab tak` vs `Tab. 500 mg`, `to`, `the` = थे, `do`, `main`, `me`, `hi`, `is`,
   `are`, `he`, `pass`, `door`, `mat`, `log`, `bar`, `us`, `so`, `per`; Tamil `than`, `ipo`, `ur`, `man`, `thu`, `en`, `per`) written by an open model, never by Claude; first
   audit the existing labels: the 241 true-homograph forms have mixed labels in the same contexts (to / me / hi / do a 23-47% minority reading). The
   proposed rows (`proposed_regress_rows.jsonl`) measure the effect; they must stay out of training.
2. **Tagger data: Hindi words tagged as a fact class** (`tab`/`Tab tak` SHORT 14+7, `aap` LETTERS 34, `maa` LETTERS 82, `abhi` NAME 29): relabel
   or drop (~100 rows); they teach "spell / expand a Hindi word".
3. **`frontend/renderer/rules/common/PLAIN.star:21-22` + `plain.py:76`:** make the weekday part of the `any_word` untagged class
   conditional on the English language (`lang == "en"`) or drop the capitalised `Sun|Sat|Thu` forms when the tagger said hi/ta (`Sun lijiye`).
   Keep `Dt.`, `min`, `Dr`, `St`, `CC` (no hi/ta collision found). 3 forms, but the failure is certain.
4. **`frontend/renderer/render.py:392-393`:** drop the `"en"` retry (only retry for a span whose lang is `en`), like the one removed from `plain.py`.
5. **`frontend/data/short_forms.tsv`:** `tab en tablet always abbr` -> a key `tab.` (dot required) or `cue_or_num` (digit, `mg`, `ml`, a dose pattern
   next); `ur en your chat` and `num en number abbr` are Tamil words (`ur`, `num` = நம்) as often as English: `cue_or_num` for `num`, drop `ur` or accept the loss
   (64 en vs 39 ta uses). `vs` is fine (922 en / 6 ta).
6. **`frontend/common/sanitize.py:321` / `:335`:** a shouted word that is in `lexicon`'s shouted list or in `function_words.tsv` / the hi/ta chat
   spellings must be lower-cased even when it is an acronym-table key (`FIR` stays: ambiguous: use the neighbours) and the "short with no vowel"
   fallback should not keep `BHT KNJM SMJH THN KRN MTLB SHYD GHR` capitals (they are `short_forms.tsv` hi/ta keys).
7. **Acronym table:** `ipo`, `fir`, `hal`, `pan`, `pin`: add a lowercase-only hint (a lowercase `ipo` with no digit or `IPO` context is the Tamil word).
8. **A last-resort repair (optional):** a post-tagger check that flips EN -> pair language for the unambiguous bigrams in a small table (`tab tak`,
   `tab to`, `wahan the`, `sun lo`): it needs no model, but it adds rules the PS calls a patch; only worth it if retraining cannot fix it.

See `outputs/homograph_audit/summary.md` for the per-form tables.
