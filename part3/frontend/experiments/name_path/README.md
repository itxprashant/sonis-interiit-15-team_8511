# name path

**Promoted 2 Dec** (Member A: ship the rule and the lexicon, no tagger retrain): the rule is `frontend/common/name_reader.py`, the round 8 tables are `frontend/data/name_lexicon.tsv` / `name_phrases.tsv` (`python -m frontend.data.build_name_lexicon --src outputs/name_path`), `LiveXlit._name_extras` adds the run, stem and English-ending keys, and `render.py` keeps a NAME word's own dot (`Ltd.`, `Jr.`) off the full stop. Default `RIME_NAMES=reader`; `RIME_NAMES=table` is the 1 Dec path. `rule.py` re-exports the module so the scripts below run as they did. Everything below is the study as it ran.

**Question.** A Latin word inside a NAME span is read by the names table, else by IndicXlit top-1 alone
(`make_name_translit`, `frontend/renderer/pipeline.py`). Outside a name the same word would go through the function-word table,
the short-form table and the MuRIL rerank. Red-team probes (2 Dec) show IndicXlit top-1 misreads the words a name shares with the
rest of the reply: English function words (`of` -> ओएफ, `The` -> थे), English abbreviations (`Pvt Ltd` -> पीवीटी ल्ट्ड), initials
(`A.` -> आ, `K.` -> க், `S.` -> ஸ்), short names IndicXlit spells as letters (`Om` -> ओएम), words glued with a hyphen or a dot
(`Rahul-ji`, `R.Karthik`, `Kamal-kku` stay Latin), titles (`Dr.` -> डीआर), possessives (`Kumar's` -> कुमारों, an oblique plural).
A tagger mistake moves these words in and out of NAME spans, so the reading of a word changes with the tag.

Does a rule fix those misreads without changing a name the current path reads right? Can the gazetteer (the Wikipedia / Wikidata
proper-noun tables built for the tagger's training data) also correct IndicXlit's spelling of a name at run time?

> **Rule** (`rule.py`): a NAME tag changes only how an *unknown* word is read. Every word the reply has a fixed reading for is read
> the same way inside a name as outside one.

Per whitespace word (`read_word`):

1. a possessive `'s` (not a names-table word, not a title, not a lexicon key such as `Domino's`): the stem is read by these
   steps and an s is added in the script (`add_s`: राहुल्स, प्रियास, ராகுல்ஸ்); after a hissing sound the s is not said
   (`Ramesh's` -> रमेश, as IndicXlit also does);
2. an apostrophe between letters is dropped unless the word is a title (`McDonald's` -> `McDonalds`; `Hon'ble` stays);
3. split at `-` and `.` between letters; a web ending after a dot is said with the dot (`Shaadi.com` -> शादी डॉट कॉम).

Per piece (`read_piece`), first hit wins: native script as written; diacritics folded (`José` -> `Jose`); a single letter is a
letter (a Latin capital, said in English as codes spell letters); the pair's hand-written function words (`function_words.tsv`,
`source` = hand: `ji`, `ko`, `abhi`; before the table since run 7, so Tamil `Anna` is அண்ணா, F10); the names table, except that a
spelling that is only a row's alias gives way to the lexicon (run 7, F9); a title of `name_titles.tsv` (an English one stays
English: `Dr` -> Doctor; a Hindi / Tamil one is read as a word: `Smt` -> श्रीमती); an English function word stays English (`of`,
`The`, `and`); an English abbreviation (`short_forms.tsv`, kind `abbr`; the `on = tag` rows only on a whole word: `Bros`, `Corp`,
but `Co-operative` keeps `Co`); the gazetteer word lexicon (optional, `lexicon.py`); IndicXlit n-best, skipping a candidate that
spells a short piece's letters (`om` -> ओएम = O M); IndicXlit top-1.

Per run of NAME words (`run_readings`, optional): a gazetteer phrase covers its words (longest first: `Anna Nagar` ->
அண்ணா நகர் although `Anna` alone reads அன்னா); `St` / `Rd` / `Mt` / `Ave` read by position (`St. Mary's` -> Saint, `Park St.` ->
Street); a short form that needs a number after it (`Gate No. 4` -> Number). A dot alone decides nothing (a name can end a
sentence: `Max.` is not maximum).

**The lexicon** (`lexicon.py`). One spelling per lower-case Latin word (`lex_key`: edge dots and quotes off, inner apostrophe
dropped, diacritics folded) and per multi-word phrase, voted from the gazetteer's reference spellings (Wikidata labels, Wikipedia
titles; never Gemma or Aksharantar fills) where the English title and the native title have the same number of words and each
word pair sounds alike (`eval.scoring.p3_score.sound_key`: drops translations such as भारतीय for Indian). Tamil comes from
Indian entities only and drops purist spellings (`purist`: a prothetic இ / உ, the h dropped, a grantha letter replaced:
இராகினி, உரோமன், விசால்); the most-voted spelling wins (run 7's rule that a title's last word decides chose another word, not a
joining form: Jai ஜே; off since run 8, kept as an arm). Since run 8 a Tamil title word votes in the form it has said alone
(`cite_form`: a joining form before the next word is undone), and a Tamil spelling with fewer grantha letters than IndicXlit's
reading does not vote (`xlit_grantha`: Thomas தாமஸ், not தாமசு). A Hindi spelling the sound test fails can still vote when it
sounds like one of IndicXlit's top 5 readings (`xlit_rescue`: Delhi दिल्ली, Mysore मैसूर, Iyer अय्यर), in both languages (run 8).
Its cost: a few translations vote (Hospital अस्पताल, Valley वादी, WC-N29) and Tamil Delhi is the formal தில்லி where a reply
says டெல்லி. Run 9 rescued only words with no sound-alike spelling of two votes, Hindi only: no better, 7 Hindi words and 108
Tamil entries worse; reverted (`xlit_rescue`). Not gated by IndicXlit's
n-best: the gate kept good spellings out (मिर्ज़ा, மெட்ராஸ்). A romanised Hindi word that is also an English word
(`roman_colliders.tsv`: `main`, `to`, `par`) gets no word entry: Hindi film titles vote `main` -> मैं, but in a name `Main` is
English (`MG Main Road`); the whole title keeps its phrase. Tamil word pairs are compared with voicing folded (`ta_fold`):
`sound_key` romanises ச as `jh` and க / த / ப voiced, so `Salai` / சாலை, `Siva` / சிவா and `Singh` / சிங் failed the
sound-alike test and Tamil lost a third of its pairs. Since run 7, Hindi spellings that differ only in a nukta, a chandrabindu or
a nasal written as a half letter before a stop (`variant`: इंदौर / इन्दौर) vote as one class and its most-voted member is
written, so a place the two conventions split (WC-N13) still gets an entry; a form with a danda or a Devanagari / Tamil digit or
sign is dropped (`SIGNS`); the `v1` arms (one vote enough) are reported next to the two-vote default.

**Inputs.**

1. `probes.py`: hand-labelled red-team replies (test inputs written for this study, never training text), current vs rule.
2. dev-R `tune` name spans (`eval/data/devr/final.jsonl`, split `tune` only; `hold` is gated), gold native spelling per span,
   two table settings: `names.tsv` as shipped, and `names.tsv` without the eval name pool (the `test` keys of `names.pools()`).
   Eval and dev-R names are drawn from that pool, so with the table on every dev-R name is a lookup hit (finding F1 below).
   `devr_e2e.py`: the same replies through `SpanFrontend` with the C3 tagger's stored labels (`outputs/name_path/devr_tune_c3`).
3. Gazetteer Indian entities (`outputs/gazetteer_v1_merged`, `outputs/wiki_lists/gazetteer_wd`: `org_in*`, `place_in*`,
   `place_wd_in`, `work_wd_in`, `person_wd_in`, `in_brands`), top 2,000 per file by sitelinks: how many entity names contain a
   word the rule reads differently (exposure), and an audit sample of 40 changed entities (`shared.rng.rng_for`, seed 4).
4. Lexicon held-out: 10% of gazetteer entities (`rng_for`, seed 4) kept out of the lexicon; their transliterated titles (the
   title's words all sound like the English ones) read by each arm, exact match per title and per word.
5. `tg_C3now_clean_validation` (cluster bench run, C3 tagger): names score before / after, decode and e2e, aggregate only (rows
   not read: validation is an eval set). Not run yet.

**Criterion (declared before the run).**

- dev-R tune: `name_said` (native gold) and exact match not lower than the current path in either table setting. Every changed
  word is listed.
- probes: each listed misread is fixed; no probe that reads right today changes.
- gazetteer audit: the rule reads at least 36 of the 40 sampled changed entities as well as or better than the current path
  ("would a speaker of the pair say this"). A rule step that loses a row is dropped and the audit is redone.
- validation: names (decode and e2e) not lower.
- No default changes here. Adopting the rule is Member A's decision.

**Run.**

```
python -m frontend.experiments.name_path.probe --xlit-dir models/indicxlit_dl [--parts probes,devr,gaz]   # CPU
python -m frontend.experiments.name_path.lexicon --xlit-dir models/indicxlit_dl --n-eval 1500 --world hi  # builds lexicon.json, phrases.json; held-out
python -m frontend.experiments.name_path.lexicon --xlit-dir models/indicxlit_dl --devr outputs/name_path/devr_tune_c3
python -m frontend.experiments.name_path.devr_e2e --run outputs/name_path/devr_tune_c3 --xlit-dir models/indicxlit_dl \
    --lexicon outputs/name_path/lexicon.json --phrases outputs/name_path/phrases.json
```

On cluster (since run 8; IndicXlit on the GPU, every step above in one job, logs in `$W/name_path/<TAG>/`): sync with
`CLUSTER_RIME=$W/rime_np shared/jobs/sync.sh`, then from `$W/rime_np` `submit -v RIME=$W/rime_np,TAG=r9 frontend/experiments/name_path/jobs/round.sh`
(header: the smoke line and the inputs it needs under `outputs/`).

Numbers: `docs/LOGBOOK.md` (2 Dec, "name path").

## Findings

- **F1. The names metric is a lookup-hit rate.** `eval/generator/samplers.py names()` draws eval names from the `test` pool of
  `names.pools()`, and the runtime table (`names.native`) holds every key of that pool. dev-R names come from the same pool.
  So a gazetteer or a new name reader cannot move the names score with the table on; the study measures with the eval pool
  turned off. Decision for Member A: is a runtime table that contains the eval names acceptable?
- **F2. `name_said` is saturated.** It accepts any spelling that sounds alike, so on dev-R it barely moves between arms; exact
  match against the gold spelling is the measure that separates them.
- **F3. The rule fixes every listed misread** (probes) and reads the gazetteer audit rows as well or better (function words,
  titles, initials, abbreviations, glued words, `Aa` -> आ not एए). The held-out titles improve a little in Hindi and not at all in
  Tamil from the rule alone: its steps fire on few gazetteer words.
- **F4. The lexicon is where the spelling gain is**, in both languages (held-out titles and dev-R without the eval pool). An
  ungated lexicon beats a gated one. Tamil needs the purist filter and Indian entities only: Tamil Wikipedia spells foreign and
  some Indian names in a purist convention that a Tamil-English speaker does not say.
- **F5. NAME.en on an Indian name keeps it Latin** (`LiveXlit._one` skips `.en`). On dev-R tune the C3 tagger calls few gold
  Indian name words `.en`, and most of those are saints' names in `St. X's` that are fine in English (Surat, Anna Salai are not).
  A relabel by lexicon key on plain EN words catches many English words (Good, Total, Bill), so it is not proposed.
- **F6. The gazetteer's first value is training data** (tagger recall, the NAME language); the lexicon is a second use.
- **F7. dev-R's tags call the adverb `Abhi` a name.** In `tune`, 26 of 41 `Abhi` carry the `NAME` tag (`tags`, from Gemma);
  25 of them are the adverb starting a sentence ("Abhi aapka issue senior team ..."), one is a name (`Abhi Danish Gaikwad`). The
  row's `normalised` text (अभी) and `names` list are right, so the names score is not affected; tag-level scores on dev-R count
  C3's `HI` as 25 missed names. Most of the gold name words C3 does not tag NAME are these, so reading the lexicon outside NAME
  spans has nothing to gain on dev-R. Decision for Member A: patch the tags.
- The rule reads a hand-written function word the same inside a name: the one real `Abhi` becomes अभी (IndicXlit अभि; it sounds
  the same, `name_said` holds). That is the price of reading a mis-tagged `Abhi` / `par` / `ji` right.
- **F8. The tagger keeps a name's spelling consistent within a reply**: on dev-R tune no reply reads one name two ways, so no
  reply-level pass is proposed.
- **F9. A few names.tsv aliases read as another name.** An alias spelling (a row's later Latin spelling) maps to its row's
  native form; four of them are a different name: `Basu` -> वसु, `Bandyopadhyay`, `Chattopadhyay`, `Vetrivel`. Where the table
  and the lexicon disagree on an alias, the lexicon was right every time (alias audit, LOGBOOK). Run 7 lets the lexicon win
  for an alias-only spelling; the rows themselves are Member A's data to fix.
- **F10. Tamil `Anna` is அண்ணா.** The table's Tamil cell is அன்னா (the person); every dev-R `Anna` is அண்ணா (the address
  word, Anna Nagar, Anna Salai, Annadurai), and Tamil writes Anna Hazare அண்ணா too. The hand-written function words already
  say அண்ணா; run 7 reads them before the table (no other hand word is a table spelling).
- **F11. A table row with no cell in the reply's script read in Devanagari** (`names.forms` falls back to Devanagari: a Tamil
  reply's `Ritu` read रितु). Fixed in the runtime (`names.native` keeps such a word Latin for IndicXlit;
  `frontend/common/tests/test_names.py`); empty cells: `raja` (hi), `sathish` (hi), `ritu` (ta).
- **F12. A NAME span that runs one word too far** takes a Hindi word into the name path (`Er. Komal varna connection`:
  वर्णा, the plain path's MuRIL rerank reads वरना). The name path has no context, so it cannot rerank; the fix belongs in the
  tag seam (below). On dev-R tune the only lower-case Latin word C3 tags NAME is this one.

## Where it went (proposed 2 Dec morning; 1-4 and the `Jr.` half of 8 adopted 2 Dec, 5 and 7 not built)

1. The rule replaces `make_name_translit` in the xlit seam (`LiveXlit(translit, name_translit=...)`); the renderer is unchanged.
2. The lexicon is a data file under `frontend/data/` built by a script from the gazetteer (`lexicon.py build`), read by the rule's
   lexicon step; its provenance goes in the manifest (Wikidata CC0, Wikipedia titles CC BY-SA).
3. The run step (phrases, positional words, number-cued short forms) needs the run of NAME words: `LiveXlit._one` keys
   `names[core]` per word, so a run reading is keyed per word (the probe's `add_phrase_keys`). Two runs in one reply that read
   the same word differently (`St. Mary's` and `Park St.`) share one key: the later wins. Keying by the span core would fix it but
   couples LiveXlit to the renderer's span boundaries.
4. `LiveXlit._one` also keys the stem of a word with a glued ending (`probe.add_stem_keys`): the renderer splits `Kamal-kku` /
   `Rahulजी` before it looks the name up, so today the stem misses and the name stays Latin. The probes run with this on.
5. Data rows, not code: `short_forms.tsv` `Rd` (no dot), `Mt`, `Apt`, `Ave`, `Sec` (on = tag); `name_titles.tsv` `md` -> Mohammad.
6. On the bench's setting (names table as shipped, C3 tags) the rule + lexicon + run step change no dev-R tune reply: every dev-R
   name is a table hit (F1). The gain is on names outside the table.
7. Tag repairs go in the tag seam, next to `pipeline.relabel`, not in the name reader (not built): a lower-case Latin word that
   ends a NAME span and is not a names-table word is a plain word of the reply (`varna`, F12; `to` in `Rahul to`, WC-N7), so
   the plain path's function-word table and MuRIL rerank read it in context; an English function or address word (`sir`) is
   plain English. The NAME.en relabel (F5) would be a second repair there.
8. The two misreads that need the span (WC-N11 glued Tamil ending, WC-N12 the dot after `Jr.`) are renderer fixes.

Layers, outermost first: the tagger's training data (the gazetteer as name swaps: recall and the NAME language, F6) decides
which words reach the name path; the tag seam repairs spans the tagger gets wrong in a known way (7); the name reader (rule +
lexicon + run step) reads what reaches it; the renderer places the reading (8). A word the tagger misses entirely stays on the
plain path, which reads a name that is also a Hindi word right (`Khushi` -> खुशी, dev-R) and leaves the rest to IndicXlit +
MuRIL.

## Round 10 (2 Dec, after the promotion): the Gemma fill in the lexicon's gaps

**Question.** The shipped tables take only reference spellings (Wikidata labels, Wikipedia titles). `spell_names` (Gemma 4
31B-it, `dataset_generation/data/final_v7`) has spelled the gazetteer_wd names that have none, and v1's merged files carry its
earlier fill (src `gemma`). Does a word or phrase that the reference vote leaves out, voted from the Gemma spellings with the
same filters (sound test, colliders, Tamil from Indian entities only, grantha), read names better?

**Inputs.** `lexicon.py --gemma-work $W/final_v7/gazetteer_wd_gemma/_work` (`gemma_fill`: the work folder's answers put in the
entities' empty cells as `spell_names`' merge does, same `valid` check, keyed by (en, category); the finished shards and the
running job's lines at the time of the run). Arms: `shipped` (the round 8 build on the train entities), `shipped+gemma gap`
(Gemma-only votes for the keys `shipped` lacks: a reference spelling always wins), `shipped+gemma pooled` (Gemma and reference
votes counted together; reported only). Written: `lexicon_gemma.json` / `phrases_gemma.json` (the gap merge on every entity).
Job `jobs/round.sh` with `GEMMA=<_work>` and `STEPS=lex+devr_lex+devr_lex_g+e2e+e2e_g`.

**Criterion (declared before the run).** The gap tables replace the shipped ones if, against `shipped`: (1) held-out exact title
is not lower and CER not higher in hi and ta (ta all and Indian); (2) dev-R tune gold names (names.tsv spellings, the eval pool
out of the table): exact and said not lower; (3) dev-R tune end to end not worse; then validation names (aggregates only) not
lower than the reader's 91.1 e2e / 91.3 decode. Otherwise the shipped tables stay.

**Result: passed, adopted** (`docs/LOGBOOK.md` 2 Dec 13:10, numbers in `docs/results.md`). Every check went the gap's way or
held; validation did not move (the names table, read first, holds the eval pool's names). Before adoption the build leaves out
the Gemma-only words that `function_words.tsv` spells otherwise (`build_name_lexicon.gap_guard`: hame, bahar), so a chat word
the tagger calls NAME reads as it did before the fill. Rerun on the complete fill (`g2`, LOGBOOK 2 Dec 13:55): passed again with
the same margins (only the Hindi tables grew; Tamil keeps Indian entities, which the first run already had), so those tables ship.

## Round 11 (2 Dec): common English words out of the Gemma gap

**Question.** Gemma spelled whole entity names, so a common English word that the reference vote leaves out gets the spelling it
has in some foreign name: `pay` पाय (Google Pay reads गूगल पाय), `date` दाते, `ray` राय, `august` ऑगस्ट. Before the fill these
went to IndicXlit, which reads the English word. Does leaving the common English words (`frontend/data/en_common.txt`: the words
of `en_words.txt` with wordfreq Zipf >= 4, 7,080 words) out of the gap lose anything? Reference keys are not touched; phrases are
not touched.

**Inputs.** `build_name_lexicon.gap_guard(ref, filled, chat, common)` (the shipped build's guard, chat words as round 10 plus
`common_english()`); `lexicon.py --guard` adds the arm `shipped+gemma guard` (the guard on `shipped+gemma gap`), prints the brand
probes (`BRANDS`, reported only) and writes `lexicon_gemma.json` guarded, so `devr_lex_g` and `e2e_g` read the guarded tables.
Job `jobs/round.sh` with `GEMMA=<_work>`, `GUARD=1`, `STEPS=lex+devr_lex_g+e2e_g`; the unguarded side is round 10's `g2`.

**Criterion (declared before the run).** The guard ships if, against the unguarded gap (`g2`): (1) held-out exact title not lower
by more than 0.002 (3 titles of 1,500) and CER not higher in hi and ta; (2) dev-R tune gold names exact and said not lower;
(3) dev-R tune end to end exact native and said not lower; (4) validation names not lower than 91.1 e2e / 91.3 decode. The
brand probes are reported, not scored. Otherwise the unguarded g2 tables stay.

**Result: superseded (2 Dec 14:40).** The smoke (242438, 60 held-out titles): the guard arm equals the gap (exact title 0.600,
CER 3.0); brands read गूगल पे, अमेज़न पे, पे कमिशन (gap: पाय). Validation with the guarded tables (242440): names 91.3 decode /
91.1 e2e, as g2. The full run (242439) was cancelled: Member A decided the tables hold proper nouns only, a wider change than
this guard. Every common English word leaves the lexicon, reference rows too (`en_common.txt` redefined: lower case in Webster's
Second, or Zipf >= 4 and not a web2 proper noun), a phrase of common words only leaves the phrases, and an audit of the fill's
English words drops 245 Gemma spellings (`name_audit_drop.tsv`). Shipped on its validation check (`docs/LOGBOOK.md` 2 Dec 14:40).

## Open edge cases

Each one also has a row in `docs/wrong_cases.md` while the shipped reader misreads it (the fixed rows were deleted on promotion).

- `Rahul/Rohit` (slash) stays Latin. `Kamal-kku`, `Kumar-oda`, `Kamalக்கு`: the current path leaves the whole word Latin
  (`LiveXlit` keys `Kamal-kku`, the renderer looks up `Kamal` after `split_ending`); the rule reads the name but the renderer
  glues the Latin ending back (கமல்kku). The fix is in the renderer (read a Latin glued ending of a NAME span in the reply's
  script). None in dev-R tune.
- `Ramesh Jr. ka`: fixed on promotion (`render.py`: a NAME span whose last word owns its dot, `name_reader.own_dot`, followed by
  a word that does not start a sentence, keeps the dot off the full stop; `test_punctuation.py` G16-G19).
- `Sons` -> सोंस; a lone `St` (no word on either side); `Mx`.
- `Anna` is a person (अन्ना, the names table) and the first word of Tamil places (Anna Nagar, Anna Salai: அண்ணா, after
  Annadurai). Since run 7 the hand row reads Tamil `Anna` அண்ணா before the table (F10), so Anna Hazare is அண்ணா too, as
  Tamil writes him; a Tamil reply about a woman named Anna (அன்னா) is the cost.
- The lexicon prefers a Hindi word over an English loan for a few English words: `academy` -> अकादमी (IndicXlit एकेडमी),
  `upper` -> ऊपरी (अपर), `italian` -> इतालवी, `russian` -> रूसी, `solar` -> सौर, `korean` -> कोरिया (Korea); and Hindi forms
  such as `jatiya` -> जातीय. They come from translated titles whose words share a root (Upper Assam, ऊपरी असम): their sound
  ratio (75-80) is the one of good entries (Houston, Luke, Simon), so no sound threshold splits them. No general gate separates these from the good entries:
  gating English-word keys by IndicXlit's n-best drops 85 Hindi entries, mostly good; keeping only votes whose every pair sounds
  alike keeps अकादमी and drops 1,272 of 5,522. A gate on common English words (wordfreq Zipf >= 4) drops 31 entries, about two
  thirds of them good, and keeps `academy` and `centre`: not adopted either.
- A colonial spelling fails the sound test; since run 8 the lexicon learns it when IndicXlit reads the native form alike
  (`xlit_rescue`: Delhi, Mysore, Madras, Bombay), but not `Meerut` (मेरठ, IndicXlit मीरट), WC-N14. Only a hand row or a
  names-table row would read it.
- A hand-written function word that is also a name reads as the word: `Rahi` -> रही (the poet is राही), `Wali` -> वाली (वली),
  `Han` -> हाँ (हान). A mis-tagged function word is far more common than these names (F7), so the hand rows stay first.
- `IIT-Madras`: the split leaves `IIT`, which IndicXlit reads ஐட் as a word (the current path keeps the glued word Latin, which
  the voice spells). The letter-spelling guard (`SHORT`) skips all-capital pieces; an all-capital piece of a split word kept
  Latin would match the current path.
- Camel case (`OnePlus` -> ओनेप्लस) is one IndicXlit word. Splitting it at the capitals reads worse (20 brands, `camel` probe
  in the LOGBOOK): Hindi whole as good or better on all 20 (PhonePe फोनपे, split फोन पीई; ShareChat शेयर चट; WhatsApp
  व्हाट्स अप्प), Tamil better split only for AirIndia (ஐரிந்தியா) and worse for CarDekho (சிஏஆர்). No split step. A brand with
  a digit or a symbol (`7UP`, `H&M`, `Jio5G`) stays Latin on both paths, which the voice reads in English.
- Tamil purist spellings that `ta_fold` lets back in (அசீசு, சாகு) are caught by the grantha filter (`drop_grantha_loss`).
