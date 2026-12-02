# MuRIL tagger: error analysis of the last benchmark run

Written 2026-11-15. Every number below comes from `python -m eval.experiments.tagger_error_analysis.analyze`
(tables in `outputs/tagger_error_analysis/tables.md`, every example in `examples.json` next to it).

## What was analysed

| | |
|---|---|
| Tagger | V2 (MuRIL + CRF), weights `V2_s1234`, the model behind the mid-term numbers |
| Main run | `v7_rules` on the cluster (tagged 11 Nov), rescored 15 Nov with the current scorer: `outputs/holy/v7_rules_judge_smoke/` |
| Data | `eval/data/clean`, split `test`: 519 replies, 11,797 words, 865 facts, 261 names, 755 other spans |
| Second run | `outputs/holy_v10_hw/`: the 100 hand-written replies (292 facts, 57 names). Only `rows/` is on this machine, so no labels or confidences |
| Compared systems | `regex@decode` (gold tags) and `regex@e2e` (tagger tags) use the same readers, so a span right in the first and wrong in the second was lost by the tags. `rules@e2e` is the rules-only control |

**Limits of this analysis.**
- It reads the **test** split. Use it to choose what to work on. Do not turn its examples into rule fixes: develop
  those on `validation` (needs a `tag` stage run with `SPLIT=validation`; the weights are only on the cluster).
- Text verdicts are the strict Appendix B list. A few "lost" ranges below are readings a listener would accept.
- The LLM judge has only a smoke run (105 texts), so it is not used here.

## Summary

1. **The headline tagger numbers are wrong in both directions.** Five class definitions differ between the eval set
   and the labelling prompt the tagger was trained on. On those spans the tagger does what it was trained to do and is
   marked wrong. Without them it is at 98.4 % on facts (reported 92.0 %) and 97.4 % on names (reported 87.0 %).
   The same check also misses real errors: on the hand-written set, 18 of the 24 facts lost by the tags are marked "tag ok".
2. **In text, the tagger costs 17 of 865 test facts (1.7 points) and 24 of 292 hand-written facts (8.2 points).**
   The hand-written set is where better tagging pays.
3. **Ranges joined by a word are the largest single loss on test**: 10 of the 17 facts. The cause is the convention
   ("two facts with a plain word between"), which leaves the joiner to the plain-word language guess: `to` is read as
   Hindi तो in 6 of 7 hi-en cases.
4. **Reading language of numbers is the tagger's weakest output**: 69 to 80 % agreement on ordinals and fractions,
   against 99.7 % for the language of ordinary plain words. In ta-en every disagreement but two is English read as Tamil.
5. **Bare numbers that need the sentence to be typed** (money with no currency word, helpline and train numbers, drug
   strengths) and **codes outside the training domain** (`localhost:8080`, `Home_5G`) are the other real misses.
6. **Confidence does not find these errors.** 70 % of the wrong range tokens have confidence 0.95 or more. The errors
   are systematic, so the fallback's confidence trigger cannot be the fix.

## 1. Problems in how the tagger is measured

### 1.1 Five class definitions differ between the eval set and the training prompt

The eval gold follows `eval/data/README.md`. The tagger learned prompt v3e (`dataset_generation/data/gemma_labels/prompt.py`).

| Span | Eval gold | Training prompt v3e | Test spans | Tagger gives the gold class | Right in text, tagger tags / gold tags |
|---|---|---|---|---|---|
| Range joined by a word: `₹100 se ₹500`, `9 am to 4 pm`, `11 முதல் 13 Nov` | one RANGE fact | "two separate facts with a PLAIN word between" (line 41) | 57 (+2 juxtaposed) | 3 | 47 / 55 |
| Range joined by a symbol: `2-3`, `₹500-1000` | RANGE | RANGE | 34 | 32 | 31 / 32 |
| Short forms: `Opp.`, `A/c`, `Stn.`, `w.e.f.` | ABBREVIATION | PLAIN ("short forms of words ... are PLAIN", line 82); ABBREVIATION is only a title before a name | 129 | 0 | 42 / 36 |
| Titles: `Dr.`, `Prof.`, `Er.` | ABBREVIATION | ABBREVIATION | 47 | 46 | 45 / 47 |
| A name inside an address: `rahul` in `rahul65@oksbi` | listed as a NAME | EMAIL | 28 | 0 | 11 / 11 |
| Fraction before a unit: `2½ din`, `1/2 GB` | FRACTION, then the unit | MEASURE, whole (`½ kg (MEASURE)`, line 74) | 28 of the 35 mistyped fractions | 0 | 32 / 34 of the 35 |
| Scores and ratios: `178/6`, `3:1` | CARDINAL | RANGE ("scores (RANGE)", line 74) | 7 | 0 | 2 / 3 |
| Web address: `tnreginet.gov.in` | EMAIL | ID (line 61) | 3 | 0 | 1 / 1 |
| Acronyms said as a word: `PAN`, `SIM` | LETTERS (`P A N`) | PLAIN (line 83) | 3 | 0 | 1 / 3 |

**Evidence that this is convention and not model failure:** the split inside one class. Symbol ranges 32 of 34,
word ranges 3 of 57. Titles 46 of 47, short forms 0 of 129. The tagger is near-perfect on the half it was taught.

**Effect on the reported numbers.**
- Facts given a run of their class: 796 of 865 = 92.0 %. Without word-joined and juxtaposed ranges: 793 of 806 = 98.4 %.
- Names tagged NAME: 227 of 233 = 97.4 % once the 28 address handles are set aside (reported 87.0 %).
- "Range 38 %" and "Abbreviation 26 %" in `docs/part3_overview.md` section 3 describe the mismatch. The overview's
  explanation for ranges (training data has 1.4 % ranges, nearly all chat-style) is only part of it: the prompt tells
  Gemma not to label word-joined ranges as RANGE at all.

**On the hand-written set** the same thing happens with places. 13 of 57 names are untagged; at least 10 are places,
a film or a medicine (`Lodhi Garden`, `Sriharikota`, `கோயம்பேடு`, `Kaatru Veliyidai`, `Coldrif`). The prompt says
places and brands are PLAIN (line 90); the problem statement counts them as names. 10 of the 13 are still read right.

**Next steps**
- Decide each row once and write the decision in `docs/tags.md`. My recommendation per row:
  - *Word ranges:* make them RANGE in training (see 2.1). The gold-tag path already reads 55 of 57.
  - *Short forms:* keep PLAIN in the tagger and expand them from a table. Tagging does not help: gold tags give 36 of
    129, tagger tags 42. The loss is the expansion table (`frontend/regex_based/tags/abbreviation.py`).
  - *Names in addresses:* drop them from `names` by rule in `eval/curation/clean.py`. 17 of the 28 are counted as
    wrong names for our system, with gold tags too.
  - *Fraction + unit, scores, web addresses:* accept the tagger's class in `eval/runner/data.py` `tag_ok`; the readers
    already recover most.
  - *Places:* add places to NAME in the next labelling prompt, or keep PLAIN and accept it in `tag_ok`. This one
    changes what the transliterator sees, so test it on validation.
- Report the two halves separately in `eval/runner/report.py` (word vs symbol ranges, titles vs short forms).

### 1.2 `tag_ok` is too lenient to find the errors that cost facts

`tag_ok` (`eval/runner/data.py:87`) is true when any overlapping run has the gold class. It does not look at extent,
reading language or neighbours.

| Set | Facts lost by the tags | of them marked "tag wrong" | of them marked "tag ok" |
|---|---|---|---|
| test | 17 | 14 | 3 |
| hand-written | 24 | 6 | 18 |

Examples marked ok and lost: `DL 3C AB 4567` (the `DL` is left out, conf 0.75), `2018 PN22` (`2018` tagged as a year),
and on the hand-written set `KA 05 MJ 2026` and `33 1234 5678 90` (tag types `ID|DATETIME`), `AED 500` (`LETTERS|MONEY`).
For the other 15 hand-written cases the labels are not on this machine, so the cause is unknown.

A strict check (one run, gold extent, gold class) gives facts 88.0 %, names 85.4 %, others 57.8 % exact
(`tables.md` section 2), but it inherits the convention problems of 1.1.

**Next steps**
- Copy `labels_tagger.json` and the traces of `v10_hw` from the cluster (`workdir/member_a/holy_out/v10_hw/`) and rerun
  `HW=... python -m eval.experiments.tagger_error_analysis.analyze`. This is the cheapest way to see the 18 hidden losses.
- Add the strict outcome (exact / longer / shorter / split / other class / missed) to `rows/tagger.csv`, and set
  `lost_at = tagger` whenever gold tags are right and tagger tags are wrong, whatever `tag_ok` says.

### 1.3 Noise in the gold tokens

- **Gold spans change language mid-span.** 15 of 74 multi-word RANGE spans and 11 of 124 DATETIME spans have tokens
  with different gold languages (`3 pm`/en `se`/hi `5 pm`/en). `docs/tags.md` says every token of a fact has one
  language. `gold_labels` then cuts the span into several runs, so the per-token RANGE accuracy (21.4 %) and the
  `regex@decode` input are both affected.
- **Gold language of plain words is wrong more often than the tagger.** hi-en disagreements on ordinary words (13 of
  4,916) include `number`, `note`, `total`, `score`, `line`, `plot`, `counter` with gold = Hindi. In ta-en, 13
  disagreements are English stems with a Tamil suffix (`date-ல`, `late-ஆ`) where gold says Tamil and the prompt says
  English. ALL-CAPS Latin words disagree 10.6 % of the time in hi-en (25 of 235), a mix of gold errors (`INSURANCE`,
  `CLAIM` = Hindi) and tagger errors (`TURANT`, `ISSE` = English).
- So the per-token language accuracy (98.4 %) cannot be read more finely than about one point on this set.

**Next step:** a one-off patch pass on the gold `langs` (ALL-CAPS words, stem + suffix tokens, one language per span)
through `patches.jsonl`, then rebuild `clean`.

### 1.4 What the run never exercises

- The longest reply is 40 words. The 60-word windowing, the cut at sentence ends and the BIO repair in
  `tagger/muril.py` are never run by this benchmark. No word hits the 192-subword limit either.
- The run is test only. There is no tagger run on `validation`, so there is nothing to tune on.

**Next step:** a tagger run on `validation` (1,187 replies, seconds of GPU), and a small long-reply check: join two or
three validation replies and compare the labels with the labels of the parts.

## 2. Real tagger problems

### 2.1 Word-joined ranges: the joiner and the neighbours go wrong

10 of the 17 test facts lost by the tags are ranges (9 typed as two facts, 1 by reading language).

- **The joiner is read in the wrong language.** `to` between two numbers is tagged Hindi in 6 of 7 hi-en cases and
  Tamil in 2 of 10 ta-en cases. The output is then `बीस हज़ार रुपये तो चालीस हज़ार रुपये` and `ஆயிரம் ரூபாய் டோ ஆயிரத்து ...`.
- **The two ends lose their shared unit.** `5 to 13%` becomes CARDINAL, CARDINAL; `5 to 8 days` becomes CARDINAL,
  CARDINAL, MEASURE (6 cases); `2 முதல் 11 Nov` becomes CARDINAL, DATETIME, read as "two from November eleven".
- **Juxtaposed ranges** (`20 30 rupe`, `14 hour 15 hours`) are one MONEY or MEASURE span and no reader takes them.
- Some of the 10 are strict-list misses only: `two thousand five hundred rupees to ten thousand rupees` is not on the
  accepted list because the currency is said twice.

**What the training data holds** (`python -m eval.experiments.tagger_error_analysis.train_ranges`, `gemma_v1` split train):

| Word-joined number pattern (number + `se`/`to`/`से`/`முதல்` + number) | Count | Share |
|---|---|---|
| two facts with a PLAIN joiner (what the prompt asks for) | 2,308 | 94.8 % |
| one RANGE span (what the eval gold wants) | 67 | 2.8 % |
| partly RANGE | 54 | 2.2 % |
| joiner inside another span | 5 | 0.2 % |

- The pattern is not scarce: 2,434 cases in 386,074 rows, 578 of them in `cucom_agent` and 702 in `claude_synth_hi`.
- It is not label noise either: 95 % follow the prompt. The labels are consistent and defined differently from the eval.
  Of the 6,401 RANGE spans in train, 85 are joined by a word.
- The joiner `to` in these patterns **is** noisy: Hindi in 79 of 380 hi-en cases (21 %) and Tamil in 206 of 461 ta-en
  cases (45 %). That is where `तो` and `டோ` come from.

**Next steps**
- Relabel in the training data, no LLM needed: in `gemma_v1`, a number span + `se|to|से|முதல்|-லிருந்து` + a number
  span of a compatible class becomes one RANGE span (about 2,400 new RANGE spans, +38 %), and `to` between two
  numbers gets language `en`. Retrain V2 (39 min on one A100) and compare on `validation`.
- Synthetic agent-style ranges (`dataset_generation/data/synthetic/v4/`) are optional after that: the relabel alone
  gives enough examples.
- Until then, a merge rule in `frontend/regex_based/route.py` for the same pattern would recover most of them. It is
  a rule beside a trained part, so it needs its own ablation row.

### 2.2 Reading language of numbers

Spans the tagger typed right, agreement with the gold reading language (`tables.md` section 7):

| Class | hi-en | ta-en | Direction of the errors |
|---|---|---|---|
| ORDINAL | 78.6 % (42) | 80.0 % (40) | ta-en: 8 of 8 English read as Tamil |
| FRACTION | 80.0 % (25) | 69.2 % (26) | hi-en: 5 fractions given **Tamil** in a Hindi reply |
| MEASURE | 92.3 % (39) | 86.8 % (38) | ta-en: 4 of 5 English read as Tamil |
| MONEY | 98.9 % (95) | 90.1 % (71) | ta-en: 7 of 7 English read as Tamil |
| DATETIME | 97.3 % (111) | 97.6 % (85) | |

- 10 spans are lost in text for this reason alone: `10th counter` → `दसवां counter`, `20th floor` → `இருபதாவது floor`,
  `50 GB`, `10 mins`, `20 litres`, `11am-1pm`.
- Facts are not hurt in the score, because Appendix B accepts either language (MONEY: 8 of 8 still right). The cost
  is in the 2 naturalness points: an English noun phrase with a native number in the middle.
- The tagger predicting Tamil in a hi-en reply is caught by `route.py`, but it shows the language part of the joint
  label is not conditioned on the pair.
- Low confidence goes with these: 0.57, 0.65, 0.59, 0.37 on four of the ten.

**Next steps**
- The prompt's rule for this is deterministic (native cue → native; AM/PM → English; otherwise the majority of the two
  nearest plain words each side). The language of ordinary plain words is 99.7 % right, so compute the reading language from the
  tagger's own plain-word labels with that rule and compare with the learned one on `validation`. Needs an ablation.
- Check the gold first on a sample of 50: the gold language comes from the same Gemma prompt and may be the noisy side.

### 2.3 Bare numbers that need the sentence

| Gold | Tagger | Example | Lost in text |
|---|---|---|---|
| MONEY | CARDINAL | `2 lack me 195180. Or 1999` (conf 0.56, 0.47); hand-written `Saade 3 lakh` | yes |
| PHONE | CARDINAL / DATETIME | `emergency-க்கு 112 dial` (0.43); hand-written helpline `1930` twice | yes |
| ID | CARDINAL | hand-written train `12002`, `2 1 7 9` | 1 of 2 |
| CARDINAL (drug strength) | MONEY | `Metformin 500` twice | yes |
| DATETIME | ORDINAL | `2nd & 4th Sat` (0.44), `1ஆம் தேதி` (0.74) | yes |
| DATETIME | MEASURE | hand-written `2130 hrs` | yes |
| MONEY | PLAIN | hand-written `௹300` (Tamil rupee sign) | yes |
| ORDINAL | ID | `2ND`, `22ND` in capitals, 3 cases | yes |

These are few on test (5 facts and 5 other spans) and frequent on the hand-written set. Most have low confidence, so this is the
group the fallback's confidence trigger can help with.

**Next steps**
- Targeted synthetic rows for each pattern (short dial codes after `dial`/`call`, train numbers after `train`,
  money without a currency word after `me`/`mein`/`ka`, drug name + strength, capitalised ordinals, `௹`).
- Check whether the fallback thresholds (`frontend/fallback/thresholds.tsv`) send these to the LLM: all but
  `Metformin 500` should be under tau for CARDINAL (0.942).

### 2.4 Codes and acronyms outside the training domain

- Hand-written IDs left PLAIN: `localhost:8080`, `Home_5G`, `fix/login-null-check`. All three lost.
- IDs with a year-like or word-like group are cut: `KA 05 MJ 2026` and `33 1234 5678 90` (ID + DATETIME),
  `2018 PN22` (DATETIME + ID), `DL 3C AB 4567` (first group dropped).
- Acronyms not seen in training are PLAIN and then read as a word: `UHID` (2 of 7 on test, conf 0.47 and 0.92), `id`,
  `sd card`. 6 of the 7 untagged LETTERS spans are lost in text. The listening test noted the same (`UHID` read as a word).
- Station codes (`NDLS`, `UBL`, 10 cases) are tagged ID, not LETTERS. Harmless: both are spelled.

**Next steps**
- Add technical agent text to the labelled pool (coding agent, smart home, network names): rows 26 to 50 of the
  hand-written set show the kind.
- A cheap guard for acronyms: an all-consonant or unpronounceable capital token that the tagger left PLAIN goes to the
  LETTERS reader. Measure on `validation` first.

### 2.5 Span extent

- Shorter than gold: `5th of last month` (only `5th`), `மு.ப 10.30` (the AM word left out), `Lt. Col.` (only `Lt.`),
  all lost. `Section 498A`, `seat 23C`, `Class XII` have the head word left out: 13 CARDINAL cases (5 lost) and
  5 ID cases (3 lost).
- Longer than gold is harmless: `3,983 rupaye`, `7-8 mahine`, `12/11 3:30 pm` as one span. All 19 fact cases but one
  are read right. Several are the gold being too short.
- `10:25AM बजे` is split into two DATETIME runs in all 10 cases because the language changes; all are read right.

**Next step:** the "head word + number" cases (`Section 80C`, `Class XII`, `seat 23C`) are again a convention question
(the prompt says the introducing word is not part of the ID). Decide it with 1.1.

### 2.6 Names

Real misses on test are 6 of 233: `Vandana,` twice, `Sunaina,`, `Qurban`, `ஆக்னஸ்?`, `"Attack"`. The pattern is a name
with no title, directly before a comma, often in a reply written in capitals. Confidence was 0.67 to 0.98; 2 are lost
in text. Small on test; see 1.1 for the hand-written set.

### 2.7 Confidence

Per word, with a type error defined against the gold (622 of 11,797 words):

| Confidence below | Words flagged | Type errors caught | Flagged words that are errors |
|---|---|---|---|
| 0.7 | 2.2 % | 17.2 % | 42.1 % |
| 0.9 | 5.0 % | 31.2 % | 33.0 % |
| 0.99 | 11.1 % | 61.9 % | 29.3 % |

- Errors with confidence 0.95 or more: RANGE 154 of 221 tokens, ABBREVIATION 95 of 140, CARDINAL 32 of 50,
  ID 40 of 74. These are the convention classes of 1.1: the model is sure because it was taught so.
- The genuinely uncertain errors (2.3) are the ones with low confidence.

**Next step:** recompute the fallback thresholds after the conventions are aligned; today's errors are mostly not the
kind a threshold separates.

## 3. Where better tagging would recover text

| Set | Group | n | Right with gold tags | Right with tagger tags | Lost by the tags | Gained by the tags |
|---|---|---|---|---|---|---|
| test | facts | 865 | 96.6 % | 94.9 % | 17 | 2 |
| test | names | 261 | 92.0 % | 91.6 % | 2 | 1 |
| test | others | 755 | 65.8 % | 64.0 % | 36 | 22 |
| hand-written | facts | 292 | 88.0 % | 82.9 % | 24 | not computed |

The 17 test facts: RANGE 10, MONEY 2, DATETIME 2, ID 2, PHONE 1.

| Fix | Facts it could recover on test | Section |
|---|---|---|
| Word-joined ranges as one span | up to 10 | 2.1 |
| Bare numbers typed from context | 5 | 2.3 |
| ID extent | 2 | 2.4 |
| Reading language (others, not scored as facts) | 10 other spans | 2.2 |
| Untagged acronyms | 6 other spans | 2.4 |

What tagging cannot fix: 19 facts are wrong with exact tags (11 MONEY, 4 DATETIME: the readers), and the others
classes are lost mostly in the readers (MEASURE 32 of 72 exact spans, ORDINAL 35 of 82, FRACTION 21 of 50).

The rules-only control reads 8 of the tagger pipeline's 44 wrong facts correctly, and the tagger pipeline reads 35 of
the control's 71. A vote between the two is worth at most 0.9 points on test, so it is not worth building.

## 4. Suggested order of work

1. **Align the conventions** (1.1): one decision per row in `docs/tags.md`, then `tag_ok`, the `names` rule in
   `clean.py`, and the split rows in the report. Half a day, no GPU, and every later number becomes readable.
2. **Run the tagger on `validation`** and bring the `v10_hw` labels back from the cluster (1.2, 1.4). Needed before any fix.
3. **Relabel word-joined ranges in `gemma_v1` by rule and retrain V2** (2.1). Largest fact gain on test.
4. **Synthetic rows for bare numbers and out-of-domain codes** (2.3, 2.4), aimed at the hand-written losses.
5. **Reading language by rule vs learned** (2.2), as an ablation; it targets the naturalness points.
6. **Gold language cleanup and the long-reply check** (1.3, 1.4).

Not recommended now: changing the pooling or the head (the errors are in the labels and the data), or relying on
confidence thresholds to catch tagger errors (2.7).
