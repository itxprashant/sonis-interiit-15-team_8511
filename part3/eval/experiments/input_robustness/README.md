# input_robustness: the input sanitizer and robustness study (§1.1 of the directions doc)

Section 1.1 of `reports/Part 3 improvement and novelty directions.md` (outer repo). Branch
`research/part3-input-robustness` (base `4d8c8d5`, part-3 `main` after the v5 merge and the prosody study). Own ledger
`outputs/input_robustness/campaign.json` (budget 10 h of the cluster walltime, set by the user on 27 Nov 2026), own cluster
folder `workdir/member_a/member_c_part3_robustness/`.

**Question.** Other teams' replies (the evaluation's input) arrive in whatever format their writer produced: markdown
bold, bullets, line breaks, emoji, curly quotes, native or full-width digits, zero-width characters, capitals. None of
these change what a person says when reading the reply, but each can change what our frontend says. How much does each
change our spoken output, and does one deterministic sanitizer before the frontend undo it without costing anything on
clean replies?

**Rules kept throughout.** Rules are written here before the run they judge. The eval `test` split, the 57 name
recordings and the 50 listening-test replies are not used. The baseline (Sarvam-M per Appendix C) never gets the
sanitizer: Appendix C feeds the reply unchanged. Nothing becomes a default here; the sanitizer is an opt-in with its
ablation until the team decides.

**Status (30 Nov).** The sanitizer has been on by default since 29 Nov (`SANITIZE=0` / `RIME_SANITIZE=0` turn it off; see "The sanitizer on by default" below), so "opt-in" above is the rule the study ran under. The frontends and tagger named in the older sections (`regex`, `plan`, the v5 tagger `e2_v5_plus_v1`, `Frontend.safe_speak`) were removed on 29 Nov (`docs/archive/README.md`); a rerun uses `job.py text --tagger <ckpt> --systems spans,rules`. The `--systems` default of `job.py` still names `regex,plan,rules`.

## Pieces

- `frontend/common/sanitize.py`: `sanitize(text, trace=None, skip=())`, rules in order `nfc html newlines invisible
  spaces digits quotes markdown emoji breaks repeats punct_space case` (`RULES`; `repeats` came with v3). 0.18 ms a reply on a laptop CPU.
- `perturb.py`: 20 meaning-preserving perturbations (`PERTURBATIONS`; the 17 of T1 to T2 are `ORIGINAL_17`, the three added in v3 are `repeat_punct`, `ellipsis`, `pipe_danda`). The first 11 are the 24 Nov fuzz's list (`bold_facts allcaps
  zero_width fullwidth_digits native_digits no_space_punct bullets smart_quotes nbsp crlf emoji`); added: `newlines`,
  `caps_run` (one sentence in capitals), `backticks` (codes in inline code), `en_dash` (ranges), `nfd` (decomposed
  Unicode), `chatbot` (facts in bold + one bulleted line per sentence + an emoji).
- `fuzz.py`: sets, items (holy-bench format), the local rules-only run, the scorer.
- `job.py`: the cluster run through the trained tagger (v5 `e2_v5_plus_v1`), IndicXlit + MuRIL transliteration, and the
  frontends `regex` (the default), `plan` (P1 planner) and `rules` (the rules-only control).

Sets (no `test` rows): `fuzz` = the 100 hand-written replies + 150 + 150 validation replies (seeded); the sanitizer
was developed against their perturbed rules-only outputs. `holdout` = 150 + 150 *other* validation replies, never read
while the sanitizer was written. `dev` = all 1,187 validation replies, clean only.

Measures (`fuzz.py` doc): `same words` (punctuation and case ignored) against the same arm's clean output (does the
format change still matter?) and against the clean reply's unsanitized output (`san = orig`); facts read right by the
Appendix B list that are lost; values lost (`fact_said`: the number itself is gone, not only its wording); residue
(format characters left in the text for the TTS).

## Development on the rules-only path (local, identity transliteration; `fuzz` set, 27 Nov)

Before the sanitizer (arm `raw`), out of 400 replies: markdown bold changes the spoken words of 93% of replies and loses
329 facts (157 values: `**₹2,500**` -> "दो पाँच सौ"); zero-width characters 97% (108 facts); native digits 58% (141);
full-width digits 53% (85); inline code 62% (114); all capitals 97%; en dashes 37% (14). NBSP, CRLF and bullets
change nothing on this path; emoji change no word but all 400 outputs carry the emoji to the TTS.

Five development rounds (`outputs/input_robustness/fuzz_v1..v6`): the first sanitizer lowered parts of IDs written in
capitals (`KL 37 RA 2431` -> `ra`; `REG-66919960`), split Tamil dotted abbreviations (`மு.ப.`), and missed glued list
commas (`6E-2134,12 Nov`), sentence dots after Tamil vowel signs and decomposed Tamil vowels (NFD `கோடி` breaks the
scale word); the perturbation code itself bolded a name inside an e-mail and split sentences after `Rs.`. Each was
fixed; round 6 treats an unknown capitalised word inside a Tamil- or Hindi-script reply as an acronym. Round 6:

| | same words, raw | same words, sanitized | facts lost raw -> san | values lost raw -> san |
|---|---|---|---|---|
| all 17 pooled (5,107 rows) | 48.2% | **93.7%** | 1,218 -> 24 | 641 -> 6 |
| every non-case perturbation except `no_space_punct` | 2.8-100% | 99.5-100% | -> 0 | -> 0 |
| `allcaps` / `caps_run` | 2.6 / 4.5% | 70.6 / 66.2% | 32 -> 8 / 17 -> 8 | 0 -> 2 / 0 -> 2 |
| `no_space_punct` | 56.2% | 78.9% | 48 -> 8 | 24 -> 2 |
| clean replies (sanitized vs not) | | 96.0% | 0 lost, 1 gained | 0 |

The 16 clean replies the sanitizer changes are the validation set's own all-capitals replies (`AAPKA PNR ... HAI`),
which the rules path otherwise spells letter by letter; none loses a fact. What is left is case: restoring the case of
a reply written in capitals is a word-by-word decision (acronym, name, word) that rules make with tables.

## Run T1: the trained path on the cluster (rules written before the run)

`job.py text --sets fuzz,holdout,dev --systems regex,plan,rules`. Judged on `holdout` for `regex@e2e` (the default
frontend over the v5 tagger):

- **T1-a** (invariance): pooled over the 17 perturbations, >= 95% of perturbed sanitized rows say the same words as
  the same arm's clean output. Also reported: the first eleven alone, and against the unsanitized clean output.
- **T1-b** (values): 0 values lost on MONEY, ID, PHONE, CARDINAL, DATETIME and the other number classes over all
  perturbed sanitized rows (against the same arm's clean output).
- **T1-c** (clean cost): on `dev` (1,187 clean validation replies), the Appendix B text fact score with the sanitizer
  is no more than 1.0 point below the score without it, and no reply loses a value.

Expectation written before the run: on the rules path T1-a would fail narrowly (93.7%) on case and glued punctuation;
the cased MuRIL tagger may handle capitals differently from the rule labeller, so the case rows can move either way.

### T1 result (27 Nov, jobs 204798 / 204799, snapshot `5eac351`; read after the rules above)

`regex@e2e` on `holdout` (3,803 perturbed replies; `plan@e2e` gives the same table):

| | same words raw | same words san | facts lost raw -> san | values lost raw -> san |
|---|---|---|---|---|
| all 17 pooled | 52.6% | **93.8%** | 801 -> 19 | 378 -> **9** |
| the first eleven | 52.8% | 93.9% | 474 -> 13 | 236 -> 5 |
| without `allcaps`, `caps_run`, `no_space_punct` | 52.8% | 99.4% | 755 -> 6 | 359 -> 4 |
| `allcaps` / `caps_run` / `no_space_punct` | 59.9 / 68.3 / 27.4% | 71.5 / 79.1 / 71.1% | 6->3 / 5->3 / 35->7 | 1->2 / 2->2 / 16->1 |

- **T1-a fails** (93.8% < 95%), **T1-b fails** (9 values lost), **T1-c passes**: on all 1,187 clean validation replies
  the text fact score is 95.44 with and without the sanitizer, 0 facts and 0 values lost; the 15 replies whose words
  change are the set's own all-capitals replies, each read better (`SIR, आपका BILL PENDING` -> `Sir, आपका bill
  pending`). `rules@e2e` (control): pooled 93.0%, values 439 -> 9; dev 91.08 -> 91.13.
- The trained tagger is more robust to capitals than the rule labeller (unsanitized `allcaps`: 59.9% vs 1.8%) and less
  to full-width digits (35.4% vs 52.0%); every other format change breaks both.
- The 9 values lost, by cause: bold around a USSD code (`***123#**` -> the code's first star went with the bold: 4,
  `bold_facts` and `chatbot` in two replies); `SEP 1` in capitals spelled as letters (2); a date read as "5 by 11" after a
  capitalised neighbour (`AREA-ல 05/11`: the tagger's reading of a date depends on the case of the word before it; 2);
  the sanitizer's own list-comma rule splitting `₹4,200,10` (1).

## Sanitizer v2 (development on `fuzz`, after T1)

Fixes, each from a T1 or `fuzz` failure: bold may open on a USSD star; the list-comma rule keeps the longest number
prefix (`4,200, 10`); a capitalised month abbreviation beside a number is a month (`Sep 1`); the parts of a hyphenated
word are cased separately (`AREA-ல`); a two-word run of capitalised plain words (`POWER CUT`) and one capitalised plain
word of four or more letters are lowered; nested `__**x**__` and `***x***`; code fences; control characters; a lone
`**` / `#` token. Rules-only `fuzz`: pooled 93.7% -> 95.2%.

## Run T2: sanitizer v2 on fresh replies (rules written before the run)

`job.py text --sets holdout2,dev,fuzz --systems regex,rules`; `holdout2` = 150 + 150 validation replies outside `fuzz`
and `holdout`. Judged for `regex@e2e`:

- **T2-a**: pooled over the 17 perturbations on `holdout2`, >= 95% same words (same arm's clean output).
- **T2-b**: 0 values lost over all perturbed sanitized `holdout2` rows; reported apart for the three case and spacing
  perturbations and the other fourteen.
- **T2-c**: on `dev`, text fact score with the sanitizer >= without - 1.0, and 0 values lost.

## Run A1: format debris at the voice (rules written before the audio)

`inputs/a1_table.jsonl` (`audio.py table`, from T1's `holdout` `regex@e2e` outputs, the first 100 replies per pair by
id): 1,335 clips, Part 2 speaker's `pvc_mix` prompt per language, seed per reply and voice shared by its arms. Arms:
`clean` (sanitized clean reply), `emoji_raw` / `bullets_raw` (same words as `clean`, plus emoji or list marks: residue
only), `chatbot_raw` / `chatbot_san`, `bold_raw`, `zw_raw` (zero-width characters inside words). Measure: facts heard
(the bench's heard verdict on Indic-Transcribe core, native mode), paired per reply against `clean`, bootstrap 95% CI.
Already visible in the text: on the v5 path `**` around a number is read as masked digits ("X X six three eight ...").

- **A1-a** (residue alone): if `emoji_raw` or `bullets_raw` hears fewer facts than `clean` with the CI's upper end below
  0, the residue harms at the voice and an output-side guard (the sanitizer's `invisible` + `emoji` + `markdown` rules on
  the frontend's output before TTS) is needed; otherwise residue is reported as harmless for this voice.
- **A1-b** (end to end): `chatbot_san` - `chatbot_raw` facts heard, with its CI; the sanitizer's worth after the voice.
- Also reported: failed clips, clip length against `clean` (a voice that reads or hums an emoji is longer).

## Run B1: the baseline under the same format changes (descriptive; written before the run)

Appendix C feeds the baseline the reply unchanged, so formatted replies reach Sarvam-M as they are. `job.py baseline`:
Sarvam-M with `eval/runner/appendix_c.txt` on every `holdout` reply, clean and under each of the 17 perturbations
(raw only), greedy, thinking off, max 1,024 new tokens. Scored like our system: the Appendix B text fact score per
perturbation, and facts / values lost against the baseline's own clean output. Output = the completion after
`</think>`, byte for byte (audit A4); the `clean_reply` version is scored as well, for comparison with older runs. No
pass/fail: the question is whether an LLM reader is robust to format where our rule readers are not, i.e. whether the
sanitizer closes a gap the baseline does not have.

### T2 result (27 Nov, job 204816, snapshot `8227e2f`; read after the rules above)

`regex@e2e` on `holdout2` (3,781 perturbed replies):

| | same words raw | same words san | facts lost raw -> san | values lost raw -> san |
|---|---|---|---|---|
| all 17 pooled | 52.4% | **96.0%** | 784 -> 12 | 371 -> **2** |
| the fourteen format changes (all but the three below) | 52.8% | **99.8%** | 746 -> **0** | 360 -> **0** |
| `allcaps`, `caps_run`, `no_space_punct` | 51.1% | 82.7% | 38 -> 12 | 11 -> 2 |

Text fact score (clean 95.41): `chatbot` 54.49 -> 95.41, `bold_facts` 54.49 -> 95.41, `allcaps` 94.59 -> 95.19,
`no_space_punct` 90.87 -> 95.00.

- **T2-a passes** (96.0%). **T2-b fails** (2 values lost): `CHQ No. 000123 ... micr 400002003` in capitals: the
  sanitizer cannot know `CHQ` was written `chq` (an expandable short form), keeps it as an acronym, and the tagger then
  reads the MICR number nine words later as an amount ("चालीस करोड़ दो हज़ार तीन रुपये"): case lost upstream changes a
  distant reading, which no canonicalisation can restore; and `இருக்கு.7915 7684 8262` (a Tamil word glued by a dot to
  an Aadhaar number) was not split (the dot rule before a digit was Latin-only). **T2-c passes**: `dev` 95.44 -> 95.44,
  0 facts lost; 23 replies change words (the all-capitals ones).
- The other 10 facts lost (not values) are of the same two kinds: the case of a word in an ID (`UP 43 AR 4440` from
  `Up 43 AR`: the original's own mixed case), `3RD June`, `og` in `21 BH 0589 og`; glued `?Haan,7357368070@ybl`,
  `min.₹500`, `9 pm.We`.

## Run A2: the sanitizer's cost after the voice, and malformed inputs at the voice (written before the run)

`inputs/a2_table.jsonl`: (1) the 65 `dev` replies whose `regex@e2e` output text changes under the sanitizer (T2's
`dev`), unsanitized and sanitized (130 clips); the PS-style criterion of the directions doc, "the dev heard score drops
by no more than 1 point", can only move on these replies. (2) The 59 malformed inputs of `malformed.py` (rules-only
outputs, raw and sanitized; 118 clips): does every text the frontend can emit become a playable clip?

- **A2-a**: over the 65 replies, facts heard with the sanitizer >= without - 1.0 point (all other dev replies have
  identical text, so this bounds the whole dev heard score).
- **A2-b**: every sanitized malformed case whose input has a letter or a digit gives a finite, non-silent clip; cases
  with nothing speakable (empty, emoji only, marks only) are listed with what the generator does with an empty text
  (the output validator of §1.2 must catch them).

## Run S1: writer models format the replies (27 Nov, job 204807, snapshot `6688a64` = sanitizer v1; descriptive)

`stress.py`: Qwen3-4B-Instruct-2507, Gemma-4-E4B-it and Sarvam-M reformat each `holdout` reply under two prompts (`md`:
a chat window's markdown; `notify`: a mobile notification, emphasis by capitals), greedy; a rewrite is kept only if its
word skeleton equals the original's. No pass/fail rule was written for this run before it; it is reported as a
description. Kept: Qwen 264 / 70 of 300 (md / notify), Gemma 154 / 66, Sarvam-M 18 / 11 (Sarvam-M rewrites words;
Gemma adds headers such as `**Update:**`, which the filter drops). What they write: emoji as bullets (✅ 📌 🔹 ➡️), `  \n`
hard breaks, `*   ` bullets, `**63839-51372**`, capitalised phrases (`PROCESS HO GAYA HAI`).

`regex@e2e`, the 574 kept rewrites against the clean reply's output:

| writer, prompt | n | same words raw -> san | text fact score raw -> san (clean 96.26) | values lost raw -> san |
|---|---|---|---|---|
| Qwen md | 255 | 48.2 -> 97.6% | 90.48 -> 96.10 | 10 -> 0 |
| Qwen notify | 70 | 42.9 -> 80.0% | 91.67 -> 97.50 | 1 -> 0 |
| Gemma md | 154 | 72.1 -> 97.4% | 92.58 -> 97.27 | 4 -> 0 |
| Gemma notify | 66 | 3.0 -> 92.4% | 57.55 -> 98.11 | 20 -> 0 |
| Sarvam-M md / notify | 18 / 11 | 5.6 / 18.2 -> 88.9 / 100% | 63.33 / 68.42 -> 100 / 100 | 10 -> 0 |
| **all** | 574 | 46.9 -> **94.6%** | | 45 -> **0** (facts 107 -> 1) |

The writer models' own formatting loses facts the same way the hand-made perturbations do, and the sanitizer (v1,
written before these texts existed) undoes it with no value lost. What is left is capitals (`notify`).

## Sanitizer v3 (after T2 and S1) and run T3 (rules written before the run)

v3 adds: an Indic word glued to a number by a dot is split (`இருக்கு.7915`, T2's value); a `repeats` rule (`!!!` ->
`!`, `??` -> `?`, an ellipsis -> a comma inside a sentence and a full stop at its end, a typed ` | ` between Devanagari
words -> `।`), with three perturbations added after T2 and pooled apart from the original 17: `repeat_punct`,
`ellipsis` (sentence-final stops), `pipe_danda`. (`ellipsis` first also replaced abbreviation dots, `Max.` -> `Max...`;
fixed in the perturbation before any trained-path run.)

`job.py text --sets holdout3,dev --systems regex,rules` and `job.py stress --gen-from <S1>` (S1's rewrites,
re-sanitized with v3). `holdout3` = the next 150 hi-en + 123 ta-en validation replies (outside every earlier sample).
Judged for `regex@e2e`:

- **T3-a**: pooled over all 20 perturbations on `holdout3`, >= 95% same words (same arm's clean output).
- **T3-b**: 0 values lost over the 17 perturbations other than `allcaps`, `caps_run`, `no_space_punct` (T2 showed that
  case lost upstream can move a distant reading; this group is the sanitizer's claim). The three are reported apart.
- **T3-c**: `dev` text fact score with the sanitizer >= without - 1.0, 0 values lost.
- **T3-d**: S1's 574 kept rewrites, re-sanitized with v3: 0 values lost.

### B1 result (27 Nov, job 204824; read after the rules above)

Text fact score on the same `holdout` replies (each row: the subset the perturbation applies to; "clean" = the same
subset unperturbed). Ours = `regex@e2e` from T1 (v5 tagger), sanitizer v1:

| perturbation | n | Sarvam-M (Appendix C) clean -> perturbed | ours clean -> perturbed, raw | ours, sanitized |
|---|---|---|---|---|
| `chatbot` | 300 | 62.2 -> 65.0 | 96.3 -> **54.6** | 95.7 |
| `bold_facts` | 300 | 62.2 -> 61.7 | 96.3 -> 55.5 | 95.7 |
| `backticks` | 173 | 66.1 -> 64.9 | 97.3 -> 68.5 | 97.3 |
| `native_digits` | 294 | 62.6 -> 60.3 | 96.6 -> 74.6 | 96.6 |
| `fullwidth_digits` | 294 | 62.6 -> 62.0 | 96.6 -> 81.8 | 96.6 |
| `no_space_punct` | 270 | 62.4 -> 61.6 | 96.2 -> 88.8 | 94.7 |
| `zero_width` | 298 | 62.5 -> 59.7 | 96.2 -> 93.2 | 96.2 |
| `allcaps` / `caps_run` | 284 / 278 | 62.8 -> 58.8 / 63.4 -> 59.3 | 96.6 -> 95.4 / 96.9 -> 95.9 | 96.0 / 96.3 |
| `emoji`, `bullets`, `newlines`, `en_dash`, `nfd` | | within -2.4 .. +2.1 | within -0.7 .. +1.0 | = clean |

- The LLM baseline reads formatted replies about as well as clean ones (an LLM reads markdown, emoji and native digits),
  but reply by reply it churns: over the 14 perturbations 398 facts lost and 334 gained against its own clean output
  (29% of its outputs say the same words as its clean output; ours, sanitized: 94-100%).
- Unsanitized, our rule readers fall *below* the baseline under chat formatting (54.6 vs 65.0); sanitized, ours is
  30-40 points above it under every format. The sanitizer is what makes a rule-reader system as format-robust as an LLM
  reader while keeping its accuracy.
- `clean_reply` (the old runner's cleaning) changes the baseline's score by at most 0.4 here.

### T3 result (27 Nov, jobs 204829 / 204830, snapshot of the T3 rules; read after the rules above)

`regex@e2e` on `holdout3` (3,974 perturbed replies, 20 perturbations):

| | same words raw | same words san | facts lost raw -> san | values lost raw -> san |
|---|---|---|---|---|
| all 20 pooled | 57.7% | **95.2%** | 641 -> 11 | 337 -> 4 |
| the 17 other than case and glued punctuation | 59.3% | **99.3%** | 609 -> **0** | 322 -> **0** |
| `allcaps`, `caps_run`, `no_space_punct` | 50.7% | 78.1% | 32 -> 11 | 15 -> 4 |

- **T3-a passes** (95.2%), **T3-b passes** (0 values over the 17), **T3-c passes** (`dev` 95.44 -> 95.44, 0 lost),
  **T3-d passes** (S1's 574 rewrites re-sanitized with v3: 0 values lost, 1 fact; same words 94.6 -> 96.0%).
- Left, all in the three: a full stop or comma glued before a currency sign or a number (`I see.₹25,000`,
  `(वास्तविक),2495.84`, `kijiye.₹2.5 lakh`: the 4 values), a URL in capitals (`BIT.LY/3XYZ9` split as a sentence end),
  an address glued to the next word (`support@sbibank.co.in,complaint`), `3AM` and `AY 2026-27` in capitals.

## Sanitizer v4 (after T3) and run T4 on dev-R's hold split (rules written before the run)

v4 adds: in a shouted run, a short form the renderer expands is lowered so it expands (`CHQ` -> `chq` -> "cheque",
`TXN`, `AMT`, `QTY`; T2's MICR value); a full stop or comma glued before a currency sign and a number is split
(`I see.₹25,000`), a comma between a word or `)` and a digit gets its space (`(वास्तविक),2495.84`, `Mumbai,400001`); a
token with a domain and a path is a URL (`BIT.LY/3XYZ9` is not split); an address glued by a comma to the next word is
split (`support@x.co.in,complaint`). Rules-only `fuzz`: 95.8 -> 95.9%.

The validation split has no unused replies left. T4 uses dev-R's `hold` split (`eval/data/devr`, 389 Gemma-written
hard replies, 186 hi-en + 203 ta-en, with the same gold fact format): never used in this study, written by a different
process from the eval set (dense in facts and traps), so it also tests transfer. `job.py text --sets devr_hold,dev
--systems regex,rules`; `job.py stress --gen-from <S1>` again (v4). Judged for `regex@e2e`, rules as T3:

- **T4-a**: pooled over the 20 perturbations on `devr_hold`, >= 95% same words.
- **T4-b**: 0 values lost over the 17 perturbations other than `allcaps`, `caps_run`, `no_space_punct`.
- **T4-c**: `dev` text fact score with the sanitizer >= without - 1.0, 0 values lost.
- **T4-d**: S1's rewrites re-sanitized with v4: 0 values lost.

### A2 result (27 Nov, job 204825; read after the rules above)

- **A2-a passes** by its rule (pooled facts heard): over the 65 `dev` replies whose text the sanitizer changes, 81.0%
  heard unsanitized, 82.8% sanitized. Weighted per reply the paired difference is -1.5 points [-9.2, +5.6] (65
  replies; the two texts differ, so the voice samples differently): no measurable effect either way. The other 1,122
  `dev` replies have identical text, so the whole-dev heard score moves by less than 0.1 point.
- **A2-b fails**: two sanitized malformed inputs with a letter give **no audio at all**: `OK` (the frontend's `O K`) and
  `Rs.` come back from OmniVoice as an empty waveform (`empty or non-finite`), with the Part 2 speaker's prompt. A reply
  of one short word would leave the item without an output (every Part 3 measure 0). Texts with nothing speakable (empty,
  emoji only, `₹`, combining marks) give a 0.24 s clip; a lone `?` is heard as "हाँ" (the voice invents a word), and
  `ji` too. `Frontend.safe_speak` already routes inputs with nothing speakable to `empty` (no TTS call); the short-word
  failure is the voice's and needs a guard in the generator.

## Run A3: short texts at the voice (rules written before the run)

`inputs/a3_table.jsonl`: 26 short texts a frontend can emit for one-word replies (Hindi side: `O K`, `OK`, `Ok.`,
`Rs.`, `ji`, `जी`, `हाँ`, `हाँ जी`, `Yes`, `No`, `Thanks`, `one`, `एक`, `P N R`, `Hi`, `Done`, `शुक्रिया`, `ठीक है`;
Tamil side: `O K`, `சரி`, `சரி சார்`, `நன்றி`, `ஒன்று`, `ஆமா`, `Yes`, `Thanks`) x 4 variants x 3 seeds = 312 clips: `plain`;
`stop` (a full stop added); `dur` (`duration=1.2` s passed to the generator); `stop_dur`. Measure: an empty or
non-finite clip (`failed`), and whether the judge's transcript is non-empty.

- **A3-a**: the failure rate of `plain` (how often a short text gets no audio).
- **A3-b**: a variant is adopted as the generator's short-text guard if it has 0 failed clips over all 26 texts x 3
  seeds and its transcripts are non-empty at least as often as `plain`'s.

### T4 result (27 Nov, jobs 204834 / 204835; read after the rules above)

`regex@e2e` on dev-R `hold` (5,830 perturbed replies, 20 perturbations; clean text fact score 85.71: dev-R is hard):

| | same words raw | same words san | facts lost raw -> san | values lost raw -> san |
|---|---|---|---|---|
| all 20 pooled | 58.3% | **95.9%** | 851 -> 16 | 497 -> 3 |
| the 17 other than case and glued punctuation | 60.7% | **99.8%** | 796 -> **0** | 474 -> **0** |
| `allcaps`, `caps_run`, `no_space_punct` | 47.9% | 79.6% | 55 -> 16 | 23 -> 3 |

Text fact score: `chatbot` 53.61 -> 85.71, `bold_facts` 53.92 -> 85.71, `native_digits` 66.00 -> 85.69 (clean 85.71).
**T4-a passes** (95.9%), **T4-b passes** (0 values over 4,707 replies), **T4-c passes** (`dev` 95.44 -> 95.44),
**T4-d passes** (S1 rewrites with v4: 0 values, 1 fact, 96.0% same words). With T3 this is the second fresh set, from a
different writer process, on which the sanitizer undoes every format change except case and glued punctuation
without losing a fact.

### A3 result (27 Nov, job 204836; read after the rules above)

| variant | clips | no audio | transcript non-empty | mean seconds |
|---|---|---|---|---|
| `plain` | 78 | **7** (9%) | 71 | 0.74 |
| `stop` (full stop added) | 78 | 4 | 74 | 0.79 |
| `dur` (1.2 s) | 78 | 12 | 66 | 0.74 |
| `stop_dur` | 78 | 4 | 74 | 0.90 |

- **A3-a**: 9% of short texts get no audio from the Part 2 speaker's prompt (`No`, `ji`, `हाँ`, `one`, `Hi`,
  `ஒன்று`). **A3-b: no variant is adopted** (none reaches 0); a fixed duration makes it worse.
- The voice also says the wrong word for many short texts (seed 0, `plain`): `one` -> "जी सर", `एक` -> "ठीक", `OK` ->
  "हाँ", `Rs.` -> "जी", `Hi` -> "हाँ": with under a second of audio it falls back on conversational fillers.
- A failure is seed-dependent (most texts fail on one seed of three), which A4 tests.

## Run A4: does a reseed fix an empty clip? (rules written before the run)

`inputs/a4_table.jsonl`: the 26 short texts, `plain` and `stop`, 10 seeds each (520 clips). Per text, the empty-clip
rate p. **A4-a**: the guard "on an empty or non-finite clip, generate again with the next seed, up to 2 times" (Part 2's
judge-approved verify-and-fallback already reseeds) is adopted for the frozen generator if, for every text, the
estimated chance that 3 attempts in a row give no audio (p^3 under independence, and the observed runs of 3 empty
seeds in a row) is under 1%; otherwise the generator needs a different last resort for short texts.

### A4 result (27 Nov, job 204868; read after the rule above)

Empty clips over 10 seeds: `plain` 30 / 260 (11.5%), `stop` 13 / 260 (5.0%). Worst texts, `plain`: `one` 4 / 10 (and
three empty seeds in a row), `Hi`, `No`, `Rs.`, `ji`, `एक` 3 / 10 (`एक` three in a row); `stop`: `Rs.` 3 / 10, `ji` and
`one` 2 / 10. **A4-a fails**: even with a full stop, two reseeds leave `Rs.` an estimated 2.7% chance of no audio
(> 1%). A full stop halves the rate and is kept as a free first step; the last rung must be something else.

## Run A5: another prompt as the last rung (rules written before the run)

Part 2's verify-and-fallback ends in zero-shot generation. `inputs/a5_table.jsonl`: the 26 short texts, `stop`, 10
seeds, under the FLEURS reference prompts (`fleurs_hi`, `fleurs_ta`: the benchmark's control voices, a different
speaker and a short, plain prompt). **A5-a**: if the FLEURS prompt gives no empty clip over the 260, "full stop -> two
reseeds -> another prompt" is the generator's short-text guard (the chance that all three Part 2 attempts and the
other prompt fail is then the product, well under 1%); otherwise short replies need a non-TTS last resort.

### A1 result (27 Nov, job 204817; read after the rules above)

200 `holdout` replies, Part 2 speaker, Indic-Transcribe core; facts heard and the paired difference against `clean`:

| arm | facts heard | vs `clean` [95% CI] | clip length vs `clean` |
|---|---|---|---|
| `clean` (sanitized) | 79.9% | | 1.000 |
| `chatbot_san` | 79.6% | -0.5 [-1.5, 0.0] | 1.000 |
| `chatbot_raw` | **49.0%** | **-32.7 [-39.5, -25.6]** | 1.016 |
| `bold_raw` | 49.4% | -33.8 [-40.5, -27.0] | 1.006 |
| `emoji_raw` (residue only) | 75.2% | -4.3 [-9.7, +1.1] | 1.008 |
| `bullets_raw` (residue only) | 74.8% | -5.4 [-11.1, +0.002] | 1.010 |
| `zw_raw` | 78.3% | -0.9 [-6.3, +4.5] | 1.061 |

- **A1-b**: after the voice the sanitizer is worth **+30.6 points of facts heard** on chat-formatted replies (49.0 ->
  79.6, against 79.9 clean): the text-level loss carries through TTS -> ASR unchanged.
- **A1-a: not established.** Residue alone points the same way for emoji and bullets (-4 to -5 points), but neither
  CI's upper end is below 0 (bullets: +0.002). The design has no control for "any change of the text re-samples the
  voice", so the size cannot be read as the residue's. A1b adds that control. No clip failed in any arm.

### A5 result (27 Nov, job 204889; read after the rule above)

Under the FLEURS prompts the 26 short texts (with a full stop, 10 seeds) still give 12 / 260 empty clips (4.6%: `OK`
3 / 10; `O K`, `Ok.`, `जी`, `हाँ जी`, `No`, `one`, `एक`, `Hi`, `शुक्रिया` once) and the same swapped words (`No.` ->
"हाँ", `one.` -> "हम्म", `Rs.` -> "हाँ"). **A5-a fails**: the empty short clip is OmniVoice's own behaviour, not the
Part 2 prompt's; another prompt is not a reliable last rung.

## Run A6: where does the short clip go? (rules written before the run)

`inputs/a6_table.jsonl`: A4's `stop` requests (26 short texts x the same 10 seeds, Part 2 prompt) generated through the
prosody study's `traced_generate`, which returns the package's final waveform and the waveform before its
post-processing (silence trimming), plus the frames the length rule gave. The traced path is the package's own call
order, so the 13 empty clips of A4 `stop` should repeat (a determinism check, reported). Both waveforms go to the judge.
**A6-a**: if, for every empty final clip, the untrimmed waveform is non-silent (`clip_problems` empty) and the judge
hears a non-empty transcript in it, the generator's last rung is "use the untrimmed waveform" (trimmed by our own
`frontend.handoff.audio` silence detector instead); otherwise the empty clip is the model's, and a reply that is a
single short word needs a longer text (a non-TTS decision for the team).

## Run A1b: residue at the voice with a re-sampling control (rules written before the run)

`inputs/a1b_table.jsonl`: 150 + 150 `holdout` replies (T1 outputs), arms `clean` (seed s), `clean_alt` (same text, seed
s + 7), `emoji_raw`, `bullets_raw` (seed s); 1,089 clips. Per reply, d = arm - mean(`clean`, `clean_alt`) in facts
heard; the noise floor is `clean_alt` - `clean`. **A1b-a**: residue harms at the voice if d's 95% CI upper end is below 0
for `emoji_raw` or `bullets_raw`; then an output-side residue guard (`speech_problems` "residue" -> drop the
characters) is required even with the sanitizer on, since the renderer itself can emit marks (`“`, `→`, `—`).

### A6 result (27 Nov, job 205641; read after the rule above)

- Determinism: the traced path reproduces A4 `stop` clip for clip (260 / 260: the same 13 empty clips, every length
  equal).
- **A6-a fails**: every empty final clip has an untrimmed waveform of 0.8-1.1 s (the length rule's 20-28 frames) that is
  near-silence (RMS 0.0013-0.0031, about -54 dBFS); the package's trimming is right to drop it, and the recogniser
  "hears" fillers in it ("हाँ", "ठीक है"). For about one short word in ten the model writes silence into its 0.8 s.
- So the generator can only check (`clip_problems`), add a full stop, reseed (Part 2's two reseeds: worst text ~2.7%
  left), and declare a last resort for a reply of one short word (the team's call; replies in the eval are sentences).

## Run R1: which rules matter, and a simple alternative (rules written before the trained-path run)

The PS asks a contribution to be compared with "a simple alternative". `fuzz build --set ablation:holdout3`: every
`holdout3` reply x 20 perturbations under `raw`, the full sanitizer (`san`), the sanitizer without each one of its 13
rules (`san-<rule>`), and a naive alternative (`naive`: NFKC, every markdown / list mark and emoji removed, spaces
collapsed). 67,952 items, 6,979 distinct texts (each run once). Rules-only path, local (identity transliteration):

| arm | same words (all 20) | same words (17) | facts lost (17) | values lost (17) | values lost (case/space) | fact score perturbed | fact score clean |
|---|---|---|---|---|---|---|---|
| raw | 55.2 | 63.0 | 712 | 400 | 14 | 79.56 | 90.49 |
| **san** | **95.7** | **99.5** | **0** | **0** | 1 | **90.67** | 90.49 |
| naive | 73.4 | 85.5 | 207 | 89 | 14 | 85.36 | **88.94** |
| san-markdown | 80.5 | 80.7 | 493 | 267 | 1 | 83.54 | 90.49 |
| san-digits | 89.0 | 91.1 | 147 | 95 | 1 | 88.43 | 90.49 |
| san-invisible | 89.1 | 91.2 | 60 | 35 | 1 | 89.77 | 90.49 |
| san-quotes | 95.2 | 98.8 | 14 | 5 | 1 | 90.55 | 90.49 |
| san-punct_space | 94.7 | 99.5 | 0 | 0 | 15 | 90.30 | 90.49 |
| san-case | 85.9 | 99.5 | 0 | 0 | 0 | 90.30 | 90.49 |
| the other 7 rules (`nfc html newlines spaces emoji breaks repeats`) | 95.2-95.8 | 99.0-99.5 | 0-1 | 0 | 1 | 90.66-90.67 | 90.49 |

The naive alternative loses facts on clean replies (90.49 -> 88.94): it strips the `*` and `#` of USSD codes and masked
numbers. On the trained path (`job.py text --sets ablation:holdout3 --systems regex`), **R1-a**: the full sanitizer has
fewer values lost (all 20) than every ablated arm and than `naive`, and `naive`'s clean fact score is below `san`'s; the
rules whose removal changes nothing on either path are reported as candidates to drop (each still guards an input the
fuzz has: `nfc` for `nfd`, `emoji` for residue at the voice).

### R1 result (27 Nov, job 205787; sanitizer v4; read after the rule above)

Trained path (`regex@e2e`, v5 tagger), `holdout3` (already read in T3, so this is an ablation, not a confirmation):

| arm | same words (all 20) | same words (17) | facts lost (17) | values lost (17) | values lost (case/space) | fact score perturbed | fact score clean |
|---|---|---|---|---|---|---|---|
| raw | 57.7 | 59.3 | 609 | 322 | 15 | 85.46 | 94.47 |
| **san** | **95.5** | **99.3** | **0** | **0** | **0** | **94.88** | 94.47 |
| naive | 76.8 | 83.1 | 186 | 82 | 15 | 90.26 | **92.92** |
| san-markdown | 79.4 | 79.3 | 434 | 209 | 0 | 88.34 | 94.47 |
| san-digits | 87.3 | 89.1 | 160 | 111 | 0 | 92.51 | 94.47 |
| san-invisible | 89.0 | 91.2 | 14 | 4 | 0 | 94.68 | 94.47 |
| san-punct_space | 92.3 | 99.3 | 0 | 0 | 13 | 94.51 | 94.47 |
| san-case | 93.1 | 99.3 | 0 | 0 | 2 | 94.91 | 94.47 |
| san-emoji | 95.1 | 98.8 | 1 | 0 | 0 | 94.86 | 94.47 |
| `nfc html newlines spaces breaks repeats quotes` removed | 95.1-95.5 | 98.8-99.3 | 0 | 0 | 0 | 94.88-94.89 | 94.47 |

- **R1-a fails as worded**: the full sanitizer beats `naive` (0 vs 97 values lost; clean 94.47 vs 92.92) and every arm
  without `markdown`, `digits`, `invisible`, `punct_space` or `case`, but it only ties the arms without `nfc`, `html`,
  `newlines`, `spaces`, `breaks`, `repeats`, `quotes` or `emoji` on this set's facts. Those eight guard inputs this set
  rarely has (decomposed Unicode lost a fact unsanitized in T1; quotes cost 14 facts on the rules path here; emoji are
  residue at the voice) and cost nothing on clean text, so they stay; the claim is about the five that carry the facts.
- With v4 the case/space group loses no value on `holdout3` (T3's v3: 4), but `holdout3` had been read, so that is
  development evidence only.

## Sanitizer v4.1 (after T4; development on `fuzz`, the hand-written replies)

v4's two-word rule lowered `CTC ₹14.4 LPA` in a Tamil hand-written reply (both are in the English word list), so the
voice got "ctc" as a word where the unsanitized reply gave "C T C" (no gold fact lost; T4-c could not see it). v4.1: a
pair of capitalised words is lowered only if both are known words with a vowel and one of them is a common shouted word
or has four or more letters (`POWER CUT`, `BAD NEWS` yes; `CTC LPA` no); a single shouted word needs four letters either
way. Clean replies the sanitizer changes: hand-written 4 -> 3, eval 114 -> 112. Rules-only `fuzz`: 95.8% (= v4), clean 0
facts lost. Not re-confirmed on a fresh set (none is left); the change only narrows what the `case` rule touches.

### A1b result (27 Nov, job 205652; read after the rule above)

300 `holdout` replies (189 with bullets), Part 2 speaker; d = arm - mean(`clean`, `clean_alt`) in facts heard per reply:

| arm | facts heard | d [95% CI] |
|---|---|---|
| `clean` | 81.3% | |
| `clean_alt` (same text, another seed: the noise floor, `clean_alt` - `clean`) | 80.7% | +0.1 [-4.2, +4.4] |
| `emoji_raw` (same words + emoji) | 75.3% | **-5.1 [-9.2, -1.5]** |
| `bullets_raw` (same words + list marks) | 77.0% | **-5.5 [-9.6, -1.5]** |

**A1b-a passes: format residue harms at the voice.** With every word right, emoji or list marks in the text cost the
Part 2 voice about 5 points of facts heard (clips only 0.8% longer: the voice does not read them out, it says the
words around them less clearly). So the output guard is required even with the sanitizer on: `voice_text` (emoji,
list / markdown marks, zero-width characters, NBSP dropped) now runs on every route of `Frontend.safe_speak`, and the
bench applies it to our systems' texts before TTS under `VOICE_GUARD=1` (never to the baseline's, Appendix C).

### v4.1 check on the trained path (27 Nov, job 206099)

`dev`: 95.44 -> 95.44, 0 facts / 0 values lost, 98.2% of replies say the same words (the rest are its shouted replies).
`fuzz` (development set): pooled 95.4% (20 perturbations), 12 facts / 4 values lost, all under capitals or glued
punctuation; clean 91.52 -> 91.52.

## The sanitizer on by default (29 Nov) and run D1 on the final system (rule written before the run)

On 29 Nov the user turned the sanitizer on by default (`SpanFrontend` / `build_frontend`, bench `SANITIZE`; off with
`RIME_SANITIZE=0` / `SANITIZE=0`). The system had changed since T1-T4: tagger final_v7 (`B_s4` step 30000), P1 planner and
the span renderer (rule book) replaced the regex renderer. D1 checks the switch there (`job.py text --tagger <ckpt>
--systems spans`). Development reads (`dev`, `holdout3`, dev-R `hold`, job 214488) found two gaps, fixed in the sanitizer:
bold around a masked card number (`******8149**`: the span renderer read "eight thousand one hundred forty nine"; 12 of
the 13 non-case facts lost on `holdout3`) and a missing full stop after the last line of a multi-line reply (the v7 tagger
read `bib number 4821` as a quantity). **D1 rule** (on dev-R `tune`, 923 replies this study never read, after the fixes):
over the 17 non-case perturbations 0 values lost; clean text fact score with the sanitizer >= without; `dev` likewise.

### D1 result (29 Nov, jobs 214578 / 214583, snapshot `72897570`; read after the rule above)

Final system (`spans@e2e`: final_v7 `B_s4` step 30000, P1 planner, span renderer), sanitizer with the two fixes:

| set | clean text score raw -> san | non-case changes: replies, facts / values lost raw -> san | case / spacing: same words, values lost raw -> san | chat style raw -> san |
|---|---|---|---|---|
| dev-R `tune` (fresh, 923) | 92.25 -> **92.72** | 11,239: 2,148 / 1,266 -> **0 / 0** | 51.5 -> 80.3%, 104 -> 24 | 46.43 -> **92.72** |
| `holdout3` (read) | 96.46 -> 96.46 | 3,210: 673 / 360 -> 0 / 0 | 49.6 -> 82.3%, 12 -> 0 | 49.34 -> 96.46 |
| dev-R `hold` (read) | 93.55 -> 93.86 | 4,707: 999 / 620 -> 0 / 0 | 49.0 -> 80.7%, 53 -> 10 | 46.70 -> 93.86 |
| `dev` clean (1,187) | 96.09 -> **96.19** | | | |

**D1 passes**: 0 values lost over the 17 non-case changes on fresh replies, and clean text scores at least as well with
the sanitizer (here +0.1 to +0.5 points). The final system's shouted replies and glued punctuation are, as before, the
sanitizer's limit. The wrong cases WC-R1..R4 are fixed on the default path (`wc_check`, job 214442: `**₹1,20,000**` ->
"एक लाख बीस हज़ार रुपये"; unsanitized the span renderer drops "रुपये"); they are deleted from `docs/wrong_cases.md`.

## Run D2: D1 again with the fallback on (end-term, 30 Nov; rule written before the run)

D1's system had no fallback: the parse-only Gemma 4 E4B reader was wired in afterwards (end-term, on by default). D2 runs
D1's four sets (dev-R `tune`, `dev`, dev-R `hold`, `holdout3`) through `spans@e2e` of the `endterm` code twice, fallback on
(the final system) and off (`RIME_FALLBACK=off`, the same code without it), with the same items, tags and transliteration
(`d2.sh`; outputs `$W/holy_out/d2_sanitizer/fb_{on,off}/<set>/`, `report_spans.md` per set).
**D2 rule** (D1's, on the final system): on dev-R `tune`, over the non-case perturbations, 0 values lost with the sanitizer;
clean text fact score with the sanitizer >= without, on `tune` and on `dev`. Reported, no rule: fallback on - off per cell,
and the spans sent to the fallback per set (meta `fallback.spans_sent`), raw and sanitized arms together.

### D2 result (30 Nov, job 221964, snapshot `89f7f7f6`; read after the rule above)

Final system (`spans@e2e`: `B_s4`, P1 planner, span renderer, parse-only E4B fallback), sanitizer as in D1:

| set | clean text score raw -> san | non-case changes: replies, facts / values lost raw -> san | case / spacing: same words, values lost raw -> san | chat style raw -> san |
|---|---|---|---|---|
| dev-R `tune` (fresh, 923) | 92.72 -> **93.19** | 11,239: 1,797 / 1,208 -> **0 / 0** | 51.6 -> 80.3%, 103 -> 23 | 55.85 -> **93.19** |
| `holdout3` (read) | 96.46 -> 96.46 | 3,210: 528 / 352 -> 0 / 0 | 49.7 -> 82.1%, 12 -> 0 | 61.95 -> 96.46 |
| dev-R `hold` (read) | 94.01 -> 94.32 | 4,707: 865 / 589 -> 0 / 0 | 49.2 -> 80.6%, 53 -> 10 | 56.07 -> 94.32 |
| `dev` clean (1,187) | 96.54 -> **96.64** | | | |

**D2 passes**: 0 values lost over the non-case changes on `tune`, and the sanitizer raises the clean text score on `tune`
(+0.47) and `dev` (+0.10). The same code with the fallback off:

| set | clean raw -> san | non-case: facts / values lost raw -> san | case / spacing: values lost raw -> san | chat style raw -> san |
|---|---|---|---|---|
| dev-R `tune` | 92.72 -> 93.19 | 2,161 / 1,261 -> 0 / 0 | 104 -> 24 | 46.43 -> 93.19 |
| `holdout3` | 96.46 -> 96.46 | 673 / 357 -> 0 / 0 | 13 -> 0 | 49.34 -> 96.46 |
| dev-R `hold` | 93.86 -> 94.16 | 1,001 / 616 -> 0 / 0 | 53 -> 10 | 46.70 -> 94.16 |
| `dev` | 96.39 -> 96.49 | | | |

Fallback on - off, text fact score per cell (perturbation x arm), reported without a rule:

- On clean text +0.00 on `tune` and `holdout3`, +0.15 on dev-R `hold` and `dev`, sanitized or not.
- Its gains are on unsanitized formatted text: bold facts +9.6 / +13.1 / +10.1 (`tune` / `holdout3` / `hold`), chatbot
  framing +9.4 / +12.6 / +9.4, full-width digits +6.2 / +7.5 / +4.6. With the sanitizer on, no cell moves more than +0.5.
- One loss: native digits, unsanitized, -0.66 on `holdout3` and -0.46 on `hold` (0.00 on `tune`). No sanitized cell is
  below 0.
- Spans sent to the reader (raw and sanitized arms together): `tune` 3,752 (3,091 read, 200 ms a span), `holdout3` 847
  (747, 347 ms), dev-R `hold` 1,667 (1,477, 80 ms), `dev` 82 (68, 78 ms); warm-up 170 to 184 s per job.

So the sanitizer does most of what the fallback would do on formatted text; on the default path (both on) the fallback
adds +0.0 to +0.16 to the clean text score. D2's fallback-off arm is not D1's system: the rule book changed in between
(`3ada63ae` hard_v1 readings, `2000c7a7` codes in the reply's language), which moves `tune` clean raw 92.25 -> 92.72.
