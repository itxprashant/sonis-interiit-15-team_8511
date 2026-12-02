# Questionnaire -> rulebook: what the answers add to the declared rules (28 Nov 2026)

Branch `member_c-questionnaire-rulebook` = `refactor/regex-rulebook` (`9093977`, the rulebook) + `member_c-questionnaire`
(the questionnaire study, `eval/experiments/questionnaire/README.md`). Step 1 of `docs/archive/plans/regex_rulebook_next.md`
("connect the questionnaire bank") is what this note tests: where the answers land in the rulebook, and whether they
improve it. CPU only; the rulebook's own parity tool (`frontend/experiments/rulebook_parity/`) is the regression check.

## R2: written cues from answers

The questionnaire compiler learns word tables (the words people write around a number) from answered corpus forms.
`eval/experiments/questionnaire/rulebook_cues.py` gives each learned word a role from its position (after the hour: a clock
word; after the amount: a currency or scale word; before it: a currency head) and checks whether a hand cue fragment of
that key already covers it. Learned words the hand cues lacked, checked against the corpus through the full render
path (`render.render` on the span with gold-style labels):

| Pair | Form | Before | After |
|---|---|---|---|
| hi-en | `7 bajhe` (115 train spans), `4 baj` (17) | सात bajhe | सात बजे |
| hi-en | `200 rupya` (102), `rupe`, `rupess`, `rupey`, `rupayes`, `rupayees`, `rupayee`, `roopaye` (70) | दो सौ रुपये rupya (the currency said twice) | दो सौ रुपये |
| ta-en | `200 rupa`, `7000 rps` (22) | இருநூறு ரூபாய் rupa | இருநூறு ரூபாய் |

Tamil endings after times (`1:00-க்கு`, 1,835 spans; `-க்குள்ள`, 729) looked unparsed by `parse_fact` but the full
render path already reads them (ஒரு மணிக்கு): no change needed.

**Adding the words to the cue lists alone did not fix them.** The parse rules that need these words did not read the cues:
`time.clock` (`common/DATETIME.star`) and `amount.rupees` (`common/MONEY.star`) hard-coded their own alternations
(`baje|bje|o'?clock|...`, `rupees?|rupaye|rs\.?|₹`). Changes, all in the rulebook:

1. `hi/DATETIME.star` clock_word + `bajhe`, `baj`; clock_mark + `bajhe`. `hi/MONEY.star` currency_tail + the 8 misspellings.
   `ta/MONEY.star` currency_tail + `rupa`, `rps`. Each marked as found by the questionnaire.
2. `amount.rupees` reads `<<cue:currency_head>>` / `<<cue:currency_tail>>`; `time.clock` reads
   `<<cue:clock_word:latin>>` / `<<cue:clock_mark:latin>>`.
3. A macro option `<<cue:KEY:latin>>` (`rulebook/helpers.py`): only the Latin-script entries. Without it, the native clock
   words (மணிக்குள்ள) entered the romanised clock rule and one Tamil reply said its clock word twice (`nine o'clock
   மணிக்குள்ள`); native words reach parsing through `on="native"`.

**Result.** Parity dump (34,314 renders, 5,023 specs, 3,472 surfaces, default flags) against the unpatched rulebook: 0
readings and 0 misc changes; 1 parse changes (`8 bajhe` now parses); 31 renders change, all in two replies, both fixed
(`hinglish_top:92484008c7b1` आठ bajhe -> आठ बजे; `tanglish:0950963c3978` इருபது முப்பது rupe -> ... ரூபாய்), the
gold-label render of each included. Rulebook tests 138 pass. Train-corpus spans parsed: hi-en money 95.19 -> 95.98% (+166),
hi-en time 49.19 -> 49.96% (+122; the denominator includes dates), ta-en money 91.78 -> 91.94% (+24), ta-en time unchanged.

**What the rulebook still misses** (train corpus, `parse_fact`, clock-like time forms only; the next questions to ask):
hi-en money `rupes` (90), `ruppes` (31), `rupye` (22), रूपये / रूपए with ू (31), अरब डॉलर (29), लाख करोड़ (15),
प्रति माह (11); hi-en time `7: 30 baje` (space after the colon, 71), `bajey` (23), `5 30 pm` (8); ta-en money glued
scales such as `2laks` (~134), ரூபாய்க்கு / கோடிக்கு (32), the spelling இலட்சம் (29).

**Round 2: additions backed by existing answers.** For the remaining gap words, the answers already collected (pool,
Sarvam / Gemma / Qwen3.8-27B) were searched: `ruppes` (24 answers, rupees), `rupye` (24), `bajey` (8, clock word) and
अरब (16 answers, scale billion; डॉलर is already a USD surface in `currencies.tsv`) went in: hi currency_tail, hi
clock_word / clock_mark, and a `scale_words.tsv` row (अरब, 10^9, rewrite to billion). `59 अरब डॉलर` now reads उनसठ बिलियन
डॉलर (the Hindi reading of billion is बिलियन; a native may prefer अरब: a reading-table choice, unchanged). Parity against
the unpatched rulebook after both rounds: 0 readings changed, 3 parses gained (`100 ruppes`, `68 ruppes`, `8 bajhe`), 48
renders in 3 replies changed, all fixes (also `comi:a41acf15719b`: एक सौ रुपये ruppes -> एक सौ रुपये). Train-corpus
spans parsed: hi-en money 95.19 -> 96.40%, hi-en time 49.19 -> 50.04%. Words with no answer yet (`rupes`, रूपये / रूपए,
`bajane`, माह, `laks`, இலட்சம், கோடிக்கு) are the next questions to ask.

## Lessons for the format

- The questionnaire's lexicon step ("add the unknown token to the cue key whose slot it sits in", plan step 1) only works
  when every parse rule reads its words from cues. Two rules did not; others may (`rulebook/report.py` could list
  hard-coded alternations in `match`).
- Cue keys mix scripts; a rule written for romanised text needs a script filter (`:latin`).

## R3: readers written from answers

`eval/experiments/questionnaire/rulebook_readers.py` emits the compiler's reading cases (a pack's `cases`) as rulebook
`reader(...)` cases and swaps them in for the hand readers of Hindi and Tamil (the hand reader stays, renamed `*_hand`, as
the last case's fallback); the renderer then reads the gold spans (`validation`, `devr_hold`; full render path, gold tag
and span language; parsers unchanged). Conditions become rulebook expressions (computed names inlined: the runtime
evaluates `when` before `let`); the categories a case's answers covered join its `when`; template atoms become the
language's `cardinal` / `quantity`; each case carries a comment with the answer ids behind it (the plan's "bank ids on
rules"). Every emitted case is first run on the facts of its answers and must give the compiler's reading.

**Interface lessons.** (1) A reader sees the value only. Cases that copy a written word or test written words have no
reader equivalent; and answers to forms with a clock word or ending (`7:00 மணிக்கு` -> ஏழு மணிக்கு) teach a reader to say
the ending that the Tamil hook adds again (ஏழு மணிக்குக்கு; Tamil time 41.9% on validation). Learning time cases only
from answers to bare written forms (digits, separators, am/pm) fixes it: every case emits and the emitter check is exact
(91/91, 58/58, 39/39). Cues and hooks keep the written words. (2) What answers cannot supply is a structural decision:
where the part of the day goes and how a 24-hour time is read (decision sheet T4, T5; the hand `time` reader). Giving
the compiler the part-of-day table (sheet N11, the rulebook's own table standing in for a native's answer) changed
nothing: the answers themselves drop the part of the day (Qwen) or say पी एम (Sarvam). So the split that works: the
`clock` reader (h 1-12, m: how a clock time is said, T1-T3) from instance answers, the `time` composition from the sheet.

**Results** (accuracy on gold spans read in the native language; hand = the rulebook as is):

| Readers from answers of | validation hi time | hi money | ta time | ta money | devr_hold hi time | hi money | ta time | ta money |
|---|---|---|---|---|---|---|---|---|
| hand readers | 95.1 | 93.1 | 86.0 | 89.5 | 89.3 | 70.9 | 69.4 | 71.4 |
| Gemma-4-E4B v3 loop, `time` + `amount` (bare) | 85.4 | 88.1 | 69.8 | 88.0 | 89.3 | 80.0 | 47.2 | 76.8 |
| Sarvam-M v2 loop, `time` + `amount` (bare) | 65.9 | 88.1 | 48.8 | 86.5 | 60.7 | 80.0 | 52.8 | 71.4 |
| Qwen3.8-27B v1 loop, `time` + `amount` (bare) | 63.4 | 92.1 | 60.5 | 88.0 | 92.9 | 72.7 | 55.6 | 76.8 |
| Gemma, `clock` only (hand `time` composes) | **96.3** | – | 72.1 | – | 89.3 | – | 52.8 | – |
| Sarvam, `clock` only | 51.2 | – | 67.4 | – | 60.7 | – | 61.1 | – |
| Qwen3.8-27B, `clock` only | 95.1 | – | 67.4 | – | **96.4** | – | 55.6 | – |

Money readers written from answers are within 1–5 points of the hand readers on validation and level or better on
devr_hold (+9.1 hi, +5.4 ta for Gemma). Hindi clock readers written from Gemma's or Qwen3.8-27B's answers match or beat
the hand reader once the sheet's composition is kept (96.3 vs 95.1; 96.4 vs 89.3). Tamil time stays 14–19 points below:
the answers' conventions (no half-hour idiom, ஒன்று for ஒரு), which is where a native's review is needed. Which model
answered matters more than anything else here (Sarvam's clock answers: सात तीस for 7:30).

## R1: can a model answer the decision sheet? (rule written before the run)

`eval/experiments/questionnaire/sheet.py`: 23 lexical questions of the sheet (rows N2, N5, N6, N8, N11, M2, M8, Q5-Q7, R1,
R2, T1, T6, D5, D9) per language, each referenced by what the rulebook declares for Hindi and Tamil (`words`, cue lists,
the numerals' cardinal / quantity / daypart / ordinal, the fraction reader). Models: Sarvam-M, Gemma-4-E4B,
Qwen3.8-27B, greedy, one question per prompt, JSON answer + alternatives. Scored: the answer equals a reference
spelling; the answer or an alternative does. A valid synonym the rulebook does not declare counts as a miss, so every
miss is listed for review rather than read as an error.

**R1 results** (23 questions per language; the answer or a listed alternative equals the rulebook's spelling):
Sarvam-M hi 17/23, ta 22/23; Gemma-4-E4B hi 20/23, ta 19/23; Qwen3.8-27B hi 20/23, ta 19/23 (answer alone: 16-19 of
23). The misses are of three kinds. Spelling variants the rulebook does not list: पाँचवाँ for पाँचवां (all three
models), तारीख़ with nukta, ஒரு வருடத்திற்கு for ஒரு வருடத்துக்கு (both datives are standard). Defensible other words:
प्रति वर्ष for "p.a." (rulebook सालाना), ऋण for minus (rulebook माइनस). Real errors, concentrated in the idiomatic
fractions (sheet N6): Hindi 1.5 -> दो (Sarvam), एक और आधा (Qwen), 2.5 -> दो-आधा instead of डेढ़ / ढाई; Tamil
இரண்டு அரை (Gemma) instead of இரண்டரை; Qwen's Tamil decimal point (பாய்) and range word (வரை). So a model can fill most
of the sheet's lexical rows, but the idioms are where the native must answer; and the scorer and the cue lists should
accept spelling variants (ँ/ं, nukta) instead of one spelling.

## The loop against the rulebook (rule written before the run)

`eval/experiments/questionnaire/rulebook_gaps.py find` renders every train-corpus TIME / MONEY form with the rulebook and
reads its trace: a written word that no parsed fact consumed (and that the language's hook does not glue back on) is
unread. Unread spans after rounds 1-2: hi-en money 3.3%, hi-en time 2.0%, ta-en money 6.2%, ta-en time 9.8%. The 30
words left unread in the most spans get three real forms each (90 questions, `inputs/rulebook_gap_questions.jsonl`),
asked seeded and written-only (I5) to Sarvam-M, Gemma-4-E4B and Qwen3.8-27B, greedy + 3 samples. `apply` keeps an answer
that passes the checks and agrees with 2 of its 3 samples, keeps a form whose models agree on its meaning, and gives the
word the role its forms' meanings show (scale -> `scale_words.tsv`; currency word -> currency_head / currency_tail by
position; time -> clock_word). The additions go in only if the parity diff against the unpatched rulebook shows no
reading change and every changed render is a fix.

**Results of the loop against the rulebook** (90 questions; Sarvam 174 s, Gemma 190 s, Qwen3.8-27B 492 s of debug GPU).
`apply` produced 19 candidate additions; reviewed against the answers and the current renders:

| Candidate | Verdict |
|---|---|
| रूपये, रूपए (currency_tail) | real gap: `2000 रूपये` -> दो हज़ार रुपये रूपये (said twice). Added. |
| இலட்சம் (scale lakh) | real gap and a **wrong value**: `25 இலட்சம் ரூபாய்` -> இருபத்தைந்து ரூபாய் இலட்சம் ரூபாய் ("25 rupees" + lakh). The table had the word with an empty `rewrite_to`; set to lakh. |
| பில்லியன் (scale billion) | already read (`4 பில்லியன் டாலர்` -> நான்கு பில்லியன் டாலர்); the flagged form had டொலர்களை. Not changed. |
| ரூபாய்க்கு; மணிக்கு, க்குள்ள, மணியளவில் | read correctly already (the ending stays as a plain word or the hook glues it): false alarms of the unread test. |
| प्रति, prati, per, gram -> currency_tail | wrong role: per-unit phrases (`₹159 प्रति माह`); the gap is the unit (माह, mahina, quarter) and the answer format has no per-unit field: a missing question type. |
| am, baje (in `7: 30 am`, `7: 30 baje`) | wrong role: the gap is the space after the colon, a parse-rule change, not a word. |
| மணிக்கா, clock (`12o clock`), xnumx | colloquial variant (its reading uncertain), a glued spelling, a corpus artifact: left. |

Parity of round 3 against round 2: 0 readings, 0 parses; one reply changes (16 variants incl. gold) and is fixed:
`naamapadam_ta:d3c1ebeff6a1` பத்து ரூபாய் இலட்சம் -> பத்து லட்சம் ரூபாய் (its இலட்சத்திற்கு, lakh with a dative ending, is
still wrong: the next gap, scale words with case endings). Train-corpus money spans parsed: hi-en 96.40 -> 96.74%, ta-en
91.94 -> 92.21%. Over the three rounds: hi-en money 95.19 -> 96.74%, hi-en time 49.19 -> 50.04%, ta-en money 91.78 ->
92.21%, with every changed eval render a fix.

**Lessons for an automatic loop.** The unread test from the trace over-flags words a hook or a plain-word reading
handles; compare the reading against the answers instead. Role assignment from answer meanings needs a gate: skip words
the rulebook already lists (the gap is then structural), and admit only roles the answer format can express (currency,
scale, clock word); per-unit phrases and spacing need their own question type and a parse-rule proposal. With the gate,
answers fixed one wrong-value reading the hand rules had (Tamil இலட்சம்) and the double-currency spellings.

## Telugu: a language added through the questionnaire alone (rule written before the run)

Telugu (te-en) has no hand rules, no gold set and no study data here. `eval/experiments/questionnaire/telugu.py`
asks Sarvam-M, Gemma-4-E4B and Qwen3.8-27B (greedy + 3 samples at T = 0.8; written-only, concrete questions; no seeds,
since no approved Telugu answers exist): every number 0-100 and 29 composites (hundred, thousand, lakh, crore and how
they combine), 16 quantities (x.5 idioms, decimals), the 23 lexical rows of the decision sheet, the 65 designed time and
amount probes read in Telugu, and two requests for the written forms Telugu-English replies use. Independent automatic
references were tried and are not usable: `num2words` Telugu is wrong (ఒకటి వంద for 100, ఒకటి కోట్ల for a crore), ICU /
CLDR has no Telugu spell-out (falls back to English); installing `indic-numtowords` was not permitted in this session.
So the Telugu result is measured by: (1) agreement across models and samples; (2) checks that need no reference
(script, digits and meaning, a composed number core reproducing the composite answers); (3) what the rulebook needed to
accept a new language (every engine change counted; hi / en / ta renders must stay byte-identical); (4) a native review
sheet, the only accuracy measure, left for a Telugu speaker.

### Telugu round 1 results (28 Nov; Sarvam 363 s, Gemma 247 s, Qwen3.8-27B 456 s)

**Adding the language.** `rules/te/` (language.star, DATETIME.star, MONEY.star, PLAIN.star) and
`verbalisers/telugu.py` are generated from the answers by `telugu_build.py` and `telugu_rules.py`. The engine needed
**one change**: the plain-word labels were a fixed tuple `("HI", "EN", "TA")` (`tokens.WORD_LABELS`, also in
`tags/plain.py`); they now come from the registry. Everything else (script detection, routing, cues, readers, hooks)
took Telugu as declared. With Telugu in the registry, the parity dump of Hindi / Tamil / English is **byte-identical**
(0 differences in 34,314 renders, 5,023 readings, 3,472 parses). Rulebook tests: 139 pass. Readers the questionnaire did
not cover (dates, ordinals, units, codes ...) hand the value to English (`reader_of('en', ...)`), a declared gap.

**Answers.** Agreement on the 146 number questions: all three models 22%, at least two 58%. Sarvam is right on most
numbers but reads the 50s as decimals (50 -> ఐదు పాయింట్ సున్నా, "five point zero"); Gemma-4-E4B is unreliable in Telugu
(13 -> పది మూడు, 92-98 -> తొమ్మిది); Qwen3.8-27B is unusable (100 -> సాధారణంగా, "usually"). Self-consistency separates
them again (Sarvam's 50s agree with 0-33% of their samples, its right answers with 100%).

**Number core without a reference** (`telugu_build.py`): majority answers, then three structural repairs that need no
reference. (1) Tens consistency: the word for 50 is also the first word of the answers for 51-59 and the last word of
composites like 250; all of those vote, a tens word may not be a word of 0-19, and each decade gets a different word
(assigned jointly, strongest first). It fixed 19 entries (the 50s, and the 70s Gemma had said as eighty) and gives
ఇరవై ముప్పై నలభై యాభై అరవై డెబ్భై ఎనభై తొంభై. (2) A direct answer beats a derived one for a scale's base form.
(3) The x.5 idiom is learned as a suffix from the answers that used it (రెండున్నర, మూడున్నర, ఏడున్నర, ఒకటిన్నర:
number + న్నర) and applied to 1-12 (నాలుగున్నర ... పన్నెండున్నర), flagged as constructed. The composer reproduces 23 of 29
composite majority answers; the rest are doubtful single answers (10 crore answered as వంద కోట్లు, 100 crore). Left for a
native: standalone 100 (both usable models say నూట, the combining form), missing crore forms (filled from the nearest
learned form). Sheet words need two models to agree; the range word and both per-annum words did not, so they stay
English; cue lists keep words two models offered (a single model's alternative gave నిశ్శబ్దం, "silence", for night).

**Readings** (`telugu_eval.py`; no Telugu gold; `outputs/questionnaire/telugu_review.csv` is the native sheet, 151 rows):

| Forms | n | read by a Telugu case | value kept (of Telugu-read) | agrees with a model's answer |
|---|---|---|---|---|
| probes, amount | 24 | 62% | 13 / 15 | 17% |
| probes, time | 41 | 34% | 14 / 14 | 29% |
| model-proposed Telugu-English forms, amount | 44 | 61% | 24 / 27 | – |
| model-proposed forms, time | 42 | 14% | 6 / 6 | – |

Telugu-read examples: `4:20` -> నాలుగు గంటల ఇరవై నిమిషాలు, `10:05` -> పది గంటల ఐదు నిమిషాలు, `4:00` -> నాలుగు గంటలు. A native
will likely want ఒంటి గంట for 1:00 (it says ఒకటి గంటలు) and the half-hour idiom. Two coverage gaps: (1) reading: only 67
of 195 probe answers were approved, covering whole hours, plain minutes and rupee amounts, so half / quarter hours, am-pm
and scaled amounts fall back to English; (2) recognition: Telugu written forms (`4 గంటలకు`) are not parsed (no Telugu words
in the rulebook's native-word tables), the same kind of gap the Hindi / Tamil rounds fixed. Round 2 asks about both.

### Telugu round 2 (rule written before the run)

`telugu.py round2` builds 151 questions from round-1 answers (`inputs/telugu_round2.jsonl`): the 86 Telugu-English
written forms the models proposed, asked written-only (I4), and the 65 designed probes asked again seeded (I5) with four
approved round-1 Telugu answers per family. The seeds are the models' own approved answers (no native exists here), so
round 2 tests a self-seeded loop in a new language; the Hindi / Tamil runs showed such a loop keeps the answering models'
conventions (here: ఐదు ఏ ఎం for 5 am). Same models, greedy + 3 samples. Written side: Telugu words that the approved
answers to proposed forms use as clock or currency words go into the rulebook's native-word table (`native_cue_words.tsv`)
and scale words into `scale_words.tsv`, gated as in the Hindi / Tamil rounds; readers are recompiled from rounds 1 + 2.
Criterion: Telugu-read share of probes and proposed forms rises, value kept among them stays >= 90%, and Hindi / Tamil /
English parity stays byte-identical.

Round 2 finding (first two models): the written forms the models propose for "Telugu-English" are almost all Latin or
English (3 of 86 contain Telugu script; no time form does), so model proposals cannot stand in for real text on the
written side.

### Telugu round 3: real Telugu text (rule written before the run)

Source: Naamapadam te (AI4Bharat, CC0; 507,741 news sentences on the cluster `datasets_green/naamapadam`), read without its
loader script. 54,022 distinct written forms hold a digit and Telugu script. A form is selected when one of its words
shares a three-letter stem with the round-1 sheet answers for rupees, lakh, crore, thousand or the clock word (the
models' agreed words, not a hand list): 5,419 forms (5,144 amount-like, 275 time-like). Alternate forms by frequency go
to the asked half and the held-out half; 120 asked forms (count >= 2) become questions
(`inputs/telugu_round3.jsonl`), the 2,709 held-out forms (`inputs/telugu_heldout_forms.jsonl`) are never asked and are the
held-out set for coverage and value checks. Because the selection is by keyword, not by a tagger, the questions do not
assert the kind ("may be an amount of money or something else (a count of people or things)"; 10 లక్షల మంది is a
head-count): answers that give another kind teach no reader and mark the shape as declined. Same models and approval;
written words get roles as in round 2.

### Telugu rounds 2-3 results (28 Nov; round 3: Sarvam 330 s, Gemma 291 s, Qwen3.8-27B 348 s)

**Written side (round 3).** 37 of the 120 real forms got approved answers whose meaning two models agree on. The
round-2 role rule (every Telugu word of a form whose meaning has a scale becomes a scale word) would have added
పరిహారం ("compensation", from 5 / 2 / 10 లక్షల పరిహారం) as a lakh word: real text puts nouns after an amount. Fixed before
writing anything: a scale multiplies the number it stands next to, so only the word right after the digits can take a
scale role. Added: లక్షల (lakh, 5 forms) and కోట్లు (crore, 9 forms) to `scale_words.tsv`; no clock or currency word
reached two forms. Only 3 round-3 forms with a rupee word got any approved answer (one model each), so the inflected
currency forms (రూపాయల, రూపాయలను) and the oblique crore (కోట్ల) stay out of the tables.

**Readers: more answers made them worse, and why.** Recompiled from rounds 1 + 2 (258 approved answers instead of 67)
with the same rule as before, the amount reader lost its crore and plain-rupee cases and kept only a thousand case. Two
causes. (1) Answers to the same written form differ between models (కోట్ల / కోట్లు / కోటి for one crore, Qwen's
misspelt కోటల, Gemma's ఒకన్నర, "one and a half", for 1.8), so no template reaches 0.7 precision; the round-1 cases had
rested on 3 and 2 answers. (2) The learner may pick a condition on the written words (`nw>=1`: "Rs 2 lakh" is read
currency first, "₹10 lakhs" currency last), which a rulebook reader cannot test; the emitter drops such a case and the
answers it took are lost, which is how the main whole-hour case disappeared. Two changes, decided before scoring:
one vote per written form (a reading and meaning count when >= 2 models give them for that form: 45 forms; the same rule
as the sheet words, and what `telugu_rules.py`'s docstring already promised), and value-only conditions for rulebook
readers (`Pack.build(written_tests=False)`; the Hindi / Tamil default is unchanged).

**Scores.** A new check, *clean*: the reading does not repeat the unit word (the stem of the agreed rupee / clock word)
more often than the written form has it, or more than once when it has none. It matters because a parse that stops at the
digits leaves the written words after the reading: `400 కోట్ల రూపాయల` -> నాలుగు వందలు రూపాయలు కోట్ల రూపాయల ("four hundred
rupees crore rupees"), and `20 రూపాయల నోటు` -> ఇరవై రూపాయలు రూపాయల నోటు, which keeps the value and still says rupees twice. Held-out: 300 of the 2,709 never-asked
Naamapadam forms, most frequent first (amount forms only when they write a rupee word, since a scaled number may be a
head-count). Share of forms read with the value kept and clean:

| Readers | held-out time (95) | held-out amount (205) | probes time (41) | probes amount (24) | proposed time (42) | proposed amount (44) | unseen-value variants, time (83) |
|---|---|---|---|---|---|---|---|
| R1: round 1 only (committed before) | 3% | 9% | 34% | 54% | 14% | 55% | 27% |
| A: rounds 1-2, every answer, written conditions | 17% | 0% | 41% | 0% | 29% | 0% | 39% |
| B: rounds 1-2, every answer, value-only | 17% | 0% | 32% | 0% | 19% | 0% | 27% |
| **C: rounds 1-2, one vote per form, value-only (kept)** | **55%** | 2% | **66%** | 8% | **45%** | 7% | **57%** |

Among C's Telugu-read forms the value is kept and clean in 52 / 58 held-out times and 27 / 32 time probes. Times work:
held-out real text goes from 3% to 55%. Amounts do not: every variant fails on held-out amounts. The cause is on the
written side, not the reader: the parse stops before inflected scale and currency words (కోట్ల రూపాయల), and R1's apparent
lead on probes rests on two cases from 3 and 2 answers. The round-2 criterion is met for times (Telugu-read probes
34% -> 78%, value kept 27 / 32 = 84%, just under the 90% bar) and missed for amounts (62% -> 8%).

### Telugu round 4: the residual on real text (rule written before the run)

The loop's residual trigger, on unlabelled text only: the 2,590 forms of round 3's asked half that round 3 did not ask
are rendered through the current rules (C); a form is residual when a reader hands it to English or the reading is not
clean. The first 120 residual forms by frequency (116 amount, 4 time; 119 English hand-offs, e.g. 1264 కోట్ల రూపాయల,
6 కోట్ల రూపాయలు, 85 లక్షలకు పైగా) are asked with round 3's kind-neutral wording (`inputs/telugu_round4.jsonl`). The
held-out half is not read. Same models and approval. Written side as round 3 (scale role only next to the digits), with a
stricter currency role for round-4 forms: in an amount form whose agreed meaning has a currency, a word other than the
scale word that shares the stem of the agreed rupee word is a currency word (an inflected form); any other word gets no
role (round 3 gave every word of an unscaled form the currency role, the same risk as the noun after a scale). Readers:
rounds 1-4, one vote per form, value-only conditions; a round-3 / 4 form teaches a reader only when all its Telugu words
are table words after the written-side additions (the parse takes the whole form), so a noun after an amount never
enters a reading. Without round-3 / 4 readers the criterion cannot be met: a parsed crore amount has no Telugu case. Criterion: held-out amounts read value-kept-and-clean rise above 9% (R1, the best so
far) with time unchanged, and Hindi / Tamil / English parity stays byte-identical.

### Telugu round 4 results (28 Nov; Sarvam 253 s, Gemma 195 s, Qwen3.8-27B 401 s; rounds 3-4 together 0.50 GPU-h)

**Written side.** 60 forms now have approved answers whose meaning two models agree on (37 after round 3). Added:
కోట్ల (crore, 10 forms), కోట్లకు (crore, 3), లక్షలు (lakh, 2) to `scale_words.tsv`, రూపాయలు (currency, 3) to
`native_cue_words.tsv` (it was only in the generated Telugu cue list). The inflected rupee forms (రూపాయల, రూపాయలను) are
still out. The reason is the approval, not the role rule: the `aligned` check requires a reading's number words to match
the generated number core, and the long numbers of real text (81,200; 7,23,000; 627.40 crore) are said in forms the core
does not compose (ఎనభై ఒక్క వేల, రెండువందల written as one word), so no two models had approved answers for a
రూపాయల form. It also rejects real errors (Sarvam reads 50 లక్షల as ఐదు లక్షల, five lakh). Approval was not loosened after
seeing the answers.

**Checker fixes (applied to every variant).** The value parser of `telugu_eval.py` (1) did not know the Telugu scale
words the answers added (it marked నాలుగు వందల నలభై ఐదు కోట్ల రూపాయలు for 445 కోట్ల as a lost value), and (2) added scales
instead of nesting them (1,500 crore said one thousand five hundred crore). Both fixed; time scores are unchanged, the
amount columns of the rounds 2-3 table above are superseded by these.

| Readers (all with the round-4 tables) | held-out time (95) | held-out amount (205) | probes time / amount | proposed time / amount | unseen time / amount |
|---|---|---|---|---|---|
| R1: round 1 only | 3% | 23% | 34% / 62% | 14% / 61% | 27% / 62% |
| C: rounds 1-2, one vote per form | 55% | 2% | 66% / 8% | 45% / 7% | 57% / 7% |
| **R4: rounds 1-4, one vote per form (kept)** | **55%** | 17% | 66% / 21% | 45% / 16% | 57% / 18% |

(value kept and clean, share of all forms; Telugu-read and kept-and-clean among them for R4: held-out time 52 / 58,
held-out amount 34 / 103.)

**Criterion.** Held-out amounts rise above 9% (17%) with time unchanged: met as written. But the 9% was measured with the
faulty checker; with the fixed checker and the same tables, the round-1 readers reach 23% on held-out amounts, so the
round-4 readers do not beat them on amounts. Parity with Hindi / Tamil / English after the round-4 tables: byte-identical (0 differences in 34,314 renders, 5,023 readings, 3,472 parses).

**Where held-out amounts still fail (R4, 205 forms).** (1) 102 go to English: 51 decimal crores and lakhs (52.40 కోట్ల
రూపాయల) and 48 plain rupee amounts (500 రూపాయలు -> "five hundred rupees"). Round 1's plain-rupee case rested on 2 answers;
under one vote per form it does not survive because the models disagree on order (రూపాయలు ఐదు వందలు against ఐదు వందల
రూపాయలు); every form where R1 beats R4 (18) is this case. (2) 69 Telugu readings keep the value but say rupees twice,
because రూపాయల is not parsed (above). Next: approve written-side evidence on meaning alone (the reading may stay
unapproved: the table needs the word's role, not its reading), declared before a round 5; and ask the order question
directly (a sheet row: does the rupee word come before or after the number) instead of inferring it from readings that
disagree.

### Telugu round 5: evidence from the answers instead of exact agreement (28 Nov; no new questions)

**Method change.** Rounds 3-4 used real-text answers only when they passed the `aligned` approval, which needs a
reading's number words to match the generated core; the core lacked the very forms real text uses, so the evidence was
locked out. Round 5 reads the rounds 1-4 answers as *evidence*: an answer counts when it parses, gives the asked kind, its
digits and meaning match the written form, its script is Telugu, and two models give the same meaning for that form
(130 real-text forms against 60). A decision needs >= 2 forms and at least twice the other side
(`telugu_realtext.py`). Diagnosis moved to a **dev set** (300 unasked forms of round 3's asked half); the held-out half
was scored once at the end.

| Decision | Evidence (forms) | Goes to |
|---|---|---|
| plural crore forms the core lacked: కోట్ల before a word, కోట్లు at the end | 74 / 93, 28 / 39 | `verbalisers/telugu.py` FORMS |
| a count before a scale word combines (నాలుగు వందల కోట్లు) | 56 : 3 | `MULT_COMB` |
| a written rupee word is said back as written (M6) | 46 : 17 | `keeps_written_currency`, `currency_stem` = common prefix of the agreed rupee words (రూపాయ) |
| the rupee word after the number when none is written in Telugu (₹500) | 110 : 36 | default amount case |
| the number word right before a rupee word combines (ఐదు వందల రూపాయలు) | 113 : 6 | default case, context hook |
| a scale word before another word combines (5 లక్షల మంది) | 115 : 36 | context hook `fact_in_context` |
| am / pm after the numbers | 30 : 6 | composed am / pm case (clock reading + the learned whole-hour am / pm word) |

Also: the core's scale forms are scale words when written (`వేల`, `వేలు`, `లక్ష`, `కోటి` ...); a Telugu `number` reader
(core cardinals, quantities for decimals) replaces the English hand-off; cases with the same template share their
envelope (the quarter-hour case had only seen hours <= 12; the same template read 18:20), so 16:30 reads in Telugu.

**Checker fixes** (applied to every variant before comparing): the rupee filter of the dev / held-out samples uses the
full stem (రూపాయ; three letters, రూప, also took రూపకల్పన "design" and రూపంలో "in the form of"), a tens word after a
non-round number starts a new number (12:30 said twelve thirty), `lakhs` / `crores`.

| Value kept and clean | round 4 (committed) | round 5 |
|---|---|---|
| dev amount (201) / time (99) | 12.9% / 74.7% | **96.5% / 91.9%** |
| **held-out amount (205) / time (95)**, scored once | 17.6% / 58.9% | **97.6% / 92.6%** |
| probes amount (24) / time (41) | 20.8% / 75.6% | 87.5% / 95.1% |
| proposed forms amount (44) / time (42) | 15.9% / 50.0% | 100% / 100% |
| unseen-value variants amount (68) / time (83) | 17.6% / 63.9% | 95.6% / 98.8% |

Held-out examples: `1,25,000 కోట్ల రూపాయల` -> ఒక లక్ష ఇరవై ఐదు వేల కోట్ల రూపాయల, `34,800 కోట్ల రూపాయల` -> ముప్పై నాలుగు
వేల ఎనిమిది వందల కోట్ల రూపాయల, `48 గంటల్లో` -> నలభై ఎనిమిది గంటల్లో. Remaining held-out failures (13): 4-digit times
(1200 గంటలకు), paise (68.63 రూపాయలు; the one paise form had no agreement), million / billion, a glued scale
(వేలకోట్ల), minutes below 10 (11.05 read పదకొండు ఐదు), and three hour durations the time checker cannot score. Parity with
Hindi / Tamil / English: 0 differences; rulebook and pack tests: 340 pass (three script-style files excluded, as before).
The value check is reference-free: it proves the reading says the written value, not that a Telugu speaker would say it
that way; `telugu_review.csv` is still the sheet for a native.

### Telugu rounds 6-7: the other classes (28 Nov; round 6: Sarvam 348 s, Gemma 191 s, Qwen 361 s; round 7: 459 / 270 / 417 s; 0.57 GPU-h together)

Until round 5 Telugu read times, amounts and plain numbers; every other reader handed the value to English. The labelled
reply data has six classes: codes / IDs 777, dates and times 771 (dates 392, years 44), money 638, phone numbers 332,
ranges 319, e-mail / UPI 315. Their written forms that carry no Hindi or Tamil (no Indic script, no romanised cue word) are
what a Telugu-English reply writes too; per class they are ranked by frequency and alternated into an asked half and a
held-out half (`inputs/telugu_round6_heldout.jsonl`, 880 forms, never asked; a first version also held out the asked
half's unasked forms, which round 7's residual then drew from; corrected before any round-7 scoring, and the designed
probes that had come from the failure list were replaced by forms that are in no data).

**Questions** (`telugu_classes.py`). Round 6: lexical rows (12 months, 7 weekdays, million / billion / trillion, 7
currency words), 134 class instances ("the written form X, which is a date / year / range / phone number / code /
e-mail, how does the agent say it aloud for a Telugu listener?", asked in Telugu script with English parts written in
Telugu script, so the answers show which digits and letters a speaker uses), 18 gap probes. Round 7: 37 unit words, the
residual of the round-6 rules on the asked half (27), 26 designed probes (percent, paise, foreign, month-year, day
ranges, financial years).

**Compiling: reading shapes.** The spoken counterpart of the written-side compiler: in each approved reading (Telugu
script, no digits, 2 of 3 samples agree) the slots it can explain are found (the day as the core's cardinal, the month as
any agreed month word, the year as a cardinal or as pairs, a range's two values, a unit word), every other word stays a
literal; shapes are counted one vote per written form and decided at >= 2 forms and 2 : 1.

| Decision | Evidence (forms) | Rule |
|---|---|---|
| month, weekday names | 12 / 12, 7 / 7 agreed | `te` columns of `month_names.tsv`, `weekdays.tsv` |
| million, billion; dollar, cent, euro, pound, pence, yen | agreed (dirham not) | `scale_readings.tsv`, `currencies.tsv` |
| unit words (km, kg, litre, GB, days, hours ...) | 28 / 37 agreed (the rest English) | `te` / `te_plural` of `units.tsv`, `unit_words.tsv` |
| date: day, then month | 14 : 3 | `{cardinal(d)} {month_name(mo)}` (+ year) |
| year as one number | 7 : 1 (pairs) | `{cardinal(y)}`; financial year both years in full (2 : 1) |
| range word | నుండి before the second value, 25 forms (none against) | `range_to` |
| day range | 5 forms (3 with the sheet's closing వరకు) | `{d} నుండి {to_d} {month} వరకు` |
| percent | 4 : 1 | `{quantity(v)[0]} శాతం` |
| foreign amount | 3 | `{number} {currency word}` |
| minutes below ten | 2 : 1 | `{h} గంటల {m} నిమిషాలు` |
| codes and phone numbers in Telugu digit words | 19 : 6 | `reads_codes`, a Telugu `identifier` reader (see below) |

A missing unit column had made every Telugu unit range crash (`KeyError`) since round 1; the columns fix it.

**Held-out (880 forms; up to 100 per class, most frequent first), value kept** (a reading parsed back with the Telugu
number words and the month table; digits for codes):

| Class | round 5 | rounds 6-7 |
|---|---|---|
| dates (100) | 0% (English: "fifteenth November", 82% a gold English reading) | **97%** (98% read by a Telugu rule) |
| years (13) | 0% (English) | **100%** |
| ranges (84) | 48% (Telugu script >= 0.8: 36%; unit ranges crashed) | **73%** (read in Telugu 96%, script 85%; 61 of the 66 checkable) |
| phone (100), codes (100), e-mail (100) | English, 95-100% a gold English reading | unchanged (below) |

Examples: `23 Oct` -> ఇరవై మూడు అక్టోబర్, `16th Jun 2026` -> పదహారు జూన్ రెండు వేల ఇరవై ఆరు, `1968` -> ఒక వేయి తొమ్మిది
వందల అరవై ఎనిమిది, `2-8 Aug` -> రెండు నుండి ఎనిమిది ఆగస్టు వరకు, `3:00-6:00 PM` -> మూడు పి ఎం నుండి ఆరు పి ఎం వరకు. Times and
amounts did not move (dev: amounts 96.5%, times 92.9%; amount probes 87.5% -> 91.7% with the foreign case). Parity with
Hindi / Tamil / English: 0 differences; 340 tests pass.

**Not done, and why.** (1) Codes and phone numbers: the answers read them with Telugu digit words (19 : 6), but the
engine reads codes in English for every language (`identifier.canonical`; only USSD keys follow `reads_codes`), and the
Hindi / Tamil gold prefers English too. Following the Telugu answers is an engine policy change for every language, left
to the rulebook's owner; the Telugu `identifier` reader is generated and used where the engine routes a code to Telugu.
(2) Paise: no majority in 2 rounds (the core writes 70 డెబ్భై, the models డెబ్బై; రూపాయల / రూపాయలు split). (3) A unit
word inside a range stays as written (`2-3 days`), in Tamil as well: engine behaviour. (4) Financial years read both
years in full; the value checker cannot split two adjacent spoken years, so they count as lost. (5) For a native: years
before 2000 say ఒక వేయి ... (one model said వెయ్యి ...), the x.5 and am / pm words, the review sheet.

### Telugu round 8: a silver reference, and what it changed (28 Nov; evaluation only: Sarvam 324 s, Gemma 269 s, Qwen 315 s)

The value checks prove a reading says the written value, not that a speaker would say it that way. Round 8 asks the three
models to read 273 held-out forms once (greedy; real-text amounts 80, times 40, dates 60, years 13, ranges 50, phones 15,
codes 15; set `te8`, read by no compiler). A form's **silver** reading is the one two models give word for word. Even
items are for diagnosis, odd items for the report (`telugu_classes silver --half dev|test`).

Diagnosis on the dev half found four patterns; a fix was made only where the rule-building answers (rounds 1-7) decide it:

| Silver disagreement (dev) | Rule-building evidence | Change |
|---|---|---|
| `700 కోట్ల రూపాయలు`: we said ఏడు వందలు కోట్ల, models ఏడు వందల కోట్ల | a count before a scale word combines (56 : 3, round 5) was not applied inside the learned amount templates | the emitter gives `cardinal(…, followed = True)` before a scale word in every amount template |
| `2nd March`: we said రెండు మార్చి, models రెండవ మార్చి | ordinal-written dates: Telugu ordinal 4, cardinal 1 (4 more said an English ordinal in Telugu script, which the rules cannot produce and which does not vote); endings ు → వ 3 : 1 (with the sheet's ఐదవ) | number core `ordinal()` (ు → వ; other endings stay cardinal); the context hook reads a day written with st / nd / rd / th as an ordinal |
| `100 కోట్ల`: we said నూట, models వంద | నూట 2, వంద 2, నూరు 1: not decided | none |
| `15-08-25`: two-digit year said as written | no asked form had one | none |

| Silver | dev half before -> after | **test half** (scored once) |
|---|---|---|
| real-text amounts | 11 / 14 -> 13 / 14 (token accuracy 94% -> 98%) | **7 / 7** (100%) |
| real-text times | 9 / 10 | **10 / 10** |
| dates | 3 / 9 -> 6 / 9 (63% -> 81%) | **3 / 5** (82%) |
| years | 4 / 4 | **2 / 2** |
| ranges | 4 / 6 | **2 / 11** (74%) |
| phone, codes | 0 (engine reads them in English; models say Telugu digits) | 0 |

(Only forms whose two models agree have a silver reading: 41% of the test half.) The value-based held-out scores did not
move (amounts 97.6%, times 92.6%, dates 97%, years 100%, ranges 73%); parity 0 differences; 340 tests pass. Ranges are
the weak class against silver; the dev-half causes are engine behaviour shared with Tamil (a unit word inside a range
stays as written; no closing వరకు except on time ranges), so the test-half details were not inspected.

### Telugu round 9: units and closers in ranges (28 Nov; no new questions)

Two range fixes inside Telugu's own hooks (no engine change), each decided from the rule-building answers:

* **A unit word after a range** (`10-12 days`): the reader leaves it as a plain English word (Tamil too). Among unit-range
  readings that say the numbers with Telugu number words, the unit is the table's Telugu word in 3 forms of 3 (2 more
  readings said the whole range in English, a style the rules do not produce). A generated `after_routing` hook now says
  a Latin-written unit word right after a Telugu number fact with the table's Telugu word: `పది నుండి పన్నెండు రోజులు`.
* **The closing word of an amount range**: counted over all approved readings the vote was 6 : 1 for వరకు, but the silver
  dev half disagreed on two dash ranges, and the per-model breakdown showed one model's habit (Sarvam 5 of the 6). Split
  by the written connector, which the hook can see, the evidence is clear for "to" (`₹10,000 to ₹15,000`: 4 forms closed,
  none open) and undecided for a dash (1 : 1). The hook closes only "to" ranges.

A stricter rule tried along the way (a shape counts only on forms where two models agree) would have kept only 3 of 14
decisions (dates, percent, years): two models rarely both pass approval on one form, so it was not adopted; the per-model
breakdown is checked instead where silver disagrees.

| | before | after |
|---|---|---|
| held-out ranges: Telugu script ≥ 0.8 | 85% | **96%** (value kept 73%, unchanged) |
| silver ranges, dev half | 4 / 6 | 5 / 6 (token accuracy 96%) |
| **silver ranges, test half** | 2 / 11 (74%) | **6 / 11** (83%) |

Other classes unchanged (silver test: amounts 7 / 7, times 10 / 10, years 2 / 2, dates 3 / 5); parity 0 differences;
340 tests pass.

### Telugu round 10: the remaining classes (28 Nov; Sarvam 273 s, Gemma 198 s, Qwen 336 s)

112 questions: 44 lexical (ordinals 1-31, 40, 50, 60, 100; fraction words; degree units; "per") and 68 instances
(ordinals, fractions, prices per unit, paise, decades, two-digit years, phones with repeated digits, codes with letters,
e-mail, scores, temperatures, weekdays); 49 designed forms with other values are held out (never asked).

| Decision | Evidence | Rule |
|---|---|---|
| ordinals in Telugu | 4 : 2 (English ordinals in Telugu script) | `ORDINAL.star` |
| ordinal words and endings | 24 agreed words; ు -> వ 19 : 1, ి -> వ 4 : 1 | number core `ORD_WORDS`, `ORD`; 21st takes the ending (ఇరవై ఒకటవ), not the word for 1st (మొదటి) |
| years 1000-1999 with the final form of a thousand | 4 : 1 | వెయ్యి తొమ్మిది వందల నలభై ఏడు (was ఒక వేయి …) |
| phones and codes with Telugu digit words | 22 : 8 | Telugu's `after_routing` hook reads ID spans (the engine reads codes in English for every language); +91 with the sheet's plus word |
| units incl. °C / °F | 36 / 40 (a word two models offer when no answer agrees) | `units.tsv` |
| fractions | only 1/3, 2/3 agreed (1/2: సగం / అర్ధం / a Kannada-script answer) | `FRACTION.star` for those two |
| not decided | weekdays (models keep English names 3 : 1), decades (only an English reading), two-digit years (1 form), per unit (3 forms), paise (3 : 3) | English fallback |

Also: the combining form before a unit inside a reading (ఐదు వందల మిల్లీలీటర్లు); two bugs found on the way (the
two-digit-year slot had been applied to every year, splitting the year vote; the sub-class caught financial years).

### Robustness sweep and two value fixes (no new questions)

Every Telugu form the study has (5,145 keyword-selected news amounts, 275 times, 1,762 class forms) rendered through the
rules: **0 crashes, 0 digits left**. It found a value error the samples had missed: a scale word with a glued ending
(`రూ 8.4 కోట్లతో`, `5 లక్షలమంది`) is not a scale for the parser, which took the number for rupees and paise ("eight rupees
forty paise"). Like the engine's rule for a written currency word, Telugu's context hook now reads the number as written
and keeps the glued word (`రూ ఎనిమిది పాయింట్ నాలుగు కోట్లతో`); a paise amount alone takes the agreed paise word after the
number (`రూపాయి తొమ్మిది పైసలు`). Amount readings with English words: 86 -> 14 of 5,145 (0.27%; the rest are decimals
that are not money, labelled money by the sweep, and rupee-and-paise amounts awaiting round 11).

Held-out after both: amounts 97.6%, times 92.6%, dates 97%, years 100%, ranges 77% (value kept); phones 100% Telugu
script with every digit; round-10 designed held-out: ordinals 8 / 8, two-digit-year dates 3 / 3, phones 3 / 3, codes 3 / 3,
scores 3 / 3, temperatures 3 / 3. Parity 0 differences; 340 tests pass. Round 11 (more fractions, prices per unit,
paise, decades, two-digit years, USSD, e-mail) is written; the cluster's scheduler was down when it was submitted, and a
watcher submits it when it is back.

### Telugu rounds 11-12 on OpenRouter (29 Nov; the cluster's scheduler down)

The cluster's batch server stopped answering (`jobstatus: cannot connect to server`) after an upload outage; the six failed
reservations never queued (no GPU time) and are closed as abandoned. Rounds 11 (56 questions: more fractions, prices per
unit, paise, decades, two-digit years, USSD, e-mail) and 12 (50: letter names, symbol words, 24-hour times, weekday
ranges, 100 before a scale) were answered through OpenRouter (`openrouter_gen.py`: the same records, greedy plus three
samples at T = 0.8 / top-p 0.95 / seeds 4-6, thinking off) by **Qwen3.8-27B** (the same model; $0.048) and **Gemma-4-31B**
(a fourth, larger voter instead of Gemma-4-E4B, which OpenRouter does not serve; $0.014); Sarvam-M was skipped. Calls
were served by several providers per model (recorded in each run's `meta.json`); the self-consistency check absorbs
most provider noise.

| Decision | Evidence | Rule |
|---|---|---|
| paise | rupees then paise, 9 forms : 2 (a decimal reading) | `{rupees} రూపాయలు {paise} పైసలు` |
| exactly 100 before a scale or rupee word | వంద 5 forms (the core's నూట none) | `HUNDRED_FOLLOWED`: వంద కోట్ల, వంద రూపాయలు |
| fractions in general | a by b (బై), 5 forms (pooled over fractions; each shape competes on its own) | `{a} బై {b}` (agreed words kept for 1/3, 2/3) |
| weekday ranges | the closing వరకు 2 : 0 among Telugu-named readings | hook |
| not decided | 24-hour times, decades, prices per unit (readings use English words in Telugu script), two-digit years (1 form), USSD (its own vote, 3 : 0 against Telugu digit words, keeps them English) | English fallback |

Two bugs of the new code were caught by held-out drops and fixed before reporting: a two-digit-year vote counted readings
that say both forms, and its detector took the day of `2027-10-12` for a two-digit year (dates fell 97% -> 88% until
fixed); the value checker learned వంద.

Held-out (value kept): amounts 97.6%, times 92.6%, dates 97%, years 100%, ranges 77%, phones 100%, codes 99%; designed
held-out: round 10 (ordinals 8 / 8, paise and amounts 5 / 6, dates, phones, codes, scores, temperatures 3 / 3), round 11
(paise 4 / 4, dates 3 / 3, USSD digits 3 / 3), round 12 (24-hour times, weekday ranges, 100 before a scale, codes 3 / 3);
silver test: amounts 7 / 7, times 10 / 10, dates 4 / 5, years 2 / 2, ranges 6 / 11, phones 1 / 1. Parity 0 differences;
340 tests pass.

### Letter names, a second silver round, and a convention split (29 Nov)

**Letter names in codes.** Round 12's lexical answers name 20 of 26 letters (agreed, or the spelling most models offer;
B / C / D / P / V split on బి / బీ-type spellings). Telugu readings already write English letters in Telugu script elsewhere
(the learned am / pm words ఏ ఎం, పి ఎం; the unit జిబి for GB), so a code whose letters all have a name is read with them
(`టీ ఎస్, సున్నా తొమ్మిది, హెచ్ ఎమ్, …`); a code with an unnamed letter (A, C, E, R, W, Y) keeps all its letters Latin rather
than mixing scripts. Codes in Telugu script 87% -> 92%. A zero-rupee paise amount (₹0.25) now reads ఇరవై ఐదు పైసలు.

**Silver round 13 (evaluation only):** the 88 designed held-out forms of rounds 10-12, read once by Qwen3.8-27B,
Gemma-4-31B and DeepSeek-V3.2 on OpenRouter. The models agree word for word on few of them, and where they do, our
readings differ almost everywhere (test half: 0 of 9 exact). The cause is a **convention split, not an error**: for
ordinals, scores, weekdays, decades and 24-hour times, Gemma (E4B and 31B) and DeepSeek read English words in Telugu script
(`సెవెంత్`, `నైన్త్ ఫ్లోర్`, `సెవెన్ ఫైవ్ సిక్స్ ఫోర్`, `ట్యూస్డే టు సాటర్డే`), while Sarvam-M and Qwen read native Telugu
(`ఏడవ`, `సోమవారం నుండి శుక్రవారం వరకు`). The rule-building votes favoured native Telugu for ordinals and weekday ranges
(the Telugu-reading models were approved more often), English for weekday names alone, and nothing for decades or 24-hour
times. Both registers are used by Telugu-English speakers; which one a Telugu-English voice agent should use is a
decision-sheet row for a native speaker or the team, not something the vote can settle. The rules keep the votes'
choices and the sheet records the split.

### The register row decided; round 14 in the native register (29 Nov)

**Decision (team, 29 Nov 2026): native Telugu** for ordinals, scores, weekdays, decades and 24-hour times, not English
words in Telugu script (the split silver round 13 found). It is the decision-sheet row a native speaker would answer;
the votes do not decide it, so it is a constant of the generator (`telugu_rules.REGISTER_NATIVE`).

**Round 14** (26 questions, OpenRouter: Qwen3.8-27B, Gemma-4-31B, DeepSeek-V3.2 as a voter; 9 designed held-out forms)
asks the open classes again with the register stated ("Telugu numbers and Telugu words for days, months and units, not
English words written in Telugu script"):

| Class | Native-register evidence | Rule |
|---|---|---|
| weekday names | శుక్రవారం, బుధవారం, ప్రతి ఆదివారం: 3 forms, 3 models | the weekday hook is on (Monday -> సోమవారం) |
| weekday ranges | WD నుండి TWD వరకు 5 : 2 | as before, now with the register's support |
| two-digit years | the full year 5 : 1 (రెండు వేల ఇరవై ఐదు) | as before, now decided |
| 24-hour times | models turn them into 12-hour time with a part of day, or read the digits: no shape repeats | English fallback |
| decades | యాభైల కాలం, రెండు వేల దశాబ్దం, డెబ్బైల: no shape repeats | English fallback |

Round-14 designed held-out: 24-hour times 3 / 3 (value), dates 2 / 2, weekdays 2 / 2, decades 0 / 2 (English).

### Million / billion / trillion, and two checker corrections (29 Nov)

The round-6 lexical answers agree on మిలియన్, బిలియన్, ట్రిలియన్; they enter the scale table as known words the parser does
not convert (both flags 0), so a number before one is read as written and the word kept, through the glued-scale rule
(`32 బిలియన్ రూపాయల` -> ముప్పై రెండు బిలియన్ రూపాయల; `1.78 ట్రిలియన్ల` -> ఒకటి పాయింట్ ఏడు ఎనిమిది ట్రిలియన్ల), not converted to crores.

Checker corrections (applied to everything scored from now on; earlier tables are not rescored): a time form whose number
is above 24 or has one decimal digit is a duration and is compared as a number (`200 గంటలు గడిపారు` -> రెండు వందల గంటలు was
correct and counted as lost; `2.43 గంటలకు` stays a clock time); a rupee-and-paise reading is compared as rupees then paise.
**Most of the time gain below is the checker, not the rules.**

| Value kept and clean | before | after |
|---|---|---|
| dev amount / time | 96.5% / 91.9% | 98.0% / 98.0% |
| held-out amount / time | 97.6% / 92.6% | 98.5% / 97.9% |

Left: one doubled clock word (`9.09 గంటల వరకు`), a glued రూ prefix (no answer gives it a reading), a currency word before
the number (`రూపాయిలో 1`).

## Hindi and Tamil: gaps in the hand rules, found with the gold readings (29 Nov)

The same method on the two languages the bench scores: let the evidence show the convention, change a rule only where the
evidence is consistent, and keep every change that breaks nothing else. The evidence here is the gold readings of the
`validation` split, scored the bench's way: `regex@decode` (gold tags -> renderer -> the strict text verdict of
`eval/runner/score.py`, an accepted reading said and no forbidden one).
`eval/experiments/questionnaire/hi_ta_decode.py` runs it locally (no IndicXlit, no audio). Nothing was tuned on `test`.

For each candidate convention the script counts how many facts each written form is accepted for, and how often the gold
accepts only one of them. Changes made:

| Change | Gold evidence (validation) | Facts |
|---|---|---|
| Hindi scaled decimals with दशमलव (चार दशमलव सात पाँच करोड़), except halves below 10 (आधा, डेढ़, ढाई, साढ़े तीन) | दशमलव accepted for 19 of 23, the idiom for 16; halves below 10: idiom 10 of 10; साढ़े अठारह: दशमलव only (3) | +4 |
| Hindi 79 उन्यासी, 88 अठासी | the gold spells them that way | +4 |
| Tamil X3 thousand: இருபத்து மூவாயிரத்து | 7 facts with மூவாயிர, none with மூன்றாயிர | +2 |
| Tamil X1 thousand: முப்பத்தோராயிரத்து | ஓராயிர 3 facts, ஒரு ஆயிர 2, ஒன்றாயிர 0 | +1 |
| Tamil count before லட்சம் / கோடி: பதினொரு லட்சத்து | ஒரு / பதினொரு only, never ஒன்று | +1 |
| Tamil ரூ before a scale word with a glued ending: ரூபாய் இருபத்தேழாயிரத்து அறுபத்தேழு கோடியிலிருந்து (the rupee word first, not between the number and its scale) | both such facts accept only rupee-first or the ending moved to ரூபாய் | +2 (one also needs ஓராயிர) |
| Foreign amounts of a million or more in millions (English and Tamil) | English: million 4 of 4; Tamil: மில்லியன் 3 of 4 | +4 |
| CNY / JPY named with their country: Chinese yuan, Japanese yen, சீன யுவான், ஜப்பானிய யென் (as TRY already was: Turkish lira) | every reading names the country or says the code | +3 |

**Result (validation, 1,067 Hindi and 928 Tamil facts): 21 facts fixed, none broken.**

| regex@decode, validation | before | after |
|---|---|---|
| hi-en all | 97.8% | 98.5% |
| hi-en MONEY | 94.6% | 98.2% |
| ta-en all | 94.5% | 95.9% |
| ta-en MONEY | 89.3% | 97.0% |

The `test` split was not scored for this round.

The parity dump changes only these readings: no Telugu render changes, and English changes only for foreign currencies.
All 467 unit tests pass. Two runner tests need `soundfile`, which this environment does not have, and were left out.

Left alone, because the gold disagrees with itself:

- **Tamil numeric dates (25 misses).** Month, ordinal day, தேதி, year is accepted for 21 of 30 dates, day–month–year for
  17, and month–cardinal–year for 11. No single form covers more facts than the current one.
- **Tamil clock times (5 of 42 missed).** The misses want ஏழு பதினைந்து, நாலே கால், ஒன்று மணி, or காலை for மு.ப. Other passing
  facts accept only the current form.
- **Tamil X5 thousand.** ஐந்தாயிர and ஐயாயிர are each the only accepted form for 10 facts. The scorer folds ஐயாயிரம் and
  ஐந்தாயிரம் together, so only இருபத்தையாயிரத்து misses.
- **Hindi 28.** The gold spells it अट्ठाइस for 7 facts and अट्ठाईस for 3. Switching nets one fact. The right fix is a
  spelling fold in the scorer (`_HI_VARIANTS`), which is shared bench code and the team's call.
- **Hindi 1.75 L and ₹1.2 Lakh.** Only the full number is accepted (एक लाख पचहत्तर हज़ार). It is accepted for 9 of
  23 scaled decimals.
- **Emails.** The gold says the domain as a word (irctc, sbi) where the renderer spells it out (I R C T C), and some
  readings need "at the rate".

## Merge of tagger-interim (29 Nov)

`tagger-interim` makes the m_ind tagger and the span renderer (`frontend/renderer`) the final system, moves the shared
half of the regex frontend (rule book, verbalisers, tables, parse) to `frontend/common/reading`, and removes the regex
renderer (its routing and `render`). The edits on this branch to rules, verbalisers and tables follow the move.

The span renderer reads numbers with the shared verbalisers and tables, so the Hindi and Tamil fixes above also reach the
final system. `hi_ta_decode.py` now runs the span renderer on gold tags (the bench's `spans@decode`). Validation, tip of
`tagger-interim` -> merged: hi-en 97.3% -> 97.6% (MONEY 93.6 -> 95.0), ta-en 94.5% -> 95.4% (MONEY 89.3 -> 94.0). That is
11 facts fixed (88 अठासी, Tamil X1 / X3 thousand and பதினொரு லட்சம், Chinese yuan / Japanese yen, rupee-first before a
glued scale), none broken. The decimal-crore and foreign-million fixes are in the old rule book's MONEY readers, which
the span renderer does not use.

79 is back to उनासी. The span renderer's rule-book examples pin that spelling, the validation gold is split (उन्यासी 4
facts, उनासी 2), and the change moves no span-renderer fact.

Telugu: the generated rules stay in `frontend/common/reading/rules/te`. The span renderer has no Telugu rules, and the
study scripts that render Telugu (`telugu_eval`, `telugu_classes score / score10 / silver`) called the removed regex
`render`, so they do not run after the merge. The Telugu results above were measured before it.

## Telugu in the span renderer (29 Nov)

The merge with `tagger-interim` left the Telugu rules in the old rule book, which no renderer reads. They now reach the
final system. `telugu_spans.py` reads the decisions the old rule book compiled and writes them in the span renderer's
format, as `frontend/renderer/rules/te/`. Those decisions are the sheet's words and cues, the context module's decided
flags, the generated reader cases, the answer-derived number core and the te columns of the tables. The Telugu files
are `language.star` (lexicons, terms, readers) and `functions.py`, and `te` is added to `index.star`. Before writing,
the translator checks that each decision it needs is still in the compiled rules, so a recompile with different votes
stops it rather than letting it write readings the answers no longer support. Every Telugu word comes from those
sources. Kinds the answers did not decide are read in English: decades, durations, rates, handles, URLs, versions and
letters.

| Decision (round) | In the span renderer |
|---|---|
| number core, x.5 idiom (1-5) | `number`: the core for integers, quantities for decimals |
| rupees after the number, combining (5); paise (6, 11); crore (5) | `amount`; a written rupee word is said as written (M6) and not doubled |
| a Telugu scale word with an ending stays (5); million / billion as words (6 lexical) | `scale_as` and the `scale_word` lexicon stems |
| clock and time cases (1-6) | copied from the generated readers (the span values share h, m, ap); a written clock word is said after |
| dates day first, ordinal days, 1xxx years, year ranges (6, 10, 11) | `date`, `year`, `fy` |
| weekday names and ranges with the closer (6, 12, 14, register) | `weekday`, `range` |
| a 'to' amount range closes with వరకు (9) | `range` |
| codes with Telugu digits and letter names, + said (6, 12); USSD in English (11) | `code`, with `reads_codes = True` |
| percent, ordinals, fractions, scores (7, 10) | `measure`, `ordinal`, `fraction`, `score` |
| a final scale form before a Telugu word combines (5) | `tidy` hook |

Engine changes, all for Telugu script only. The span renderer hard-coded Devanagari and Tamil in seven places: the
language codes, the tag patterns, the digit sweep, glued endings, the grammar's `char_class` (without it a Telugu vowel
sign split a word), script detection and the native-currency check. A language that declares `reads_codes` reads PHONE
and ID spans in its own words: the book loader already accepted the field, but nothing used it. The Hindi and Tamil
validation outputs are byte-identical (0 of 1,994 changed), and 386 tests pass.

The Telugu evaluation now runs on the span renderer through `te_render.py`, an adapter that takes the study's whole-span
labels and returns the reading without language tags. It matches the regex renderer's results:

| Check (value kept and clean) | regex renderer | span renderer |
|---|---|---|
| held-out amounts | 202 / 205 | 202 / 205 |
| held-out times | 98% | 97% |
| dates, years (classes) | 95%, 100% | 95%, 100% |
| designed held-out, rounds 10-14 | as before | as before (fractions in Telugu script 2 / 6, was 3 / 6) |
| silver test, rounds 8 and 13 (ours = silver) | as before | as before |
| phones, codes read in Telugu | 0% (the old hook ran after the measure) | 100%, 92% |

The one held-out time lost is an hour count (`1,20,23,81,302 గంటలు`) that the study labels as a clock time. A tagger
would label it as a number, and the time grammar rightly rejects it.

## Telugu end to end with the final tagger; round 17 (gap words) (29 Nov)

**End to end.** The final system's tagger (m_ind), which was never trained on Telugu, tagged the sentences of the 296
held-out real-text forms (`tagger_te.py`; a cluster GPU job of 43 s). It ran with the pair `ta-en`, its only Dravidian
pair. A native label in a Telugu reply is read as Telugu. Each tagged sentence was then rendered by the span renderer
with the questionnaire's Telugu rules. The tagger puts a span on every form. Before round 17, 96.0% of amounts and
94.7% of times were said exactly as the rules say them alone.

**Round 17.** About half the misses came from written words the tagger's spans hold and the grammar does not read. The
largest group was నుంచి, a frequent written form of the agreed range joiner నుండి that no answer ever used, inside amount
ranges. `telugu_gaps.py` collects such words from the dev sentences (round 3's asked half), using only the 188 of 295
dev sentences that contain no held-out form, since the same news sentence often gave forms to both halves. It keeps
words seen in at least two spans: 18 here. Each word becomes a multiple-choice question with one dev example. The
options are: range from, range up to, rupees, scale word, hours, unit, letter name, none. The five models answered
(Sarvam-M, Gemma-4-E4B and Qwen3.8-27B on the cluster, 0.21 GPU-h; Gemma-4-31B and DeepSeek-V3.2 through an API,
$0.01). Each model gets one vote, its majority over the greedy answer and the samples, and the usual rule decides.

| Words | Votes | Use |
|---|---|---|
| నుంచి | range from 5 : 0 | added to the `range_joiner` lexicon (recognised; the range is said with the agreed నుండి) |
| టన్నుల, మెట్రిక్, మీటర్, సెంటీమీటర్లు, నిమిషాల, కిలోమీటర్ల, లీటర్ల, అంగుళాల | unit 5 : 0 | recorded; spans holding them are already read as written |
| పి, ఎమ్, ఎస్, ఎఫ్, ఓ, సి, ఎం | letter name 5 : 0 | recorded; said as written |
| న; నిముషాలకు | none 3 / 2 : 1 : 1; unit 3 : 2 (not decided) | none |

On the held-out sentences, end to end (same tagger labels; value kept = the form's numbers read back from the spans that
hold it, with telugu_eval's checker):

| | before round 17 | after |
|---|---|---|
| amounts: value kept | 95.0% | **98.0%** |
| amounts: said as the rules say them alone | 96.0% | 97.0% |
| times: value kept / said as alone / no digit left | 97.9% / 96.8% / 100% | the same |

The four ranges written with నుంచి now parse as ranges and keep both values, where the fallback had read `10,400` as
two numbers. They still differ from the stand-alone reference in one word, because the range reader says the agreed
joiner. The study's other Telugu checks are unchanged. The Hindi and Tamil outputs are byte-identical, and 386 tests
pass. An engine fix along the way: a span the tagger gave only punctuation (a lone `(` tagged as a date) read to
nothing and crashed the reply. It now falls back to the baseline reading.

## Hindi and Tamil in the span renderer: carried cues, a gap round that found nothing, two conventions (29 Nov)

The Telugu work changed no Hindi or Tamil output. This round turns the same methods on the two scored pairs, in the
final system (m_ind and the span renderer). It is measured on validation with gold tags (decode) and end to end with
m_ind's labels from the 28 Nov benchmark run (`hi_ta_decode.py --labels`, text verdict over facts).

1. **Carried cues.** The questionnaire's 28 Nov decisions for the removed regex renderer had not reached the span
   renderer: eight romanised rupee spellings and `bajhe` / `baj` for Hindi, `rupa` / `rps` for Tamil.
   `gaps.py write` now generates `rules/<hi|ta>/questionnaire.star` with them, and the hand-written files are untouched.
   Validation: 1 fact fixed (`8 bajhe`), none broken. Real chat text misspells more than this set does.
2. **Gap round (round 18).** m_ind tagged the dev-R tune replies (923; 37 s of GPU). Words inside fact spans that no
   lexicon knows were collected for the models. There were none in Hindi and 3 in Tamil (நேரம், `days-ல`, `DATE-க்கு`),
   and none of the three is a lexicon word. dev-R is the set the span renderer was tuned on, so its written forms are
   covered. No questions were asked.
3. **Two conventions from the validation gold**, which the old-renderer analysis found earlier the same day and the
   span renderer did not have:
   - **Hindi scaled decimals as written.** Across the 23 scaled decimals, the gold accepts the written decimal for 19
     (digits and trailing zeros as written: `1986.80 करोड़` -> `... दशमलव आठ शून्य करोड़`), the idiom for 15 and whole
     rupees (the span renderer's convention) for 9. Halves below 10 keep the idiom. Tamil goes the other way: whole
     rupees 7 of 11, the written decimal 1. Tamil therefore keeps whole rupees.
   - **Foreign amounts of a million or more in millions** (English and Tamil readers; gold 4 of 4 English, 3 of 4 Tamil).

| validation, facts, strict text | before (with the cues) | after |
|---|---|---|
| decode (gold tags) hi-en / ta-en | 97.7% / 95.4% | **98.1% / 95.8%** (11 fixed, 2 broken) |
| end to end (m_ind) hi-en / ta-en | 96.4% / 92.9% | **97.0% / 92.9%** (7 fixed, 1 broken) |

The broken facts (`1.75 L`, `₹1.2 Lakh`) are two of the gold's whole-rupees-only amounts. The million rule does not
show end to end because the tagger labels those Turkish-lira spans differently. One rule-book example pinned the old
Hindi convention (`3.25 lakh rupaye` -> `तीन लाख पच्चीस हज़ार रुपये`). It now expects `तीन दशमलव दो पाँच लाख रुपये`.
386 tests pass. The campaign tool accepts the high queue (user-approved, cost factor 2.5).

Where the remaining end-to-end misses are (validation): hi-en 35, of which the tagger causes 15 (`raat 10 baje` x7,
amounts, handles) and the renderer or the gold's conventions 20 (e-mail domains, ranges, IDs). ta-en 66, of which the
tagger causes 25 (dates and times 15, foreign amounts 8) and the renderer or the gold 41 (numeric dates 19, the gold
itself inconsistent).

**Correction (29 Nov, team decision).** The Hindi scaled-decimal change above is reverted. ₹3.25 lakh is said
"तीन लाख पच्चीस हज़ार रुपये" (whole rupees), as the span renderer's convention had it, not "तीन दशमलव दो पाँच लाख रुपये".
The gold count measured how often the validation gold lists each reading, not how people say the amount. Where the gold
lacks the whole-rupees reading of a correct amount, the gold is incomplete. That is a curation question (a patch with a
`why`), not a reason to change the reading. `hi/money.star`, `hi/functions.py` and the `3.25 lakh` example are byte-identical
to `tagger-interim` again, and the old rule book's Hindi amount reader is back to `quantity(v)[0]`. The carried cues gain the
second-round spellings `ruppes` and `rupye`. Validation now: decode hi-en 97.7% / ta-en 95.8% (the four Turkish-lira
millions fixed, none broken), end to end 96.4% / 92.9%. 386 tests pass.

## Hindi and Tamil: renderer errors fixed (29 Nov, after merging main)

Measured with the bench's own setup: the P1 planner in front of the span renderer, and end to end with m_ind's labels and
the 28 Nov run's transliterations (`hi_ta_decode.py --labels ... --xlit ...`; without IndicXlit, `raat` stayed Latin and
counted as a miss). Of the end-to-end misses, the tagger causes most: a wrong class, a split or merged span, the wrong
language. The v7 tagger targets those, so they are left. The renderer's own misses were sorted into three groups:
conventions the gold disagrees with itself about (left), gold problems (left; see the curation notes), and real reading
errors, fixed here:

| Written | Was | Now | Fix |
|---|---|---|---|
| `192.168.1.1` (hi, ta) | one hundred ninety two one hundred sixty eight one one | one nine two dot one six eight dot one dot one | ID rule `ipv4`, reader `ip` (`codes.say_ip`) |
| `காலை மணி 9` | காலை மணி ஒன்பதாம் தேதி (a date) | காலை ஒன்பது மணி | TIME rule `cue_first` (the clock word before the hour) |
| `25.000 யூரோக்களுக்கு` | இருபத்தைந்து (25) | இருபத்தைந்தாயிரம் | `thousands_dots` before `currency_after` (the first parse is read) |
| `4 lakh 50 Thousand` | चार lakh पचास Thousand | चार लाख पचास हज़ार रुपये | MONEY rule `scale_compound` (no currency written) |
| `1.5/2 lakhs` | एक पाँच दो lakhs | डेढ़ से दो लाख | RANGE rule `slash_scaled` |
| `1940கள் முதல் 1960கள் வரை` | ...நாற்பது கள் ... | ...நாற்பதுகள் முதல் ...அறுபதுகள் வரை | lexicon `decade_suffix` (கள்), `range_of` DECADE |
| `22.06.2025 தேதியில` | ஜூன் இருபத்திரண்டாம் தேதி இரண்டாயிரத்து இருபத்தைந்து தேதியில | இரண்டாயிரத்து இருபத்தைந்து ஜூன் இருபத்திரண்டாம் தேதியில | the trim link gives the reader the words next to what it reads, so the Tamil date reader's own rule for a written date noun (year first, the written noun closes the date) applies |

Validation (facts, strict text): decode hi-en 97.7% -> 97.9%, ta-en 95.8% -> 95.8% (8 fixed, 4 broken); end to end hi-en
97.0% -> 97.2%, ta-en 92.9% -> 92.8% (5 fixed, 4 broken). The four broken are Tamil numeric dates followed by a written date
noun (`17-09-25 ... தேதிக்குள்ள`, `27.02.2026`, `12/03/2026` twice). They passed before only because the doubled noun
contains the month-first reading. The gold lists the month-first order for these four but the year-first order for another
(`02-09-26`). That is a curation question, not a reason to say தேதி twice. 395 tests pass (the 3 failures are on main too:
a stale system count in `test_registry_levels`, `soundfile` missing here). The Telugu end-to-end check is unchanged.

## Real chat text: a sweep of 32,936 written forms (29 Nov)

`corpus_sweep.py` reads every amount and time form harvested from the real tagging pool. These are Hindi-English and
Tamil-English chat and service text, not the eval sets, so nothing here tunes on validation or test. Each form goes
through the final system's entry point as one tagged span. It is checked without gold: is the value said (the p3 value
checker, for forms its parser reads), is any digit left, and which chain link read it. Failures are weighted by how often
the form occurs. Some failures are checker artifacts: it does not read मिलियन, பில்லியன், Tamil ordinal days or पैसे. The
written-form gaps were:

| Shape (occurrences) | Was | Fix |
|---|---|---|
| bare amount + `/-` (`49,750/-`, `1,00,000/-`; 341) | `उनचास सात सौ पचास` (split at the comma) | MONEY `slash_dash`: a `/-` amount is rupees |
| scale + `/-` (`78 Cr/-`, `92 Lakh/-`; ~150) | `अठहत्तर रुपये Cr -` (crore lost) | `scale_only` takes a glued `/-` |
| `₹47 l` (~38) | `सैंतालीस रुपये l` (lakh lost) | `currency_l_apart`: after a currency a spaced l is lakh (alone it may be litres) |
| `88 cr. rupees`, `6crs` (~31) | crore lost | scale words `cr.`, `crs`, `crs.` |
| `6 bajey` (11) | `छह तारीख bajey` (a date) | Hindi clock word `bajey` (in the removed regex renderer's cue list) |

| real forms (weighted) | value lost before | after | any problem before | after |
|---|---|---|---|---|
| hi-en amounts | 2.4% | 0.7% | 2.4% | 0.6% |
| ta-en amounts | 4.8% | 2.0% | 4.4% | 1.8% |

696 forms fixed (764 occurrences), none broken. No validation output changes, because these written forms do not occur
in the eval sets. 398 tests pass, the three new rule-book examples included.

**All classes, real text** (`corpus_sweep.py --pool`: every fact span in the Gemma-labelled tagging pool's held-out
splits, dev / test_in / test_b / test_c, about 25k rows, none trained on, read alone). Many flags are label or checker
artifacts: bare years tagged DATETIME, Bible verses tagged ID, handles tagged EMAIL. Two errors were real, and both are
fixed:
- **The fallback lost decimal points and number groups.** `64.552 किलोमीटर` was read चौंसठ पाँच सौ बावन, `1.5x` ஒன்று ஐந்து
  X, and `27,067` digit by digit. The baseline now keeps a decimal or a grouped number whole, so the digit sweep reads
  it with its point and groups. The fix applies to every language. Telugu end-to-end amounts with their value kept rose
  98.0% -> 98.5%.
- **Tamil years dropped or mangled the words written with them.** `2019ஆம் ஆண்டு` was read as the bare year, and
  `2015ஆம்` as `...பதினைந்துஆம்`. The YEAR rule now keeps an ordinal ending and the word after the year. The Tamil year
  reader says `இரண்டாயிரத்துப் பத்தொன்பதாம் ஆண்டு`, or the year then ஆண்டு. Hindi and English year readers are
  unchanged.
Validation: no fact broken, 1 more fixed end to end (hi-en 97.3%). 399 tests pass.

## The hand-written hard set (`hard_v1`): night times, noon, bracketed area codes, wrapped hours (29 Nov)

An attack set of 26 replies written by Claude (13 hi-en, 13 ta-en; slice `hard_v1`, written in the gold-attack worktree with
`eval/handwritten/attack.py`) holds forms where the span renderer was wrong even with gold tags. It is scored with
`hi_ta_decode.py --file .../hard/final.jsonl --others` (the bench's planner + span renderer, facts and other spans,
strict text verdict). Before: facts hi-en 48.6%, ta-en 57.6%, other MEASURE spans 53.8% each. After: every fact and every
other span right (35/35 hi-en facts, 33/33 ta-en, 26/26 MEASURE).

| Written | Was | Now | Fix |
|---|---|---|---|
| `raat 2 baje`, `இரவு 2 மணிக்கு`, `raat 12:30 baje` | दोपहर दो बजे, மதியம் இரண்டு மணிக்கு | रात दो बजे, இரவு இரண்டு மணிக்கு | `period_words.tsv` gets a `part` column; a night word makes 12 and 1-4 am; a part written inside the span is said as written (`time()` keeps `part`; readers `part_word` / `part_ta`) |
| `raat 1 baje se subah 5 baje`, `இரவு 1 மணி முதல் காலை 5 மணி` | सुबह / மதியம் for both ends | रात एक बजे से सुबह पाँच बजे | a Hindi `part` reader; a time range says the part once only when both ends share it |
| `12 noon`, `12 midnight` | बारह तारीख noon (a date) | दोपहर बारह बजे, இரவு பன்னிரண்டு மணி, twelve noon | `noon` / `midnight` are period words; a written part cues an hour (`hour_cued`) |
| `(022) 2683 4410`, `+1 (415) 555-0132`, `(0422) 254 7781-க்கு` | cardinals (two thousand six hundred …) | zero two two, two six eight three, … | the span keeps a leading `(` when the grammar reads it; `area_code` takes a country code |
| `10 se 2`, `9 se 1`, `Mon-Fri 9-6` | दस S E दो, नौ छह | दस से दो, नौ से छह, ஒன்பது முதல் ஆறு | RANGE `hours_wrapped`: a falling pair of clock hours (a dash only from 7 on; `3-1` stays a score) |
| `3rd-5th March` | तीसरा से पाँचवां March | तीन से पाँच मार्च, மார்ச் மூன்று முதல் ஐந்து | RANGE `day_to_date`: an ordinal day takes the month of the date after it |
| `2025-12-05T02:30` | दो हज़ार पच्चीस बारह शून्य पाँच T … | पाँच दिसंबर दो हज़ार पच्चीस रात ढाई बजे | DATETIME `iso_timestamp` (24-hour time: below 12 is am) |
| `52.3s`, `8.5s`; `55"`; `60K IU`; `6:27/km`; `4K TV` | fifty two point three S; fifty five"; sixty kilometres IU; six twenty seven K M; four kilometres | … seconds; fifty five inches; sixty thousand I U; six minutes twenty seven seconds per kilometre; four K | narrow MEASURE rules: `s` glued to a decimal (not `5s`), `"` glued to a number in a MEASURE span, unit `IU`, a pace, `K` before a screen word (English) |

Probing variants outside the set found two more errors, both fixed:
- **`raat 11 se 1 baje` read the second end as afternoon.** When only the first end has a written part, the range now
  crosses midnight rather than noon. The reading is रात ग्यारह से एक बजे तक.
- **Tamil ranges with a part on both ends and `வரை` inside the span were garbled.** For example, `காலை 9 முதல் மாலை 6
  வரை` came out with `காலை இரவு ஒன்பது …`. `read_span` no longer splits a period word off the front of a span.

Unchanged elsewhere:
- **Eval sets:** validation and dev-R facts and other spans, with gold tags and end to end with the final tagger's
  labels: 0 verdicts change.
- **Real text:** in the sweep (32,936 forms), only `12 noon` changes, now दोपहर बारह बजे. The all-class pool sweep
  (10,313 spans) has no reading change.
- **Telugu:** four generated `noon` time forms now say పి ఎం where they kept the English word noon. Telugu has no agreed
  word for noon.
- **Tests:** 758 pass. The 5 failures in `eval/tests/test_runner.py` (a stale registry count, `soundfile` missing) and
  the `No.` case of `test_short_forms.py` fail at HEAD too.

## Codes in the reply's language; Tamil case endings in the scorer (29 Nov)

**Convention.** On 29 Nov the user decided how Hindi and Tamil replies say codes and phone numbers: with their own digit
words, as Telugu already did. `hame 742625 pr jaana hai` is now `सात चार दो छह दो पाँच`, not "seven four two six two
five", and a Tamil reply says `ஏழு நான்கு இரண்டு ஆறு இரண்டு ஐந்து`. Appendix B allows both: for IDs, "Digits one at a
time or in natural groups of two, in either language". The pieces:
- `reads_codes = ["code"]` for hi and ta. Only the code value kind switches. A weekday range, a handle, an IP, a version
  or a URL in an ID span stays English.
- `codes.say_code(..., lang)`. Digits use the language's words, `+` is प्लस / பிளஸ், and letters stay Latin letter names,
  as the eval gold writes them in all 331 native readings of alphanumeric codes.
- Some codes stay English: USSD (`*121#`), number-like codes (`Section 498A`, `S24`) and `x/y` house numbers. A `#`
  code is "number", then native digits. A code span that comes out in English stays an English item, so a Tamil ending
  is not glued to it.
- Tamil sandhi: a word ending in short u drops it before a vowel ending, so `ஒன்று`+`ஐ` → `ஒன்றை`, `ஐந்து`+`ஓட` →
  `ஐந்தோட`, and `ஒரு`+`ஐ` → `ஒன்றை`. `-ம்`+`ஓட` is now `த்தோட` (it was `த்தஓட`).

**Scorer (`eval/scoring/text.py`, the user's call).** A Tamil code now fuses a case ending onto its last digit word
(`… இரண்டு ஒன்றுக்கு`, `… பூஜ்யத்தை`). The strict verdict did not accept this, because inside PHONE / ID / EMAIL a
digit word is folded to a digit and an inflected one was not. Tamil validation fell from 95.8% to 87.1%, although the
readings were right. Two fixes:
- **Digit words with an ending.** `_uncased` now maps a Tamil digit word with an ending from a closed list to the digit
  word. The list covers `-ல`, `-க்கு`, `-க்கான`, `-ஐ`, `-ஓட`, `-த்துக்கு`, `-த்தை` and others, so `ஆறுதல்` is not
  read as 6.
- **The last word of a reading.** It also accepts the `-ம்` → `-த்து` sandhi (`நிமிடம்` → `நிமிடத்துக்கு`, the misses
  noted in the tagger report) and the u-drop (`மூன்று` → `மூன்றை`).

The spelling `ப்ளஸ்` is folded to `பிளஸ்`.

| strict facts | old scorer, English codes (HEAD) | new scorer, English codes | new scorer, native codes |
|---|---|---|---|
| validation decode hi-en / ta-en | 97.9 / 95.8 | 97.9 / 96.1 | 97.9 / 96.2 |
| dev-R decode hi-en / ta-en | 97.1 / 90.5 | 97.1 / 91.7 | 97.2 / 91.8 |
| validation end to end (final tagger) | 97.6 / 94.4 | 97.6 / 94.9 | 97.6 / 95.0 |
| dev-R end to end | 95.6 / 90.0 | 95.6 / 90.7 | 95.6 / 90.8 |

- **Scorer gains on HEAD.** All the gains from the scorer change alone are Tamil replies saying `…நிமிடத்துக்கு` where
  the gold lists `…நிமிடம்`.
- **Native codes.** Under the new scorer they lose one span: an "other", `GLSV MK-3`, whose gold wants English "three".
- **Hard set.** `hard_v1` stays at 100% / 100%.
- **Telugu** is unchanged.
- **Real-text pool sweep.** It has no new problem: 2,741 hi-en and 100 ta-en code spans change, and 4 Tamil `-ஐ` forms
  gain the sandhi.
- **Tests.** The four hi-en vehicle-number values in `test_values_v7.py` now expect Hindi digits; still digit by digit
  after the letters.

## langgen: one questionnaire pipeline for any language (29-30 Nov)

The Telugu rounds' code (`telugu*.py`, about 4,300 lines) was Telugu's own: its script, its words and repairs, and the
old regex rule book. `eval/experiments/questionnaire/langgen/` is the same idea written once for every language:
- the inputs are a spec of Unicode facts and the same designed questions for every language;
- every check, decision and the number-core induction carry no knowledge of a particular language;
- the emitter writes a span-renderer language folder directly;
- the engine reads a variant rules root (`RIME_RENDERER_RULES`).

Round 1 built Hindi, Tamil, Telugu and Kannada with the same code. Hindi and Tamil are built blind (the hand rules are
never read) and scored on validation in place of the hand rules:
- Hindi **95.8%** (hand 97.9);
- Tamil **83.6%** (hand 96.2).

Both pass the pre-registered 75%. Results, the protocol notes and what the round found are in `langgen/README.md`. The
renderer change: one table of Indic scripts (`frontend/renderer/scripts.py`) replaces 8 hard-coded ranges, with outputs
byte-identical on validation and dev-R.
