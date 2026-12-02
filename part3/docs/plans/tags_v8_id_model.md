# ID.model: product, model and medicine numbers (planner value in v7, proposed tagger value for v8)

**Status (29 Nov).** The v7 schema is frozen, and B_s4's ID head knows only `default`, `as_number` and `address`. So `ID.model` is
assigned by the P1 planner (decision D14, `frontend/planner/plan.py: _model`). The renderer reads it like any other context
value (`spans.py` accepts any `~value`). No label set changed and no model was retrained. If a v8 tagger is trained, this
page is the value's definition and gate.

## The problem

A number that is part of a name is said as the name is said, in English, whatever the reply's language:

| written | said | today without the value |
|---|---|---|
| iPhone 15 | iPhone fifteen | iPhone पंद्रह (CARDINAL, Hindi) |
| Galaxy S24 Ultra | Galaxy S twenty four ultra | S two four (ID, digit by digit) |
| Dolo 650 | Dolo six fifty | Dolo छह सौ पचास |
| Boeing 737-800 | seven thirty seven eight hundred | seven hundred thirty seven to eight hundred (RANGE) |
| A320neo | A three twenty neo | A three two zero neo |

The tagger has no class for this. Product, model and medicine names have no tag in the Part 3 problem statement. The
spans come out as CARDINAL (the number read in the reply's language), ID (digit by digit) or RANGE (`737-800`).

## Definition (for `DEFINE["ID"]`)

> `model`: a number (with its letters) that is part of a product, model, vehicle, aircraft or medicine name, said the way
> the name is said, in English: up to two digits as a number, three digits in pairs, four as two pairs. 'iPhone 15',
> 'Galaxy S24', 'Redmi Note 13 Pro+', 'Dolo 650', 'Boeing 737', 'A320neo'. Not a count after the name ('Dolo 650 ki 10
> tablets': 10 is CARDINAL), not a year, not a label number ('Section 498A', 'coach B2': as_number).

`model` vs `as_number`: as_number is a label number with a head word (seat, coach, gate, Section). It is read as ONE number
in the reply's language and is limited to 1-3 digits. model is part of a name. It is read in English digit pairs, can have
four digits and a suffix word (`Pro`, `Ultra`, `neo`), and can be written `737-800`. `model X200` is listed under as_number
in v7 (`shared/tags_v7.py`); in v8 it moves to model.

## Shape gate (for `allowed`)

The span is
- a glued letters + number word with 2-4 digits and an optional model suffix (`S24`, `S24PLUS`, `A320neo`, `XPS13`), or
- a 1-4 digit number, an optional decimal (`3.5`), an optional `-` and 2-4 digits (`737-800`), an optional glued suffix,

optionally followed by up to two model suffix words (`Pro`, `Plus`, `Max`, `Ultra`, `Lite`, `Mini`, `Neo`, `Prime`, `Air`,
`Note`, `Edge`, `Fold`, `Flip`, `FE`, `SE`, `5G`, `+`). It is not a leading-zero code, not a phone or money span, and not a
piece of a longer code (`MH12 AB 1234`).

## What the planner does now (D14)

It needs one strong cue before rewriting the span as `ID.en~model`:
- a glued model suffix (`S24PLUS`, `A320neo`), or a suffix word after it (`13 Pro`, `S24 Ultra`) with a capitalised name before it,
- a capitalised brand right before it, or two words before with a name between (`Redmi Note 13`), from `cues.BRAND` or a
  CamelCase shape (`iPhone`, `iOS`),
- a medicine form word before a capitalised name (`Tab.`, `Cap.`, `Syrup`, `Inj.` + name + number).

A product word nearby (`cues.PRODUCT`: phone, laptop, flight ...) is recorded in the trace but is never enough alone.
It declines: a count noun right after the number (`10 tablets`, `500 mg`), a label or currency word right before it
(`Section`, `Gate`, `Rs`), a span whose class already reads it (MONEY, DATETIME, PHONE, MEASURE, EMAIL, SCORE, FRACTION,
ORDINAL, NAME), a piece of a longer ID span (`MH12 AB 1234`), a RANGE unless it is hyphenated and after a brand, and a year
(19xx / 20xx) without a model suffix. The cue lists are general vocabulary (`cues.MEDICINE`, `COUNT_NOUN`, `BRAND`,
`MODEL_SUFFIX`, `LABEL_WORDS`, `PRODUCT`). Brand names that are also common words or two-letter codes (`nothing`, `switch`,
`city`, `swift`, `mi`, `lg`, `hp`) are left out.

The renderer: `codes.say_model` (`frontend/renderer/codes.py`) reads the name's letters and numbers in English. The hi / ta
code readers and the te language file read `attr == "model"` with `read_in("en", v)`.

## Results (29 Nov, LOGBOOK)

Validation end to end: facts unchanged (hi 97.56, ta 95.04). `others` hi 89.68 -> 90.17, ta 89.53 -> 89.76; 6 won, 0 lost
(S24PLUS, Pan 40, Redmi Note 13 Pro+, Boeing 737-800 twice, iPhone 15). 8 rows changed, all model names. With gold labels: 4
won, 0 lost. dev-R: no output changed. Validation was read twice. The first diff (AGENTS.md: output diff for front-end
changes) showed false positives (`6 se 8 kg` read as a model, a vehicle number piece after `Swift`, `10 tablets`, `60+`).
The guards above were added for those shapes, using general vocabulary, before the second run.

## For a v8 tagger

- Training data: a v8 needs product, phone, car and medicine scenarios written for it (the domains are in the generator's
  taxonomy), not rows copied from validation.
- The planner's D14 is the fallback. The tagger value would reach names the cue lists miss (an unknown brand), and D14
  would then only fill in where the tagger says `default`.
