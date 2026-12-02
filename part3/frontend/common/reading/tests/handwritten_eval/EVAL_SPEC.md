> **OBSOLETE (2026-11-03).** This spec and the 500 replies in this folder use the old p3 markup and writer-chosen `.hi`/`.en` tags, and were written by LLM agents. Current labels and data: `docs/components/dataset_generation.md` "Current vs obsolete". Kept for provenance and old results only. Still read by `eval/generator/select_seeds.py` and the written_form study (`eval/experiments/written_form/build.py`).

# Writing EVALUATION replies for the Part 3 text frontend

We are testing a system that makes a text-to-speech voice read raw voice-agent text correctly: Hinglish typed in
Latin letters, Tamil–English, amounts, dates, times, IDs and names. You write **realistic agent replies** with every
word and fact annotated, so we can score the system automatically. This is a **test set**: it must look like real
traffic, not like training data. Write freely and naturally; surprise us.

Read `data/TAXONOMY.md` (in your working folder) first (domains, scenarios, speech acts, registers, collision words, fact
formats). Cover **your assigned slice** broadly.

## Output
One JSON object per line (JSONL), UTF-8, written to the file path you are given:

```json
{"pair": "hi-en", "domain": "D13", "scenario": "PNR status", "act": "information", "register": "casual",
 "tags": ["multi-fact", "collision:to"],
 "markup": "<Sunil|सुनील> ji, aapka [PNR] {8204417765|id} [confirm] ho gaya, [train] {12 Dec|date.hi} ko {6:30 baje|time.hi} niklegi, to [platform] {4|num.en} pe aa jaiye.",
 "hi": ["जी", "आपका", "हो", "गया", "को", "निकलेगी", "तो", "पे", "आ", "जाइए"]}
```

* `pair`: `hi-en` or `ta-en`.
* `domain`: D-code or H-code from the taxonomy. `scenario`, `act`, `register`: short free text.
* `tags`: what this item tests, e.g. `collision:the`, `collision:main`, `sms`, `caps`, `lowercase`, `no-punct`,
  `multi-fact`, `24h-time`, `am-pm`, `western-commas`, `crore`, `lakh`, `decimal`, `masked-account`, `email`, `upi`,
  `vehicle`, `name-variant`, `title`, `ta-suffix`, `english-dominant`, `formal`, `question`.
* `markup`: the reply, **at most 40 words**, with **at least one** amount, date, time, ID or name. Most should have 1–3
  facts; some should have 4.
* `hi`: **only for hi-en**. The Devanagari spelling of every plain (unbracketed) Latin word, **in order**, one per
  entry, **no punctuation**, correct for the meaning in context (`main` → मैं "I" / में "in", `the` → थे, `to` → तो,
  `hi` → ही, `pe` → पे, `par` → पर, `h`/`he`/`hai` → है, `nhi` → नहीं). Omit for ta-en.

## Markup rules
| Write | Meaning |
|---|---|
| plain Latin words (hi-en) | romanised **Hindi** words, spelled as people really type |
| plain Tamil-script words (ta-en) | **Tamil** words |
| `[english words]` | **English** words in Latin letters. Every English-origin word goes here, even common loanwords (`[account]`, `[sir]`, `[please]`, `[okay]`, `[number]`). |
| `[meeting]-ல` | (ta-en) English stem + Tamil suffix |
| `{raw text\|type.lang}` | a **fact**, exactly as it appears in the raw text. `type` is one of `amt` `date` `time` `num` `pct` `id` `upi`. Number-like types (`amt date time num pct`) need `.hi` or `.en`: the language a bilingual agent would naturally read it in. **In ta-en always use `.en`.** `id` and `upi` take no language. |
| `<Name as written\|native spelling>` | a **person's name**, with its spelling in Devanagari (hi-en) or Tamil script (ta-en): `<Laxmi Iyer\|लक्ष्मी अय्यर>`, `<Karthick\|கார்த்திக்>`, `<கார்த்திக்\|கார்த்திக்>` |
| `^Mr.^` `^Dr^` `^Mrs.^` `^Ms.^` | a title abbreviation (only these four) |

### Fact formats that parse (write the raw exactly like one of these)
* `amt`: `₹4,500` `Rs. 4500` `Rs 4,500/-` `INR 4500` `4500 rupees` `₹4.5k` `₹2.5 cr` `2.5 crore` `₹3.5 lakh` `1.75 L`
  `12 lac` `₹1,20,000` `120,000` `₹499.00` `₹ 99`. The currency symbol/word and the scale word are **inside** the braces.
* `date`: `15/08/2025` `15-08-25` `15.08.2025` `05/11` `15 Aug` `Aug 15` `15th August` `1st Jan 2026` `August 15, 2026`.
  A bare day (`3rd`) or weekday is not a date fact.
* `time`: `4:30` `4.30` `4:30 PM` `4 pm` `10am` `16:30` `16:30 hrs` `9 baje` `4.30 baje` (`baje` inside the braces).
* `num`: an integer or decimal count, `2`, `24`, `1.5`. The unit goes outside: `{3|num.en} [GB]`, `{2|num.hi} din`.
  No ranges like `2-3`; write `{2|num.hi} se {3|num.hi} din`.
* `pct`: `7.25%` `18 %` `12 percent`.
* `id`: digits and capital letters, optionally with spaces/hyphens/`+91`/`#`: `482913` `4521873690` `+91 98765 43210`
  `98765-43210` `MH 12 AB 1234` `OD-45123987` `XXXX4521` `ABCPS1234F` `SBIN0001234` `6E-2134` `#TKT8841`.
* `upi`: `rahul.sharma@oksbi` `priya99@ybl` `meena.k@gmail.com`.

**Never write digits, ₹, % or @ outside a fact.** Never put a fact or name inside `[...]`.

## What makes a good test item
* **Realistic and varied**: what an LLM voice agent or a human call-centre agent would actually send. Different from
  each other in structure, length, and where the facts sit.
* **Hard cases on purpose** (about a third of your items): collision words in both senses (`woh log the` vs `[the bus]`;
  `main aata hoon` vs `[main road]`; `bas` vs `[bus]`; `to` vs `[to]`), facts right after collision words, ALL CAPS,
  lowercase, SMS shorthand (`pls`, `thx`, `h`, `nhi`, `kr`), missing punctuation, unusual but valid fact formats,
  several facts in one sentence, names with non-obvious romanisation (`Laxmi`, `Sreya`, `Karthick`, `Ashwini`), titles.
* Hindi–English replies are in **Latin script** (romanised Hindi + English). Tamil–English replies are in **Tamil script
  with English words in Latin**, often with Tamil suffixes on English words.
* Use many **different names** (not just Rahul/Priya), including surnames.

## Check your work (required)
Run the validator, fix every reported line, and re-run until it prints `0 invalid`:
```
python3 validate.py eval YOUR_FILE.jsonl     # in your working folder
```
