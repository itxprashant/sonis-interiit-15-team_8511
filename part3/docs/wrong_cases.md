# Wrong cases

Open spoken-form misses only. Add a case when you find one. **Delete it in the same change as the fix.** No fixed cases stay
here; `docs/LOGBOOK.md` is the history.

## Reproduce

At decode level, from the repo root after `pip install -e .`: labels written by hand, identity transliteration, no tagger.
`labels` has one label per whitespace word: `HI` / `EN` / `TA` for a plain word, `B-<LEAF>.<lang>` / `I-<LEAF>.<lang>` for a
word of a span, where `<LEAF>` is one of the 15 `LEAVES` in `shared/tags_v7.py` and `<lang>` is `en`, `hi` or `ta`. A context
value goes after the language: `B-ID.en~as_number`. The 14-class gold labels (`TAGGER_CLASSES`, `shared/semiotic.py`) are read
too (`render(..., v14=True)`; set on its own when a label is ABBREVIATION).

```python
from frontend.renderer.render import render
raw, pair = "THE INPUT", "hi-en"
labels = ["HI", "B-MONEY.hi", ...]           # one label per word
print(list(zip(raw.split(), labels)))
print(render(raw, labels, pair))             # the spoken text
```

With the runtime tagger instead: bench frontend `spans@decode` / `spans@e2e` on the reply (`eval/runner/README.md`).

A case is fixed when the output matches **want**; then add a golden test if the fix is in the renderer
(`frontend/renderer/tests/`). Every case below was rechecked this way on the span renderer on 2026-12-01, with the fact as one
span of the leaf the **cause** names. Misses of the frozen research systems of 18-19 Nov (joint editor, Qwen controls, Sarvam
role, Tamil readers) are in `docs/archive/wrong_cases_research_2026-11-18.md`, not here.

Inputs with a source id (`naamapadam_hi:…`, `sangraha_ta:…`, `tanglish:…`, `phinc:…`) come from the retrieval research pool,
`dataset_generation/data/retrieval_research/` (`pilot_v1/validation.jsonl` under its ignored `out/`). Their **want** states the
fact to keep, not a reviewed pronunciation. Inputs with an eval id (`balance:…`, `midterm_eval:…`) are eval rows: fix them from
dev-R cases of the same shape, never by tuning on those rows.

## How to add

One case per distinct failure. Same cause, new surface → new case.

| Field | What |
|---|---|
| id | `WC-` + a number never used before (ids are not reused: `git log --all -S 'WC-<n>'`) |
| found | date |
| pair | `hi-en` / `ta-en` |
| input | the reply, or the span with the words around it |
| got | spoken text (or the bad span) |
| want | the reading a listener should write down |
| cause | tagger / renderer / sanitizer / class gap, and the file if known |

## Read right now: do not add

- Hashtags: `#ChennaiFloods` → hashtag Chennai Floods; `#5` → number five; `#PaytmKaro 500` is MONEY.
- URLs: `www.` / `https://` hosts read with "dot" and spelled letters (`www.irctc.co.in` → W W W dot I R C T C dot co dot in).
  Add a case when a URL is left with dots or slashes for the voice.
- Addresses: `4th` / `2nd` / `1st` are ORDINAL; a plain `MG` after a number stays MG; PIN `560001` is read digit by digit;
  `St. Mark's` is Saint. `Flat 14/7` tagged ID reads fourteen by seven (tagged RANGE it reads as 14 July: check what the
  tagger gives before adding a case).

## Open

### Tagger and its context values

| id | found | pair | input | got | want | cause |
|---|---|---|---|---|---|---|
| WC-V1 | 2026-11-19 | hi-en | … Boeing 737-800 mangwaya hai ya phir aapko A320neo chahiye tha … | A three hundred twenty neo | A three twenty neo | `as_number_ok` (`shared/tags_v7.py`, the same as `tags_v6.py`) lets `ID.as_number` through on a 3-digit model number, and `as_number` says the digits as one cardinal. Found with v6 heads; whether `B_s4` gives `as_number` here is not checked |
| WC-V2 | 2026-11-19 | hi-en | Aapka share 2/3 aur profit ratio 3:2 update ho gaya hai. | two by three | two thirds | tagger: the FRACTION tagged SCORE with `SCORE.by`. Gemma gives `by` to about a third of v5_dev SCORE spans, far more than gold (1 of 5 on validation) |
| WC-60 | 2026-11-30 | ta-en | platform எண் 3-க்கு பதிலா 11-ல வரும் (`midterm_eval:ta-en:41`) | பதிலா பதினொன்றாம் தேதில வரும் | பதிலா பதினொன்றுல வரும் | tagger: `11-ல` tagged DATETIME.ta (a platform number read as the 11th). Tagged CARDINAL it reads right |

### Codes and IDs

| id | found | pair | input | got | want | cause |
|---|---|---|---|---|---|---|
| WC-S6 | 2026-11-19 | hi-en / ta-en | Room C-II mein; Ward No. XIV mein (ID.en) | C, I I; XIV left as written | C two; Ward number fourteen | renderer: a Roman numeral is read only as a standalone CARDINAL (`Class XII` reads); hyphenated or ID-tagged forms are spelled or left |
| WC-S12 | 2026-11-19 | hi-en | Pan 40 le lijiye (ID.en); BP 130/85 hai (MEASURE.en) | P A N forty; B P one hundred thirty eighty five | Pan forty; B P one thirty over eighty five | renderer: a head word + number is read as a word only when it is a known prefix; no blood-pressure reading of `a/b` |

### Money

| id | found | pair | input | got | want | cause |
|---|---|---|---|---|---|---|
| WC-5 | 2026-11-18 | hi-en | `4.58 ट्रिलियन डॉलर` (`naamapadam_hi:0783a7698fd4:20:23`) | चार रुपये अट्ठावन पैसे ट्रिलियन डॉलर | 4.58 trillion dollars; no rupees or paise | renderer: `ट्रिलियन` is not a known scale word, so the number is read as rupees and paise (`बिलियन` reads: चार दशमलव पाँच आठ बिलियन डॉलर) |
| WC-16 | 2026-11-18 | hi-en | `5 हजार अरब डालर` (`naamapadam_hi:e85eca4665f4:25:29`) | पाँच हज़ार रुपये अरब डालर | the written scale and the dollar currency; no rupees | renderer: two scale words in a row (`हजार अरब`) are not parsed, so rupees are added; the spelling `डालर` is not a known currency word either (`5 अरब डालर` → पाँच बिलियन रुपये डालर) |
| WC-17 | 2026-11-18 | hi-en | `16, 842 करोड़ रूपये` (`naamapadam_hi:e9a39fc173b5:0:4`) | सोलह आठ सौ बयालीस करोड़ रूपये | सोलह हज़ार आठ सौ बयालीस करोड़ रुपये, or the reply left as written | renderer: a comma group with a space after the comma is read as two numbers |
| WC-21 | 2026-11-18 | ta-en | `3 மில்லியன் 751 ஆயிரம்` (`sangraha_ta:004b1d3c05a0:9:13`) | முப்பத்தேழு லட்சத்து ஐம்பத்தோராயிரம் ரூபாய் | the value with no currency | renderer: MONEY adds rupees to a span with no currency word. The value is right (CARDINAL gives the same words without ரூபாய்) |
| WC-28 | 2026-11-18 | ta-en | `15 doller` (`tanglish:d4690b78c7b9:15:17`) | fifteen rupees doller | fifteen dollars | renderer: a misspelled currency word is not recognised, so rupees are added before it |
| WC-44 | 2026-11-18 | hi-en | `32.70 ररुपये प्रति लीटर` (`naamapadam_hi:eb5fa0f9a3ef:4:8`) | बत्तीस रुपये सत्तर पैसे ररुपये प्रति लीटर | 32.70 per litre with one currency word (the source spelling needs review) | renderer: rupees are added beside a kept, misspelled currency word |
| WC-S8 | 2026-11-19 | ta-en | `3 x ₹2,000` (MONEY.ta); `5 x 2 GB` (MEASURE.en) | மூன்று X இரண்டாயிரம்; five X two G B | three times two thousand rupees; five times two G B | renderer: `x` between numbers is read as the letter X, and in MONEY the rupee sign is then lost |
| WC-S11c | 2026-11-19 | hi-en | `do hazaar rupaye` (`do hazaar` MONEY.hi) | do hazaar rupaye | दो हज़ार रुपये | renderer: romanised Hindi number words in a MONEY span are not read (`do ghante` in MEASURE is) |

### Ranges and references

| id | found | pair | input | got | want | cause |
|---|---|---|---|---|---|---|
| WC-29 | 2026-11-18 | hi-en | `मत्ती 17:14-18` (`naamapadam_hi:917bc8e7185b:1:2`) | मत्ती पाँच बजकर चौदह मिनट से शाम छह बजे तक | Matthew chapter 17, verses 14 to 18 | renderer: a RANGE with a colon is read as clock times; there is no chapter-and-verse reading. Same for WC-32, WC-35, WC-36 |
| WC-32 | 2026-11-18 | ta-en | `தீமோத்தேயு 3:14-17,` (`naamapadam_ta:5859e8678853:3:4`) | … மூன்று மணி பதினான்கு நிமிடம் முதல் மாலை ஐந்து மணி வரை, | chapter 3, verses 14 to 17 | as WC-29 |
| WC-35 | 2026-11-18 | ta-en | `நாளாகமம் 11:17-19` (`naamapadam_ta:a6b49e6811bb:14:15`) | … பதினொரு மணி பதினேழு நிமிடம் முதல் மாலை ஏழு மணி வரை | chapter 11, verses 17 to 19 | as WC-29 |
| WC-36 | 2026-11-18 | ta-en | `மத்தேயு 7:13-23.` (`naamapadam_ta:abbb627335d6:7:8`) | … ஏழு மணி பதின்மூன்று நிமிடம் முதல் இரவு பதினொரு மணி வரை. | chapter 7, verses 13 to 23 | as WC-29. `27:11-26` reads இருபத்தேழுக்கு பதினொன்று இருபத்தாறு |
| WC-31 | 2026-11-18 | hi-en | `5-5 वर्षों` as one RANGE (`naamapadam_hi:f499a789f5b4:23:25`) | पाँच से पाँच वर्षों | पाँच पाँच वर्षों (five years each) | renderer: a repeated number is read as a range when the unit word is inside the span; with the span on `5-5` alone it reads right |
| WC-37 | 2026-11-18 | hi-en | `4-4 ghante` as one RANGE (`phinc:3339fb08bb0c:2:4`) | चार से चार ghante | चार चार ghante | as WC-31 |
| WC-33 | 2026-11-18 | ta-en | `பக்கங்கள் 27-8,` (`naamapadam_ta:6cd51b6829b3:4:5`) | பக்கங்கள் இருபத்தேழு எட்டு, | pages 27 to 28 | renderer: an abbreviated second end is read as a separate number |
| WC-38 | 2026-11-18 | ta-en | `2,3களில்` after Grammar Patterns 1, (`sangraha_ta:2238fd3fca05:5:6`), CARDINAL | இரண்டு மூன்று களில் | two and three with the ending kept on the number | renderer: the list is split but the case ending is left as a word of its own |
| WC-67 | 2026-12-01 | hi-en | `"Gandhi 1869-1948" padhiye` (`1869-1948` RANGE.en or DATETIME.en) | one thousand eight hundred sixty nine to one thousand nine hundred forty eight | eighteen sixty nine to nineteen forty eight | renderer: the ends of an English year range are read as cardinals; a lone year (`Saal 1869`, DATETIME.en) reads eighteen sixty nine |

### Tamil dates and times

| id | found | pair | input | got | want | cause |
|---|---|---|---|---|---|---|
| WC-46 | 2026-11-29 | ta-en | `மார்ச் 11` as one DATETIME span | மார்ச் பதினொன்று | மார்ச் பதினொன்றாம் தேதி | renderer: Tamil month + day read as a cardinal |
| WC-47 | 2026-11-29 | ta-en | `1:45 மணிக்கு` (DATETIME.ta) | ஒரு நாற்பத்தைந்து மணிக்கு | ஒரு மணி நாற்பத்தைந்து நிமிடத்துக்கு | renderer: a Tamil clock time with a glued case suffix |

### Other readings

| id | found | pair | input | got | want | cause |
|---|---|---|---|---|---|---|
| WC-S9 | 2026-11-19 | hi-en | `Exp. date dekhiye` (Exp. SHORT.en); `wc` | Exp date dekhiye | expiry date dekhiye | renderer: ambiguous short forms (Exp. = expiry or experience) are not in `short_forms.tsv`; they need the sentence, not a table (`docs/research/proposed_abbreviations.md`) |
| WC-S11a | 2026-11-19 | hi-en | `Score 87* tha` (CARDINAL.en) | Score eighty seven tha | eighty seven not out | renderer: no reading for a trailing star on a cricket score |
| WC-69 | 2026-12-01 | ta-en | `ticket-க்கு 150 രൂപ extra` (`150 രൂപ` MONEY.ta; v5dev `v5s:ta-en:006279:1`, Gemma wrote rupees in Malayalam) | ticket க்கு நூற்று ஐம்பது ரூபாய் രൂപ extra | ticket க்கு நூற்று ஐம்பது ரூபாய் extra | renderer: MONEY does not know a currency word in a script with no book; it reads the number as rupees and keeps `രൂപ` as the span's ending (until 1 Dec this raised `KeyError: 'ml'`) |

### Names (Latin words inside a NAME span)

Found by the name-path probes (`frontend/experiments/name_path`, 2 Dec): hand labels, IndicXlit (`models/indicxlit_dl`). Since
2 Dec the shipped name path is the name reader (`frontend/common/name_reader.py`, `RIME_NAMES=reader`: the names table, the
gazetteer lexicon and phrases, titles, short forms, acronyms, IndicXlit with a letter guard); the rows below are what it still
misreads (cluster 241861, the probes through the default). `RIME_NAMES=table` is the 1 Dec path. Reproduce with
`python -m frontend.experiments.name_path.probe --xlit-dir models/indicxlit_dl --parts probes` (labels in `probes.py`; its
`current` arm is the default).

| id | found | pair | input | got | want | cause |
|---|---|---|---|---|---|---|
| WC-N11 | 2026-12-02 | ta-en | `Kamal-kku message anuppunga`; `Kumar-oda phone`; `Kamalக்கு message` (NAME.ta) | கமல்kku; குமார்oda; கமல்க்கு | கமலுக்கு; குமாரோட; கமலுக்கு | renderer: the glued Tamil ending is split off (`split_ending`) and kept Latin; the name reader reads the stem (`LiveXlit._name_extras` keys it) but not the ending, and a native ending is glued on without the joining vowel. None in dev-R tune |
| WC-N14 | 2026-12-02 | hi-en | dev-R tune C084 `Address hai Rampur Dt. Meerut.` (C3: B-NAME.hi) | मीरत | मेरठ | name path: an English (colonial) spelling of a place; IndicXlit reads the letters, and the lexicon drops मेरठ: the pair fails the sound test and IndicXlit's readings (मीरट) do not rescue it (Delhi, Mysore, Madras are rescued) |
| WC-N15 | 2026-12-02 | hi-en | dev-R tune D124 `kar do Er. Komal varna connection kat jayega` (C3: `varna` I-NAME.hi) | वर्णा | वरना | tagger span too long (a Hindi word after the name) + name path: IndicXlit's name reading of a plain word. The plain path reads वरना |
| WC-N16 | 2026-12-02 | ta-en | dev-R tune K138b `Anna Salai` (C3: NAME.en) | Anna Salai (Latin) | அண்ணா சாலை | tagger: an Indian place tagged NAME.en stays Latin (`LiveXlit` skips `.en`); C113 and D276 (NAME.ta) read right since the name reader's phrase table |
| WC-N18 | 2026-12-02 | hi-en | `Tata & Sons ka share` (`Tata & Sons` NAME.hi) | टाटा और सोंस | टाटा एंड संस | name path + renderer: `&` inside a NAME span is read as the Hindi conjunction; `Sons` (no names-table entry) goes to IndicXlit top-1 |
| WC-N19 | 2026-12-02 | ta-en | `AIIMS Delhi la appointment` (NAME.ta) | ஏம்ஸ் தில்லி | எய்ம்ஸ் டெல்லி | name path: IndicXlit reads the word form `aims` as ஏம்ஸ்; the gazetteer lexicon gives Delhi Tamil Wikipedia's formal தில்லி (the IndicXlit rescue, round 8) where a reply says டெல்லி. Hindi (एम्स दिल्ली), ICICI, PNB and SBI read right since the name reader |
| WC-N21 | 2026-12-02 | hi-en, ta-en | `RAM se baat karo`; `Customer RAM KUMAR ka order`; `OM Prakash ji aaye`; `SAI Baba temple`; `ANU ka order` (NAME.hi); `JAI kitta call pannunga` (NAME.ta); shouting replies `MERA NAAM ALI HAI AUR ORDER PENDING HAI`, `RAM KUMAR KA ORDER AA GAYA HAI` (NAME.hi) | R A M; R A M कुमार; O M प्रकाश; S A I बाबा; A N U; J A I; A L I | राम; राम कुमार; ओम प्रकाश; साई बाबा; अनु; ஜெய்; अली | planner: D23 (`repair_shapes`, `capitals_no_name`) spells a 2-3 capital first word of a NAME span unless the names table (833 rows) knows it; Ram, Om, Sai, Anu, Jai and Ali are not in it (DEV, RAVI and SITA are, and read right). D23 does not look at shouting (`plain.is_shouting`), so in a reply written all in capitals, where capitals say nothing, it spells any short name outside the table. The sanitizer leaves one or two capital words as written. dev-R tune has no D23 firing either way |
| WC-N24 | 2026-12-02 | hi-en | dev-R tune C112 `ORD-8962507591 PENDING HAI Er. Seema. min ORDER VALUE 700 rupaye HONI CHAHIYE. PLEASE DETAILS VERIFY KAREIN.` (C3 labels, rules only); K018b `ABHI Dr. Surya SE BAAT HO GAYI HAI, PROCEDURE MEIN 2:20 HOURS LAGENGE. UPDATE KE LIYE … PE CALL KAREIN.` (C3 labels; rules only and with L12, job 241683) | PENDING; minimum ORDER VALUE; PLEASE DETAILS VERIFY; PROCEDURE; UPDATE; CALL | pending; minimum order value; please details verify; procedure; update; call | planner + renderer: the shouting verdict (`plain.is_shouting`, over 80 % capitals) is taken on the planner's words (`frontend/renderer/render.py`), so a planner edit (Er. -> Engineer, min -> minimum, Dr. -> Doctor) pushes a shouting reply under the line and its capitals stay as written. Fixed in the scratch fix by keeping the raw reply's verdict (the words the planner wrote are put in capitals in a shouting reply) |
| WC-N25 | 2026-12-02 | hi-en, ta-en | probes, the product name NAME.hi / NAME.ta: `Redmi Note 13 Pro order hua`; `iPhone 15 Pro Max`; `Dr. Reddy's Laboratories`; `OnePlus 12R vaanga` | रेडमी नोटे तेरह पीआरओ; आईफोन पंद्रह पीआरओ मैक्स; Doctor रेड्डयास; ஒனிப்ளஸ் | रेडमी नोट तेरह प्रो; आईफोन पंद्रह प्रो मैक्स; डॉक्टर रेड्डीज़; ஒன்பிளஸ் | (1 Dec path; McDonald's reads right since the name reader, the rest not re-probed) name path: an English word inside a product name (Note, Pro, Plus) goes to IndicXlit top-1 like a person's name (Note read with a final e, Pro spelled out), and `'s` is joined into the word. Marked .en the same spans stay in Latin and read right |
| WC-N26 | 2026-12-02 | hi-en | probes: `José ka order aa gaya` (NAME.hi); `7-Eleven store band hai` (NAME.hi or .en) | जोसे; सात -Eleven | होज़े; सेवन इलेवन | name path: the name reader folds the accent (Café reads right since) and IndicXlit reads `Jose` as an English word, not the Spanish name; in `7-Eleven` the number reader takes the 7 and leaves `-Eleven` |
| WC-N27 | 2026-12-02 | hi-en | dev-R tune C170 `… STATEMENT SECTION MEIN JAIYE AUR AMOUNT KE SAATH Dr MARK CHECK KARIYE. YAHI AAPKA DEBIT AMOUNT HAI.` (C3 labels, `MARK` tagged NAME; default `RIME_SENSE=lora`, cluster job 241683); probe `AMOUNT KE SAATH Dr MARK CHECK KARIYE` | doctor MARK | debit MARK | sense model: L12 overrules the rules (debit, from `amount` and `check`) and reads doctor, likely because the tagger calls MARK a NAME and a capitalised word after Dr reads as a person. With `RIME_SENSE=0` both read debit |
| WC-N28 | 2026-12-02 | hi-en, ta-en | dev-R tune D354 `Dt. wala notice aur Block B-10 plot ka 1/4 share` (hi-en); D361 `case-ல Dt. order படி` (ta-en) (C3 labels; default `RIME_SENSE=lora`, cluster job 241683) | District वाला notice; District order | dated वाला notice; dated order | sense model: L12 overrules the rules (dated) and reads district for a Dt. before a legal-document word (notice, order). With `RIME_SENSE=0` both read dated |
| WC-N29 | 2026-12-02 | hi-en | probe `St. Jude Hospital mein appointment` (NAME.hi); dev-R tune `Jude Hospital` twice | Saint ज्यूड अस्पताल | Saint ज्यूड हॉस्पिटल | name path: the gazetteer lexicon translates a few English words (Hospital अस्पताल, Valley वादी): round 8's IndicXlit rescue lets a translation vote; round 9's gap-only rescue cost more than it fixed (LOGBOOK 2 Dec) |
| WC-N30 | 2026-12-02 | hi-en | probe `Co-operative Bank mein account` (NAME.hi) | को आपरेटिव बैंक | कोऑपरेटिव बैंक | name path: the hyphen splits the word and IndicXlit reads `operative` as आपरेटिव; `Co` stays a word, as it should |

### Short forms in the eval validation read (2026-12-01, `frontend/experiments/short_sense_pair` "Eval validation", decode level, form tagged SHORT)

Validation rows found by the chooser study. The rules' reading comes from `rules_reading` (rule labels, the form forced to a short-form tag, then the planner and the span renderer); the runtime tagger was not checked. Fix from dev-R cases of the same shape, never by tuning on these rows. WC-64 ("Sir Dr. <Tamil-script name>" read as Drive) and WC-66 ("Pt. மருந்துகளை" left as written) were closed on 1 Dec by the default `RIME_SENSE=pair` (`frontend/planner/sense_pair.py`), which reads them as doctor and patient; their rule causes remain under `RIME_SENSE=0` and `l2r` (LOGBOOK 1 Dec). WC-65 is a miss of the default too.

| id | found | pair | input | got | want | cause |
|---|---|---|---|---|---|---|
| WC-65 | 2026-12-01 | ta-en | Aadhaar 8222 7287 7916 update ஆகிவிட்டது. Dt. application-ல எல்லா விவரங்களும் … (`abbr:ta-en:050`) | district application-ல | dated application-ல | renderer: "application" is not in `lexicon("document_word")` (`rules/en/language.star`), so `next_starts("document_word")` fails and Dt falls through to District. `RIME_SENSE=pair` ranks dated first but by 0.17, under its margin of 0.634, so the rules' District stands. dev-R (checked 1 Dec): the rules read 83 of its 84 `Dt.` forms right (tune 54/54); none has `Dt.` before "application" or another document word missing from the lexicon (the one miss, hold `D129` "Dt. missing", has no cue), so dev-R gives no case to fix it from |

### Found in the bench with the real tagger (2026-12-01, `frontend/experiments/short_sense_pair` phase 4-0, eval validation)

Validation rows, read from the bench's traces (`outputs/short_sense_pair_p3/bench/pair/trace_spans@*.jsonl`). Fix from dev-R cases of the same shape, never by tuning on these rows. dev-R has no `Retd.`.

| id | found | pair | input | got | want | cause |
|---|---|---|---|---|---|---|
| WC-67 | 2026-12-01 | hi-en | … Aapka DD Dt. XXXX5118 account se Rs 499 ke liye Retd. ho gaya hai. (`abbr:hi-en:017`, decode and e2e) | … के लिए Retired हो गया है। | … के लिए returned हो गया है। | renderer data: `frontend/data/short_forms.tsv` gives `retd` one reading, retired (`always`); in banking (a draft or cheque) it is returned. Not in the `short_sense` families, so no ranker reads it |
| WC-68 | 2026-12-01 | hi-en | … Aapka DD Dt. XXXX5118 account se … (`abbr:hi-en:017`, e2e only) | D D D T. X X X X five one one eight | D D dated X X X X … | tagger: final_v7 `B_s4` puts `Dt.` inside the ID span (`B-ID.en`), so it is spelled and no short-form reader sees it. At decode (gold labels) it reads dated. Found with `B_s4`; not re-checked with C3 (the shipped tagger since 1 Dec) |
