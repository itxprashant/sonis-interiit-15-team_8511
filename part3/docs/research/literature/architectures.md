# Architectures for multilingual TTS text normalisation

Papers and data: [`text_normalization.md`](text_normalization.md). Reading order: [`book_sections.md`](book_sections.md). Terms: [`glossary.md`](glossary.md).

The voice model reads mixed-script text. Hindi and Bhojpuri in Devanagari, Tamil in Tamil script, English in Latin *or* as a phonetic native-script form (`Apple` → `एप्पल`, never `सेब`). Language can change at a token. A grammar is selected **per span**, not per sentence.

Every serious design makes three decisions in that order, then writes a string the TTS can read:

1. **Language of this span** — which grammar, which script.
2. **Semiotic class** — copy, cardinal, date, money, letters, name, …
3. **Keep-source vs translate vs common-noun** — `Apple` the brand stays English; `apple` the fruit becomes `सेब` in a Hindi sentence.

A seq2seq rewriter that does all three at once will invent digits and will translate brands. Language understanding belongs on **choosing among legal strings**, not on writing them.

---

## Shared pieces

### Span record

Every architecture below is easier if the interface between “understand” and “say” is a record, not a rewritten sentence. Kestrel’s protobuf is this record.

```
span {
  surface: "₹2.5 cr"
  class: MONEY
  lang: hi            # grammar key
  keep_source: false
  slots { currency: INR, amount: 2.5, scale: crore }
  preserve_order: true
}
```

`lang` is the verbalisation language, not the matrix language of the sentence. A Hindi sentence can contain `lang=en` on `Apple` and `lang=hi` on `₹2.5 cr`.

### Encoder with several cheap heads

Architectures A, B, and D share one multilingual encoder (MuRIL or IndicBERT). Heads are linear layers. The encoder is the only place that needs context.

```mermaid
flowchart LR
  X["raw tokens"] --> Enc["MuRIL / IndicBERT"]
  Enc --> H1["lang"]
  Enc --> H2["class + BIES"]
  Enc --> H3["keep_source / NE"]
  Enc --> H4["homograph variant"]
  H1 --> Rec["span records"]
  H2 --> Rec
  H3 --> Rec
  H4 --> Rec
```

Train `class` on Google TN English + grammar-labelled Hindi/Tamil Wikipedia + Proteno Tamil. Train `lang` on LinCE / token-wise LID (include Tamil). Train `keep_source` on Naamapadam, HiNER, CMEE-IL, plus a gazetteer of brands. Train homographs on WikipediaHomographData plus `the`/थे pairs.

Bhojpuri rides the Hindi tagger. It does not ride the Hindi verbaliser without a lexicon swap.

### Script renderer (last stage, A/B this)

Not a model. A function of `(surface, spoken_words, lang, keep_source, policy)`.

```mermaid
flowchart TD
  Rec["span records + spoken words"] --> Pol{"script policy"}
  Pol -->|mixed| Mix["hi Devanagari / ta Tamil / en Latin"]
  Pol -->|matrix| Mat["whole utterance in matrix script; KEEP_SOURCE as phonetic एप्पल"]
  Mix --> TTS["TTS"]
  Mat --> TTS
```

| Policy | TTS sees | When it wins |
|---|---|---|
| Mixed script | Hindi Devanagari, Tamil Tamil, English Latin | Mixed-script multilingual models. English phones stay English. |
| Matrix script + phonetic transliteration | Whole utterance in the matrix script; loans as `एप्पल`, `ஆப்பிள்` | Hindi- or Tamil-centric models that mangle Latin. Matches `मेरे पास एप्पल का फोन है`. |

Do not **translate** keep-source spans. `Apple` → `सेब` is a different word.

---

## A. Tagger + per-language grammars

**Default production path.** Kestrel / Sparrowhawk / NeMo Hindi. The encoder only classifies. Words come from `GRAMMAR[lang][class]`.

```mermaid
flowchart TD
  Raw["raw agent text"] --> Tok["tokenise: whitespace, Unicode-class, punctuation"]
  Tok --> Enc["encoder + four heads"]
  Enc --> Rec["span records"]
  Rec --> Disp{"class"}
  Disp -->|PLAIN / KEEP_SOURCE| Copy["copy or transliterate"]
  Disp -->|HOMGRAPH| Hom["pick variant: the vs थे"]
  Disp -->|CARDINAL DATE MONEY TIME PHONE DIGIT LETTERS| G["GRAMMAR lang class slots"]
  G --> Hi["hi FST: lakh, crore, Devanagari number names"]
  G --> Ta["ta FST: Tamil number names"]
  G --> En["en FST: year-pairing, Indian English money"]
  G --> Bho["bho FST: Hindi graphs + Bhojpuri 1-100 lexicon"]
  Copy --> Join["join spans in order"]
  Hom --> Join
  Hi --> Join
  Ta --> Join
  En --> Join
  Bho --> Join
  Join --> Scr["script renderer"]
  Scr --> Out["TTS text"]
```

**Dispatch is a dictionary lookup**, not a model swap. Mid-sentence language change is a different key on the next span.

Worked sentence:

```
मेरे पास Apple phone है, ₹2.5 cr, PNR 1995.
```

| Span | class | lang | keep_source | Grammar output |
|---|---|---|---|---|
| मेरे पास | PLAIN | hi | no | मेरे पास |
| Apple | KEEP_SOURCE | en | yes | एप्पल or Apple |
| phone | KEEP_SOURCE or PLAIN | en | yes | फोन / phone |
| है | PLAIN | hi | no | है |
| ₹2.5 cr | MONEY | hi | no | दो दशमलव पांच करोड़ |
| PNR | LETTERS | en | no | P N R |
| 1995 | DIGIT (after PNR) | en | no | one nine nine five |

`1995` after PNR is digits, not a year. That is the class head. The Hindi money grammar never sees it.

**Hot-fix.** Wrong spoken form for `STD` or a new rupee abbreviation is a grammar edit, not a retrain. Wrong class (`1995` as YEAR) is a tagger error; add a feature (preceded by PNR/UPI) or more tagged examples.

| Wins | Loses |
|---|---|
| Numbers, money, dates, phones, IDs. Digit-preserving by construction. | `1/4` date vs fraction if the class is wrong. Novel brands not in the gazetteer. |
| Seamless `lang` switch. | Ordinals and addresses if you copy NeMo Hindi blindly (their own audit is weak there). |

**Use** for Hindi and Tamil numbers from day one. Bhojpuri: clone Hindi graphs, swap the 1–100 list, generate into FLORES carriers, have a speaker fix a few hundred.

**Do not** put a seq2seq between the grammar and the TTS.

---

## B. A, plus covering-grammar lattice + LM rescoring

**Where language understanding actually belongs.** Bakhturina, Zhang, Ginsburg (Interspeech 2022); Zhang et al. (CL 2019) covering grammars.

Architecture A commits to one verbalisation per class. Architecture B’s grammar is **non-deterministic**: it emits every value-preserving reading, and a scorer picks in context.

```mermaid
flowchart TD
  Raw["raw text"] --> A["Architecture A tagger"]
  A --> Rec["span records"]
  Rec --> Amb{"class in ambiguous set?"}
  Amb -->|no: PLAIN KEEP_SOURCE most MONEY| Det["deterministic grammar: one string"]
  Amb -->|yes: 1/4, 1995, 911, Dr, 3:15| Lat["covering FST: lattice of legal readings"]
  Lat --> LM["pretrained LM or small LLM scores each full sentence"]
  LM --> Pick["argmax over lattice only"]
  Det --> Join["join"]
  Pick --> Join
  Join --> Scr["script renderer"]
```

Ambiguous set worth listing explicitly (everything else stays on A):

| Surface | Lattice (English) | What the LM must see |
|---|---|---|
| `1/4` | January fourth / first of April / one quarter / one slash four | “train leaves on …” vs “of the pie” vs “verse” |
| `1995` | nineteen ninety-five / one thousand nine hundred ninety-five / one nine nine five | “born in” vs “page” vs “PNR” |
| `911` | nine one one / nine hundred eleven | emergency vs cardinal |
| `Dr` | doctor / drive | following token is a name vs `St` |
| `3:15` | three fifteen / a quarter past three / three to fifteen | clock vs score |
| `2.5 cr` | two point five crore / two point five C R | money vs letter sequence |

The lattice **must not** contain “one fourteenth” for `1/4` if that changes the digits, or “three kilometers” for `3 cm`. That is the covering-grammar contract: felicitous variants in, unrecoverable variants out.

Scoring is on the **whole sentence** with only that span replaced. A masked LM or an ordinary causal LM both work. A prompted LLM is allowed **on this short list only** (see E). Self-consistency, if used, is majority vote over the lattice, not over free generations.

```mermaid
flowchart LR
  subgraph lattice ["lattice for 1/4"]
    C1["January fourth"]
    C2["one quarter"]
    C3["one slash four"]
  end
  S1["The train leaves on January fourth"]
  S2["The train leaves on one quarter"]
  S3["The train leaves on one slash four"]
  C1 --> S1
  C2 --> S2
  C3 --> S3
  S1 --> P["P of sentence"]
  S2 --> P
  S3 --> P
  P --> W["winner: January fourth"]
```

| Wins | Loses |
|---|---|
| Date vs fraction vs ID without hand-written context rules. | Anything the lattice omitted, by design. |
| No parallel written–spoken data for the scorer. | Latency linear in lattice size; keep the set tiny. |
| Unrecoverable outputs unreachable. | If the **class** is already wrong (MEASURE vs MONEY), the lattice is the wrong set. B does not fix a bad tagger. |

**Use** on the ambiguous slice only. Do not rescore PLAIN, KEEP_SOURCE, or 16-digit IDs (one reading: digits).

A and B together are the recommended stack. B is a mode of A’s verbaliser, not a second system.

---

## C. Proteno-style granular tagger

**Cold start when you do not yet have a grammar.** Tyagi et al., NAACL 2021. They shipped Tamil this way.

Tokenisation is deterministic and language-agnostic: split on space, then on Unicode-class change. `1/1/2020` becomes five tokens. `C3PO` becomes `C`, `3`, `PO`. `$2.5 cr` becomes `$`, `2`, `.`, `5`, `cr`.

Each token is classified into a class that **accepts** it and knows how to **normalise** it. Two kinds of class:

- **Pre-coded** (~8–15): `self_hi`, `self_ta`, `self_en`, `sil`, `spell`, `digit`, `cardinal`, `ordinal`. Only cardinal, ordinal, and spell need language-specific code.
- **Auto-generated:** if no existing class produces the annotated spoken form, make a class that accepts only that token and returns that spoken form. `12 → December` becomes `12_to_December_AG`.

```mermaid
flowchart TD
  Raw["raw text"] --> Split["split space, then Unicode class"]
  Split --> Seq["token sequence: 1 / 1 / 2020"]
  Seq --> Clf["sequence classifier: CRF / BiLSTM / Transformer"]
  Clf --> Tags["ordinal / AG of / AG January / sil / year"]
  Tags --> App["apply Accepts + Normalise per token"]
  App --> Pre["pre-coded: cardinal, ordinal, spell"]
  App --> AG["AG maps from training data"]
  Pre --> Join["join, with a few realign rules for money and units"]
  AG --> Join
```

Money and measures are the exception: `$45.18` is **not** split before classification, because `$` must move. Proteno keeps those as one chunk, then internally reorders to `45`, `$`, `18`, `.` → cardinal, `_to_dollars_AG`, cardinal, `_to_cents_AG`.

| Wins | Loses |
|---|---|
| Tamil WER 3.3 with 30k sentences; ~3 coded rules. | Cannot synthesise a 12-digit ID it has not seen. Cardinal of 10^12 is a grammar job. |
| Abbreviations and date fragments fall out of AGs. | AG explosion in English (they got 2658 AGs vs 74 in Tamil). |
| Same tokenizer for hi/ta/en/bho. | Word-order for `$5 bill` needs the special-case realigner. |

**Use** beside A, not instead of it: Bhojpuri function words, Tamil abbreviations, roman repair that hinglishNorm would have done. Feed Proteno’s Tamil set into the **shared encoder’s class head**, even if you never ship the AG verbaliser.

**Do not** use C as the money/phone/ID path.

---

## D. BERT tagger + constrained neural verbaliser

**A trained verbaliser you can cite, if the contest wants a net that writes words.** Zhang 2019 per-token seq2seq; Jiang 2021 pointer-generator; Thutmose inverted (emit operations, not strings).

The tagger is the same as A. For hard tokens only, a decoder writes the spoken form **intersected** with the covering grammar. If the grammar produces no lattice (ordinary words), the decoder is not run.

```mermaid
flowchart TD
  Enc["encoder context, computed once"] --> Tag["copy / sil / HARD"]
  Tag -->|copy sil| Out["identity or silence"]
  Tag -->|HARD| Dec["decoder: pointer-gen or edit tags"]
  Enc --> Dec
  Surf["surface characters of this span"] --> Dec
  Surf --> CG["covering FST"]
  CG --> Lat["acceptor of legal spoken strings"]
  Dec --> Inter["on-the-fly intersection: softmax then constrain"]
  Lat --> Inter
  Inter --> Words["spoken words"]
```

Two decoder designs:

| Decoder | Mechanism | Why |
|---|---|---|
| Pointer-generator | Copy digits from the source; generate function words (`crore`, `रुपये`) from a small vocab | Long IDs cannot be hallucinated if the pointer is forced on digit characters. |
| Edit / Thutmose-style tags | Per source character: KEEP, REPLACE-with-closed-fragment, DELETE | Closed fragment inventory. Cannot emit a digit that is not a tag. |

Zhang’s warning on **when** to constrain: if the model is already trained, apply softmax **then** intersect. Intersecting before softmax distorts path ranking.

Without the intersection this is Sproat & Jaitly 2017: fluent `3 cm` → kilometres, fluent `Apple` → `सेब`. Fluency is the failure mode.

| Wins | Loses |
|---|---|
| A trained component in the write-up. Can pick felicitous style (`डेढ़ सौ` vs `एक सौ पचास`) inside the lattice. | Unconstrained, same unrecoverable errors as 2017. |
| Pointer helps long numbers if data is scarce. | Needs written–spoken pairs. Hindi pairs you will mostly synthesise from NeMo. |
| | Harder to hot-fix than a grammar. |

**Use** only with the intersection, and only on HARD tokens. Prefer B if the lattice is small enough to score; D is B with the scorer replaced by a seq2seq that still cannot leave the lattice.

**Do not** ship “BERT tags, then a small LLM rewrites the span.” That is E without a lattice.

---

## E. Prompted LLM as the frontend

**A ranker with a dangerous default of rewriting.** Zhang, Bartley et al., ICASSP 2024; PolyNorm, EMNLP 2025 industry.

Two ways to wire it. Only the first is safe.

```mermaid
flowchart TD
  Raw["raw text"] --> Path{"how the LLM is used"}
  Path -->|unsafe: open rewrite| Prompt1["few-shot: Normalise: INPUT"]
  Prompt1 --> Gen["sample 20, majority vote"]
  Gen --> Risk["felicitous paraphrase, extra digit, सेब, crore inserted"]
  Path -->|safe: ranker for B| Tag["Architecture A tagger"]
  Tag --> Lat["covering lattice, 2 to 6 strings"]
  Lat --> Prompt2["which candidate fits the sentence? plus 2 examples per class"]
  Prompt2 --> Vote["self-consistency over the list"]
  Vote --> Out["chosen candidate"]
```

ICASSP 2024 facts worth taking literally:

- Two in-context examples **per class** beat more examples; past ~2k prompt tokens they saw lost-in-the-middle.
- After manual adjudication, GPT-4 had ~40% fewer real errors than Kestrel, but **9 unrecoverable vs Kestrel’s 1** on 7,551 sentences. One of those nine was inserting `crore` on a broken Indian-grouped rupee string.
- Most remaining disagreements were **format** (January fourth vs fourth of January). Score those as correct.
- Their own conclusion: add a class filter.

Prompt contents that matter for us, if you use E as a ranker or a low-confidence fallback:

- Apple phone → एप्पल, not सेब.
- `the` in Hindi context → थे.
- `₹2.5 cr` → crore, not C R, not million.
- `1995` after PNR → digits.
- Do not “fix” grammar or translate the rest of the sentence.

| Wins | Loses |
|---|---|
| Keep-source vs translate on messy agent text. Felicitous paraphrase. | Latency, cost, style freeze (`oh` vs `zero`). |
| Strong few-shot when you have no grammar yet for a niche class. | Open rewrite translates brands and invents digits. |
| | Prompt is a grammar you cannot unit-test as easily as an FST. |

**Use** as B’s scorer, or when A’s tagger confidence is below threshold **and** you still pass the lattice (or a gazetteer of brands) in the prompt. Two examples per class, including the keep-source and homograph cases.

**Do not** make E the verbaliser for money, phones, or IDs.

---

## F. End-to-end TTS, no frontend

**Skip as a TN strategy.** Zhang et al. (CL 2019) already said this: if the model maps raw text to waveform, you cannot attach `three kilometers` to `3 cm`, and you cannot hot-fix it.

```mermaid
flowchart LR
  Raw["₹2.5 cr + Apple"] --> TTS["multilingual TTS"]
  TTS --> Maybe["maybe two point five crore"]
  TTS --> Bad["two point five C R / सेब का फोन / extra pause at script change"]
```

E2E still **secretly** does TN inside the net. The failures that lose listener entity F1 — wrong amount, spelled-out ID, translated brand — are exactly the ones it cannot be patched for.

A learned tagger **in front of** E2E (architecture A feeding IndicF5-class TTS) is a different system. That is A plus a renderer, not F.

---

## What to build

A is the spine. B is a mode of A’s verbaliser on a closed ambiguous set. Keep-source, NER, and homograph are extra heads on A’s encoder. Script is a flag. C bootstraps Tamil/Bhojpuri maps. D is optional and must stay inside a covering grammar. E ranks B’s lattice. F is not a frontend.

```mermaid
flowchart TD
  Raw["raw agent text"] --> Enc["shared encoder"]
  Enc --> Heads["lang / class / keep_source / homograph"]
  Heads --> Rec["span records"]
  Rec --> Split{"path"}
  Split -->|PLAIN KEEP_SOURCE HOMGRAPH| Det["copy, transliterate, or variant table"]
  Split -->|deterministic NSW| Gr["GRAMMAR lang class"]
  Split -->|ambiguous NSW| Lat["covering lattice"]
  Lat --> Scorer["LM or LLM ranker"]
  Det --> Join["join in order"]
  Gr --> Join
  Scorer --> Join
  Join --> Scr["script policy: mixed vs matrix"]
  Scr --> TTS["Part 2 voice"]
```

**Train the encoder on** Google TN English (ambiguity) + Proteno Tamil + grammar-labelled Hindi/Tamil Wikipedia + LinCE / HiNER / Naamapadam. Hold out every human-corrected sentence. Bhojpuri: Hindi tagger, Bhojpuri lexicon, a few hundred speaker-checked items as the test.

**Score felicitous variants as correct.** `डेढ़ सौ` = `एक सौ पचास`. `एप्पल` in Devanagari = `Apple` in Latin. Listeners punish a wrong amount and `सेब` for the brand.

**Internal metrics** (not official MOS): span F1 on class+language; digit-preserving accuracy; keep-source accuracy on a brand/fruit pair list; token LID on `the`/थे and `meeting-ல`; mixed-script vs matrix-script ABX on the same voice.

| Situation | Path |
|---|---|
| `₹2.5 cr`, phones, IDs, most dates | A, deterministic grammar |
| `1/4`, `1995`, `911`, `Dr`, `3:15` | B, lattice + scorer |
| `Apple phone`, names | keep_source head + transliterate / G2P |
| `the` / थे, `read`, `polish` | homograph head |
| Tamil abbreviations, Bhojpuri function words | C to bootstrap, then A |
| Contest wants a neural verbaliser | D inside the lattice |
| Tagger below threshold | E ranks the lattice, does not free-generate |
| “the TTS will learn TN” | F, do not |
