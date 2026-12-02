# Text normalisation for Hindi, English, Tamil, Bhojpuri

Companion to [`track1_part3_reading_start.md`](track1_part3_reading_start.md). Papers here introduce a **technique**. Datasets are listed only if they train or test that technique. How to assemble them: [`architectures.md`](architectures.md). Study path: [`book_sections.md`](book_sections.md). Terms: [`glossary.md`](glossary.md).

**Output contract.** The voice model reads mixed-script text. Hindi and Bhojpuri in Devanagari, Tamil in Tamil script, English in Latin *or* as a phonetic native-script form (`Apple` → `एप्पल`, never `सेब`). Language can change at a token. A grammar is selected **per span**, not per sentence.

**Three decisions the model must make, in order.**

1. **Language of this span** — which grammar and which script.
2. **Semiotic class** — copy, cardinal, date, money, letters, name, …
3. **Keep-source vs translate vs common-noun** — `Apple` the brand stays English; `apple` the fruit becomes `सेब` in a Hindi sentence.

A seq2seq rewriter that does all three at once will invent digits and will translate brands.

---

## 1. Papers that introduce a technique

### Classify, then verbalize

| Paper | Technique |
|---|---|
| Sproat, Black, Chen, Kumar, Ostendorf, Richards. *Normalization of non-standard words.* Computer Speech & Language 2001 | Taxonomise a token by the **operation** that turns it into words (cardinal vs digits vs letters vs expand). Different class ⇒ different algorithm. |
| Ebden & Sproat. *The Kestrel TTS text normalization system.* NLE 2015. Schema: [`semiotic_classes.proto`](https://github.com/google/sparrowhawk/blob/master/src/proto/semiotic_classes.proto) | Tokenise → classify into a protobuf → verbalise with an FST. Shared fields: `code_switch` (Hindi vs English reading of the same amount), `preserve_order`, `morphosyntactic_features`. **This is how we load a different grammar mid-sentence:** the class message carries a language, the verbaliser is a map `lang → FST`. |
| van Esch & Sproat. *An expanded taxonomy of semiotic classes.* Interspeech 2017 | Coverage checklist (IDs, runways, hashtags, dimensions, …). Not a model. |
| Zhang, Sproat, Ng, Stahlberg, Peng, Gorman, Roark. *Neural models of text normalization for speech.* Computational Linguistics 2019 | Sentence context computed once; **per-token** seq2seq only on hard tokens; cheap tagger copies the rest. **Covering grammar** intersected with the decoder so `3 cm` cannot become “three kilometers.” Full-sentence Transformers are the wrong bias because you cannot attach an error to a span. |
| Gorman & Sproat. *Minimally supervised number normalization.* TACL 2016 | Induce the covering grammar from data (numbers first; Zhang 2019 extends it). |
| Ro, Stahlberg, Wu, Kumar. *Transformer-based models of text normalization.* 2022 | Same two-stage model; **fine-tuned BERT** as the context encoder beats a vanilla Transformer and an edit-script Transformer. |
| Unified English frontend (BERT + CBG + masked CRF). arXiv:2305.10666 | 19 classes × BIES = 77 tags, then **rules transcribe**. They state the failure of asking the net to say `911`: it cannot choose “nine one one” vs “nine hundred eleven.” |

### Constrained choice, not neural rewriting

| Paper | Technique |
|---|---|
| Sproat & Jaitly. *An RNN model of text normalization.* Interspeech 2017 | Attention seq2seq from characters to words. Works on frequent patterns; still emits unrecoverable fluent errors. The paper that motivates constraints. |
| Bakhturina, Zhang, Ginsburg. *Shallow fusion of WFST and language model for text normalization.* Interspeech 2022 | Non-deterministic WFST lists **all legal verbalisations**; a pretrained LM rescores them in context. No written–spoken pairs. Grammar makes hallucinations unreachable. LM only disambiguates `1/4`. |
| Tyagi, Bonafonte, Lorenzo-Trueba, Latorre. *Proteno.* NAACL 2021 industry | Split on space and Unicode-class change. Most “classes” are token→spoken maps learned from data. Few language-specific rules (cardinal, ordinal, spell). Ported to **Tamil**. |
| Jiang et al. *Pointer-generator neural TN.* ICASSP 2021 | Point at source digits instead of generating them. |
| Antonova, Bakhturina, Ginsburg. *Thutmose Tagger.* Interspeech 2022 | Inverse TN as tagging: KEEP / DELETE / replace-from-closed-inventory. The inventory cannot invent a digit. Forward analogue: emit an **operation**, not a string. |

### LLMs as rankers

| Paper | Technique |
|---|---|
| Zhang, Bartley, et al. *A chat about boring problems.* ICASSP 2024 | Few-shot GPT-4 + self-consistency. After felicity adjudication, fewer errors than Kestrel; unrecoverable errors ~0.1%. Residual failures are **disambiguation**, not generation. Their own conclusion: add a class filter. |
| Wong, Alshehri, Kao, He. *PolyNorm.* EMNLP 2025 industry | One English instruction, 80–100 local examples, expert hill-climbing of the examples. Eight languages, none Indic. Prompt is a grammar by other means. |

### Language of the span (so the right grammar and script load)

| Paper | Technique |
|---|---|
| Das & Gambäck 2014; Barman, Das, Solorio 2014 | Token-level LID for Hinglish, including **homographs** (`the` / थे). |
| Aguilar, Kar, Solorio. *LinCE.* 2020 | Benchmark: LID, NER, POS on Hindi–English (and Spanish–English). |
| Khanuja et al. *GLUECoS.* ACL 2020 | Same, plus showing multilingual BERT improves after fine-tune on code-switched data. |
| Madhani et al. *Bhasha-Abhijnaanam / IndicLID.* 2023 | Sentence LID for 22 Indic languages in native **and roman** script. Necessary but not sufficient; we need **token** LID (`meeting-ல`). |

### Proper vs common, and keep-source pronunciation

These are not number-TN papers. They are the other half of “say it right.”

| Paper | Technique |
|---|---|
| Yarowsky 1997; Gorman, Kirov, Roark, Sproat. *Improving homograph disambiguation.* LREC 2018 | One classifier per homograph. Features: local words, POS, **capitalisation** (`Polish` vs `polish`). Semiotic-class equivalence so dates in the window look the same. |
| Nicolis, Klimkov, Rona, Shannon. *Homograph disambiguation with contextual word embeddings.* SSW 2021 | BERT embedding of the token in context + a tiny classifier. One model for lexical (`bass`) and morphosyntactic (`record` n/v) homographs. Dataset: [WikipediaHomographData](https://github.com/google/WikipediaHomographData). |
| Řezáčková et al. *Homograph disambiguation with T5.* Interspeech 2024 | Seq2seq over the same closed homograph list. Overkill unless the list is large. |
| Bansal et al. *Mixlingual G2P for regional entities.* Interspeech 2020 | Names in roman code-switch: LID, then the matching G2P. `Aishwarya` is not a semiotic class. |
| Rallabandi / e-commerce CS TTS. *Code-mixed TTS under low-resource constraints.* 2023. https://arxiv.org/abs/2312.01103 | Product names stay English inside a Hindi sentence. They transliterate English into Devanagari and train a **single-script** bilingual TTS. Mixed-script + two G2Ps also works; they rejected it for latency. Confirms: **do not translate** brands. |
| Roark et al. *Dakshina.* LREC 2020; Madhani et al. *Aksharantar.* EMNLP Findings 2023 | Roman ↔ native. Aksharantar’s **foreign-word** split is names and loans. IndicXlit is the tool; it will eat `the` unless LID runs first. |

---

## 2. Data sources

**True written→spoken TN (class + spoken form).**

| Resource | Lang | Notes |
|---|---|---|
| [Google TN](https://github.com/rwsproat/text-normalization-data) | en, ru, pl | Only large class-tagged set. Zhang trains on ~10M English tokens. Spoken forms are American; do not use as Indian-English gold. |
| [Proteno](https://github.com/amazon-science/proteno) | **ta**, es, en | Tamil: 30k sentences / 500k tokens, biased toward NSWs. Only public Tamil TN corpus. |
| [svara-indic-curriculum](https://huggingface.co/datasets/sreerag/svara-indic-curriculum-tokenized) | hi, ml | ~1.7k Hindi raw/spoken rows. Tiny. Check spoken forms. |
| [NNstuff/Numb3rs](https://huggingface.co/datasets/NNstuff/Numb3rs) | en | 10k class-balanced pairs + audio. |

**Grammars that manufacture pairs (not datasets).**

| Resource | Lang | Notes |
|---|---|---|
| [NeMo text-processing](https://github.com/NVIDIA/NeMo-text-processing) r1.2.0 | hi, `hi_en` ITN | Hindi TN: cardinal, date, time, money, measure, telephone, electronic; lakh/crore. Ordinals and addresses weak on their own audit. `hi_en` graphs checked in are **inverse**. Use as teacher, not as eval. |
| [indic-numtowords](https://github.com/AI4Bharat/indic-numtowords) | hi, ta, en, mai, … | No Bhojpuri. `variations=True` gives डेढ़ सौ and एक सौ पचास. `split=True` is the digit class. |
| [Kenpath indic-text-normalization](https://github.com/kenpath/indic-text-normalization) | claims hi, ta, bho, en-IN | NeMo-style WFSTs. Confirm `bho/` is populated before depending on it. |
| [indic-itn](https://pypi.org/project/indic-itn/) fixtures | hi, ta, te, kn | ~100 spoken→written rows each. Invert number/date/money/phone for a tiny TN test. |

**Tagger supervision that is not spoken form.**

| Resource | Lang | Use |
|---|---|---|
| [HiNER](https://github.com/cfiltnlp/HiNER) LREC 2022 | hi | NUMEX ~24k, TIMEX ~18k, PERSON. Spans, not verbalisations. |
| [Naamapadam](https://ai4bharat.iitm.ac.in/naamapadam) ACL 2023 | hi, ta, … | PERSON / LOC / ORG. Brand/name detector. |
| [CMEE-IL](https://www.au-kbc.org/nlp/CMEE-FIRE2016/) | hi–en, ta–en tweets | Roman CS entities. |
| [LinCE](https://ritual.uh.edu/lince/) / GLUECoS | hi–en | Token LID, CS NER, POS. No Tamil LID. |
| [token_wise_lid_evaluation_dataset](https://huggingface.co/datasets/blue-machines/token_wise_lid_evaluation_dataset) | includes ta | Fills the Tamil LID gap. |
| [hinglishNorm](https://aclanthology.org/2020.coling-industry.13/) | hi–en roman | 13.5k **spelling** pairs, not rupees. Train LID + roman repair, then TN. |
| Dakshina, Aksharantar | hi, ta | Transliteration; foreign-word = names. No Bhojpuri. |

**Carriers and Bhojpuri (unlabelled).**

| Resource | Use |
|---|---|
| Wikipedia / IndicCorp / Sangraha (hi, ta) | Mine digits, dates, ₹. Grammar-label; hand-check only the ambiguous slice. |
| FLORES-200 `bho_Deva`, NLLB-MD Bhojpuri | Clean Bhojpuri carriers. Low semiotic density. |
| [SYSPIN Bhojpuri female](https://syspin.iisc.ac.in/datasets/bhojpuri%20female%20tts%20data), RESPIN-S1.0 | Transcripts are usually already spoken-form. Align back to digits for a number-word lexicon. |
| [BhojpuriCorpus](https://huggingface.co/datasets/Satyam810/BhojpuriCorpus) | Mine digit sentences. Mixed licences. |
| MUCS hi–en (OpenSLR 104) | Code-switched context, not TN pairs. |
| PolyNorm-Bench | 27 classes × 8 languages. **No Indic.** Steal the category list, not the data. |

There is no public Bhojpuri written→spoken corpus. Transplant the Hindi number grammar, swap the 1–100 lexicon, generate into FLORES/BhojpuriCorpus carriers, and have a speaker fix a few hundred stratified items. That sample is the Bhojpuri test.

---

## 3. Language switch and script

Kestrel already did this. The tagger emits `(span, class, lang, keep_source)`. Verbalisation is `GRAMMAR[lang][class](../slots)`. Loading a grammar is a dictionary lookup, not a model swap.

```
₹2.5 cr     → MONEY, lang=hi, scale=crore     → दो दशमलव पांच करोड़
₹2.5 cr     → MONEY, lang=en, scale=crore     → two point five crore
1947        → YEAR,  lang=hi                  → एक हज़ार नौ सौ सैंतालीस
1947        → YEAR,  lang=en                  → nineteen forty-seven
meeting-ல   → PLAIN, lang=en + TA-CASE        → meeting + ல  (two scripts)
Apple phone → KEEP_EN + hi matrix             → एप्पल का फोन
एक सेब      → PLAIN, lang=hi                  → एक सेब
```

**Script renderer (last stage, A/B this).** Multilingual TTS generally pronounces a word better in **that language’s script**. Two policies:

| Policy | What the TTS sees | When it wins |
|---|---|---|
| **Mixed script** | Hindi Devanagari, Tamil Tamil, English Latin | Mixed-script multilingual models (IndicF5-class). English phones stay English. |
| **Matrix script + phonetic transliteration** | Whole utterance in the matrix script; loans as `एप्पल`, `ஆப்பிள்`, `Paytm` → `पेटीएम` | Hindi- or Tamil-centric models that mangle Latin. Matches `मेरे पास एप्पल का फोन है`. |

Do not **translate** keep-source spans. `Apple` → `सेब` is a different word. Transliterate the English pronunciation into the matrix script, or leave Latin, depending on the renderer.

Bhojpuri rides the Hindi tagger. It does not ride the Hindi verbaliser without a lexicon swap.

---

## 4. Proper nouns that look like common nouns, and keep-source words

Two different errors.

**Homograph / proper vs common.** Same spelling, different sound or different lexeme.

- English: `Polish`/`polish`, `Nice`/`nice`, `Apple` the company vs `apple` the fruit, `read` tense, `Dr` doctor vs drive.
- Hindi: `the` vs थे; `आम` mango vs “common”; roman `kal` vs English `cal`.
- Signal: context embeddings (Nicolis), POS, capitalisation (Gorman; weak in Indic SMS), NER (ORG/PRODUCT/PERSON), gazetteer of brands.

**Keep original language.** Brands, products, some person names, English technical terms in a Hindi/Tamil sentence are **said as English**, not translated.

```
I have an apple phone  →  मेरे पास एप्पल का फोन है
                          not मेरे पास सेब का फोन है
```

Tag: `KEEP_SOURCE` (optionally `KEEP_EN`). Then transliterate or leave Latin. Person names go to mixlingual G2P (Bansal), not to the number grammar.

A closed gazetteer (Apple, Paytm, iPhone, Aadhaar, …) plus NER plus a BERT head on the same encoder as the semiotic tagger is enough. Do not give this job to an unconstrained rewriter.

**How to assemble these pieces:** [`architectures.md`](architectures.md). **How to score them:** [`scoring.md`](scoring.md).
