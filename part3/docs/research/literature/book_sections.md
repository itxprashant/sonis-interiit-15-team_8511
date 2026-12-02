# Study guide: text normalisation for TTS

Reading order for the frontend: classify a span, pick a language, verbalise it, write it in the right script. Papers, lecture slides, and code docs fill the hole in the textbook.

**Catalog of techniques and datasets:** [`text_normalization.md`](text_normalization.md). **Designs:** [`architectures.md`](architectures.md). **How to score them:** [`scoring.md`](scoring.md). **Terms:** [`glossary.md`](glossary.md). This file is what to read, in what order, and what to take away. Do not read both linearly.

**Textbook.** Jurafsky & Martin, *Speech and Language Processing*, 3rd ed. draft of **19 August 2026**. https://web.stanford.edu/~jurafsky/slp3/

That draft has **no text-normalisation chapter**. Ch. 17 is codec TTS and assumes the text is already words. The classify-then-verbalise pipeline lives in older slides and in the Sproat papers.

**How to use this.** One sitting is a block, not a week. After each block, you should be able to answer the question in italics. Skip the “deeper” rows unless you are implementing that piece. PDFs: prefer the official PDF or ACL Anthology over HTML scrapes.

---

## Block 0 — tokens, not TN yet

*Can you explain why BPE on `$2.5` is a bad idea, and what a regex actually is?*

| Read | Take away |
|---|---|
| **SLP3 Ch. 2**, whole chapter (~30 pp.) | Unicode (2.3): one encoder over Devanagari, Tamil, Latin. Morphemes (2.2): `meeting-ல`. BPE (2.4): merges are frequency, not digit identity. Regex (2.6) and rule tokenisation (2.8): this *is* the verbaliser. Sentence split (2.8.1): `St.` Edit distance (2.9): only if you will align spoken↔written. |

Skip SLP3 Ch. 1, 4–7 unless Transformers are new. Then skim Ch. 7 and Ch. 9.2–9.3 before Block 4.

---

## Block 1 — what TN is

*Given `1776`, `1/4`, `IV`, and `11/12/01`, list the legal spoken forms and what has to be true of the context for each.*

| Read | Take away |
|---|---|
| **CS224S lecture 15** (Jurafsky / Black / Sproat), slides. https://web.stanford.edu/class/cs224s/semesters/2022-spring/lecture-slides/224s.22.lec15.pdf | The missing textbook chapter. Four steps: find tokens, chunk, **type** them, convert to words. Worked examples: `1776` year / phone / cardinal; `IV`; date order. G2P is a later stage, not TN. |
| Sproat, Black, Chen, Kumar, Ostendorf, Richards. *Normalization of non-standard words.* Computer Speech & Language **15**(3), 2001. http://www.cs.columbia.edu/~julia/papers/sproatetal01.pdf — **§3 and Table I only** | A class is defined by the **algorithm** that produces the spoken form, not by NER type. EXPN vs LSEQ vs ASWD; NUM vs NORD vs NDIG vs NYER. |
| van Esch & Sproat. *An expanded taxonomy of semiotic classes.* Interspeech 2017. https://www.isca-archive.org/interspeech_2017/esch17_interspeech.pdf — **tables, skip the data-collection story** | Coverage checklist (IDs, runways, hashtags, dimensions, wire gauge, sports). Japanese sports-club years: same digits, different class than a calendar year. |

**Deeper, optional.** Paul Taylor, *Text-to-Speech Synthesis*, CUP 2009, chapter on text analysis. Named in the Google TN README as the source of the term *semiotic class*. Same pipeline, more linguistics.

---

## Block 2 — production architecture: classify, then verbalise

*How does a system load a Hindi money grammar and an English year grammar in the same sentence?*

| Read | Take away |
|---|---|
| Ebden & Sproat. *The Kestrel TTS text normalization system.* Natural Language Engineering **21**(3), 2015. https://doi.org/10.1017/s1351324914000175 — **architecture + protobuf examples; skip grammar listings** | Tokenise → classify into a structured message → verbalise with an FST. The message, not the string, is the interface. |
| Sparrowhawk [`semiotic_classes.proto`](https://github.com/google/sparrowhawk/blob/master/src/proto/semiotic_classes.proto) | Fields that matter: `code_switch` (Hindi vs English reading of the same amount), `preserve_order` / `field_order`, `morphosyntactic_features`. Cardinal vs Date vs Money vs Telephone vs Electronic vs Connector. |
| Sparrowhawk [`documentation/README.md`](https://github.com/google/sparrowhawk/blob/master/documentation/README.md) — **preserve_order, verbatim backoff** | “Jan 3, 2010” must stay month-day. Failed verbalisation falls back to character-by-character, not to a neural guess. |

**Deeper.** OpenGrm / Pynini tutorial if you will write FSTs: Roark et al., ACL 2012 demo, https://aclanthology.org/P12-3011/. NeMo’s [WFST TN docs](https://docs.nvidia.com/nemo-framework/user-guide/25.07/nemotoolkit/nlp/text_normalization/wfst/wfst_text_normalization.html) are the same idea with a modern API.

---

## Block 3 — tagging the span

*Why is token accuracy a useless metric? What is the tagset actually predicting?*

| Read | Take away |
|---|---|
| **SLP3 Ch. 18.2, 18.3, 18.5, 18.6** | POS for homographs (`record` n/v, `Dr`). NER BIO/BIES: a semiotic span is the same object with labels DATE/MONEY/… not PERSON/LOC. CRF head. **Span F1**, not token accuracy. Skip 18.4 HMM. |
| **SLP3 Ch. 9.2, 9.3, 9.5** | Bidirectional encoder + a classification head per token. This is the multilingual tagger. |
| Unified English frontend. *A unified front-end framework for English TTS.* arXiv:2305.10666 — **§2.2.1 TN module only** | 19 classes × BIES = 77 tags, then **rules transcribe**. They say the quiet part: the net cannot be trusted to choose “nine one one” vs “nine hundred eleven” for `911`. |

**Deeper.** Ro, Stahlberg, Wu, Kumar. *Transformer-based models of text normalization.* 2022. https://arxiv.org/abs/2202.00153 — BERT as the **context encoder inside Zhang’s two-stage model** beats a full-sentence Transformer. Skim results; you already have the architecture from Block 4.

---

## Block 4 — why unconstrained seq2seq fails, and the fix

*What is an unrecoverable error, and which architecture still lets you point at the token that caused it?*

| Read | Take away |
|---|---|
| Sproat & Jaitly. *An RNN model of text normalization.* Interspeech 2017. https://www.isca-archive.org/interspeech_2017/sproat17_interspeech.pdf — **§1–2 and the error discussion** | Attention LSTM, characters → words. Fluency over adequacy: `3 cm` as a kilometre-scale phrase. Dataset is sparse: most tokens copy themselves. |
| Zhang, Sproat, Ng, Stahlberg, Peng, Gorman, Roark. *Neural models of text normalization for speech.* Computational Linguistics **45**(2), 2019. https://direct.mit.edu/coli/article/45/2/293/1637 — **§1 (error types), the two-stage model, covering grammars (§6). Skip the RNN diagrams if you think in Transformers.** | Context once, verbalise per token. Tagger copies PLAIN/sil. Covering grammar = lattice of **value-preserving** readings; decoder may choose among them only. Full-sentence MT is the wrong inductive bias. |
| Gorman & Sproat. *Minimally supervised number normalization.* TACL 2016. https://aclanthology.org/Q16-1032/ — **idea, not proofs** | You can induce the covering grammar for numbers from data. Zhang extends this to dates and measures. |
| **SLP3 Ch. 14.7–14.8** (optional) or **Ch. 13.2–13.4** (optional) | Encoder–decoder + attention + beam search. Enough to read Zhang without drowning. Not a TN method. |

**Do not** implement a free seq2seq fixer after this block. That is the failure mode the covering grammar exists to stop.

---

## Block 5 — language understanding as rescoring, not rewriting

*Where does context belong if the grammar already listed every legal string?*

| Read | Take away |
|---|---|
| **SLP3 Ch. 3 through §3.2** | An LM scores a sentence. Train/test split. That is all you need for rescoring. Not Appendix C. |
| Bakhturina, Zhang, Ginsburg. *Shallow fusion of WFST and language model for text normalization.* Interspeech 2022. https://www.isca-archive.org/interspeech_2022/bakhturina22_interspeech.pdf | Non-deterministic WFST emits all candidates (`1/4` → January fourth **and** one quarter). Pretrained LM picks. **No parallel TN data.** Unrecoverable outputs are unreachable. |
| Tyagi et al. *Proteno.* NAACL 2021 industry. https://aclanthology.org/2021.naacl-industry.10.pdf — **§3 and the Tamil results** | Unicode-class tokenisation; most classes learned as token→spoken maps; ~3 language-specific rules. Tamil 30k-sentence set. Cold start, not a 12-digit ID verbaliser. |
| Jiang et al. Pointer-generator TN. ICASSP 2021 — **idea only** | Point at source digits instead of generating them. |
| Antonova, Bakhturina, Ginsburg. *Thutmose Tagger.* Interspeech 2022. https://www.isca-archive.org/interspeech_2022/antonova22_interspeech.pdf — **§2 (tags), not the GIZA details** | Inverse TN as KEEP/DELETE/replace-from-closed-set. Closed inventory ⇒ no invented digits. Forward analogue: emit an **operation**. |

---

## Block 6 — language of the span (grammar + script)

*How do you decide that this token is English inside a Hindi sentence, including `the` vs थे?*

| Read | Take away |
|---|---|
| Das & Gambäck. Word-level LID for Hinglish. 2014. https://aclanthology.org/Y14-1041.pdf | Token LID **and** homographs. `the` is the running example. |
| Khanuja et al. *GLUECoS.* ACL 2020. https://aclanthology.org/2020.acl-main.329/ — **task list + the finding that multilingual BERT needs CS fine-tuning** | LID, POS, NER on Hindi–English. LinCE (Aguilar, Kar, Solorio 2020) is the other benchmark; same use. No Tamil. |
| Madhani et al. *Bhasha-Abhijnaanam / IndicLID.* 2023. https://arxiv.org/abs/2305.15814 — **abstract + romanized vs native** | Sentence LID for 22 Indic languages, including roman. Necessary, not sufficient: you still need token LID for `meeting-ல`. |
| Roark et al. *Dakshina.* LREC 2020. https://aclanthology.org/2020.lrec-1.294/ — **task design** | Roman ↔ native for 12 South Asian languages. Named in the PS. |
| Madhani et al. *Aksharantar.* EMNLP Findings 2023. https://aclanthology.org/2023.findings-emnlp.4/ — **foreign-word split** | Names and loans are a different slice from native words. IndicXlit will eat `the` unless LID runs first. |
| Rallabandi / e-commerce. *Code-mixed TTS under low-resource constraints.* 2023. https://arxiv.org/abs/2312.01103 — **§1 and the script choice** | Product names stay English. Two policies: mixed script + two G2Ps, or transliterate English into Devanagari and train one model. They chose single-script for latency. **Do not translate** brands. |

**SLP3 Ch. 13.1 and 13.5** (skim). Typology: date order, where the currency word sits, gender. Low-resource transfer: Bhojpuri shares the tagger, not the number-word list. The rest of MT is the wrong task.

---

## Block 7 — proper vs common, and keep-source words

*Why is `मेरे पास एप्पल का फोन है` right and `सेब` wrong? What features decide `Polish` vs `polish`?*

| Read | Take away |
|---|---|
| Gorman, Kirov, Roark, Sproat. *Improving homograph disambiguation with supervised machine learning.* LREC 2018. https://aclanthology.org/L18-1215.pdf | One classifier per homograph. Local words, POS, **capitalisation**. Semiotic-class features in the window so two dates look the same. |
| Nicolis, Klimkov, Rona, Shannon. *Homograph disambiguation with contextual word embeddings.* SSW 2021. https://www.isca-archive.org/ssw_2021/nicolis21_ssw.pdf | BERT vector of the token in context + a tiny classifier. One model for `bass` (lexical) and `record` (n/v). Data: [WikipediaHomographData](https://github.com/google/WikipediaHomographData). |
| Yarowsky 1997, “Homograph disambiguation” chapter — **only if Gorman is confusing** | Collocations. The ancestor. http://www.cs.jhu.edu/~yarowsky/ssynth.pdf |
| Bansal et al. Mixlingual G2P for regional entities. Interspeech 2020. https://www.isca-archive.org/interspeech_2020/bansal20_interspeech.pdf | Names in roman CS: LID, then the matching G2P. `Aishwarya` is not MONEY. |

Keep-source is the same encoder head as NER: ORG/PRODUCT stay English (`Apple` → `एप्पल` or Latin `Apple`), common nouns of the matrix language translate (`apple` → `सेब`). Gazetteer + Naamapadam/HiNER/CMEE-IL for the detector; see the data table in [`text_normalization.md`](text_normalization.md).

**Deeper.** Řezáčková et al., Interspeech 2024 (T5 over a closed homograph list). Skip unless the list is huge.

---

## Block 8 — Indic grammars, data, evaluation

*What can you train on tomorrow, and what must you synthesise?*

| Read | Take away |
|---|---|
| Google TN README / [data repo](https://github.com/rwsproat/text-normalization-data) | TSV: class, written, spoken. English/Russian/Polish. American verbalisations. Only large public set. |
| Proteno Tamil split (same paper as Block 5; clone https://github.com/amazon-science/proteno) | Only public Tamil written→spoken set (~30k sentences). |
| NeMo Hindi TN PRs / [toolkit](https://github.com/NVIDIA/NeMo-text-processing) — skim class list and `hi` test files, not the Pynini | Hindi cardinal/date/money/measure/telephone; lakh/crore. `hi_en` is **ITN**. Ordinals/addresses weak. Teacher, not eval. |
| [indic-numtowords](https://github.com/AI4Bharat/indic-numtowords) README | `variations=True` → डेढ़ सौ and एक सौ पचास. No Bhojpuri. |
| **SLP3 Ch. 16.6** | WER. One reference punishes a legal variant (`एप्पल` vs `Apple`, “twenty nineteen” vs “two thousand nineteen”). |
| Zhang, Bartley, et al. *A chat about boring problems.* ICASSP 2024. https://arxiv.org/html/2309.13426 — **§2 error taxonomy and Table 2** | Format / paraphrase / unrecoverable. Most “errors” are felicitous. Score variants as correct. GPT-4 still not a verbaliser: residual problem is disambiguation. |

**Deeper.** PolyNorm, EMNLP 2025 industry — prompt design across languages; **no Indic** in the bench. Sproat, *Boring problems are sometimes the most interesting,* Computational Linguistics 2022 — the polemic the ICASSP paper answers; 8 pages, worth it.

Hand-check protocol and Bhojpuri plan: [`text_normalization.md`](text_normalization.md) §2.

---

## Block 9 — the synthesizer you are feeding

*What does the TTS assume you already did?*

| Read | Take away |
|---|---|
| **SLP3 Ch. 17.1, 17.3, 17.4** | Zero-shot TTS: text tokens + a few seconds of voice → codec tokens. Text is supposed to be words. Skip 17.2 (RVQ) unless you train the codec. |
| **SLP3 Ch. 15.1–15.3** | Phones and prosody. Correct words, wrong language: English stress on `एप्पल`, Hindi rhythm on an English span. Stop before the mel spectrum. |

**Deeper, only if Part 3 cloning is in scope.** Zhang, Weiss, Zen et al. 2019, *Learning to speak fluently in a foreign language.* https://arxiv.org/abs/1907.04448 — speaker vs language. That is the voice, not TN.

---

## LLMs as the ranker (read with Block 5 or 8, not first)

| Read | Take away |
|---|---|
| **SLP3 Ch. 8.1** | Instruction / in-context examples. Long prompts lose the middle. |
| ICASSP 2024 (Block 8) + PolyNorm | Two examples **per class**, including Apple/सेब and `the`/थे. Self-consistency on a **short candidate list**. Never open-ended rewrite. |

---

## One-sitting subset (~4 hours)

1. SLP3 Ch. 2.6–2.8 (tokenisation).
2. CS224S lecture 15 slides.
3. Kestrel architecture + `semiotic_classes.proto` field comments.
4. SLP3 18.3 and 18.6 (spans, F1).
5. Sproat & Jaitly 2017 §1–2, then Zhang 2019 covering-grammar idea (or Bakhturina 2022, which is shorter).
6. Gorman 2018 or Nicolis 2021 (homographs).
7. One Indic piece: NeMo Hindi class list **or** Proteno Tamil §5.2.

Then you can read [`architectures.md`](architectures.md) as design, not as a paper dump.

---

## Skip (wrong task, even if the title matches)

| Source | Looks like | Actually |
|---|---|---|
| SLP3 21.4–21.7 time | Dates | Calendar semantics, not how to say `3:15`. |
| SLP3 Appendix D spelling | “Normalisation” | `whats ur name` → `what is your name`. Run **before** TN on roman chat. Does not classify `1995`. |
| Social-media TN (WNUT, `cul8r`) | TN | Orthographic cleanup, not spoken form. hinglishNorm is this: useful for roman repair, not rupees. |
| SLP3 17.2 codec; Ch. 11 RAG; 12 agents; 22–26 | Nearby | Off-path. |
| ITN blogs / Thutmose as if it were TN | Spoken → written | Opposite direction. Steal the **closed tag inventory**, not the task. |
| End-to-end TTS papers as a TN substitute | “the model will learn it” | Zhang 2019: it will learn to be fluent and wrong. |

---

## Suggested mark-up while you read

On a handful of real agent strings, tag each span with `{class, lang, keep_source, script}` before you write code. If you cannot fill those four fields, you are not done with Blocks 1–7.

```
₹2.5 cr     MONEY   hi   verbalise   Deva     → दो दशमलव पांच करोड़
1947        YEAR    en   verbalise   Latn     → nineteen forty-seven
the         HOMGR   hi   copy        Deva     → थे
Apple       KEEP_EN en   translit    Deva     → एप्पल     (not सेब)
meeting-ல   PLAIN   en+ta copy       Latn+Taml
```
