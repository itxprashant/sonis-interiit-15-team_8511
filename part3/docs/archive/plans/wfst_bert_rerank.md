# Plan: WFST n-best + BERT context scoring vs plain weighted WFST

Status: planned 2026-11-02. First pieces exist (`normaliser/wfst/` cardinals, MEASURE prototype, n-best API;
`normaliser/lexicon.py`; zero-shot probe in `experiments/LOGBOOK.md`). Experiments live in `experiments/wfst_vs_bert_rerank/`.

## 1. Idea

The tagger says *what* a span is. A grammar (pynini WFST) then lists *every* way to say it; the hand weights give a ranked
list, top-k = 5. Where the list has a real choice, a context scorer re-ranks it using the surrounding words:

```
raw text -> tagger (type, lang) -> parser -> WFST n-best (k=5, costs) -> context scorer -> best reading -> TTS
                                                     ^ hand weights are the prior; the scorer adds the sentence
```
This is the "shallow fusion / reranking" pattern from the WFST crash course (§12, §13.4) and the Kestrel split
(tag, then verbalise). The grammar guarantees every candidate is a legal reading (no hallucinated numbers); the scorer only chooses.

## 2. Where the choices are (what the n-best must contain)

| Class | Candidates the WFST lists | What context decides |
|---|---|---|
| CARDINAL / ORDINAL / FRACTION | reading language (en / hi / ta); Indian vs international grouping; ordinal agreement forms | language of the surrounding sentence, formality |
| MONEY | reading language; "ढाई करोड़" vs "दो दशमलव पाँच करोड़"; currency word; per-unit forms | language, register |
| MEASURE | number language x unit language (3x3 = 9 combos), unit word variants, singular/plural | language mix of the sentence, unit ambiguity (`C`, `m`, `min`) |
| DATETIME | cardinal vs ordinal date ("fifteen August" / "fifteenth of August"), 24 h vs "सुबह दस बजे", year pairs ("twenty twenty-six") | register, language |
| RANGE | "to" / से / முதல்…வரை; endpoint readings | language |
| ID / PHONE / EMAIL | digit grouping, "double/triple", "zero" vs "oh" | mostly style; low value, may stay unscored |
| ABBREVIATION | lexicon expansions (St. = Saint | Street, Dr = Doctor | Drive) | the neighbouring words: **the main use of context** |
| LETTERS | spelled ("O T P") vs word-like ("sim") from `acronyms.tsv` readings `either` | Hinglish context, frequency |
| NAME / PLAIN | xlit n-best (already learned, context-aware); not a WFST case | n/a |

Candidates must be **distinct readings** (`normaliser/wfst/nbest.py` dedupes via the output acceptor). Ties in hand cost are
deliberate: they mark the places the scorer should decide. Coverage of the grammar is tracked as oracle@k (section 5).

## 3. Scorers to compare

| id | Scorer | Training | Notes |
|---|---|---|---|
| **A0** | plain weighted WFST: 1-best by hand cost; tie broken by the tagger's `lang` head | none | the baseline. Includes `lang`-conditioned costs |
| A1 | zero-shot MLM pseudo-log-likelihood (MuRIL) of the candidate in its sentence | none | probe 2026-11-02: right on Hindi sentences, **script-biased** on English ones. Expect to lose; kept as the floor for "BERT, no training" |
| A2 | **cross-encoder, no custom head**: `[left] [SEP] candidate [SEP] [right]` -> MuRIL -> linear on `[CLS]` -> score; trained pointwise (binary) or listwise (softmax over the k candidates) | grammar-generated candidates, label = reading in `accepted(f)` | simplest trained option |
| A3 | **custom span head, inside the tagger**: encode the sentence once; span-pooled vector `h`; each candidate embedded by the same encoder (mean-pooled tokens); score = `h . W . e(candidate)` listwise over k; shared with the existing type/lang heads | multi-task with the tagger loss | one forward pass per sentence, cheapest at inference; couples the scorer to the tagger |
| A4 | causal LM scorer (Qwen3-4B-Instruct, Gemma-4-e4b, Sarvam-m, on the cluster): mean token log-prob of the full sentence with the candidate substituted; zero-shot first | none (LoRA only if the gap is real) | stronger Hinglish prior, 10-50x slower |
| A5 | log-linear combination: `cost_wfst - w * score_A2/A3/A4`, `w` tuned on dev | tune 1 scalar | usually the best: keeps the grammar prior where the scorer is unsure |

Models: MuRIL (`google/muril-base-cased`, already on the cluster at `.../tagger_heads_a100/muril-base-cased`, our tagger backbone) for A1-A3;
LMs from `.../workdir/models/` for A4. Everything offline on the cluster (`docs/cluster.md`).

## 4. Data (no leakage)

- **Train / dev:** the 1,960 templates expanded by `build_set` (seed 1234; same expansion the tagger uses) into replies whose facts have
  specs. For each fact: candidates = WFST top-5 for that spec; label = candidate in `accepted(f)` (the Appendix-B accepted
  readings, `normaliser.p3lib.accepted`). Hard negatives are the *other languages' readings* and near readings, which is the real decision.
- **Reading-language labels are noisy** (template writers' choice; agree with a fixed rule only 62.7% of the time; see
  `experiments/tagger_heads_ablation/README.md`). So train on **accepted-set membership**, not on a single gold language.
- **Test:** the 500 handwritten replies (never used for training or tuning), fact-level and end-to-end. Abbreviation tokens:
  the LETTERS / ABBREVIATION tokens of `token_gold_425` (98 + 31 tokens; small, report counts with the numbers).
- **Abbreviation expansion data:** none exists in bulk. Seed from the lexicon (`titles.tsv`: St./Dr./Sr. ties), generate sentences
  with an open LLM from the lexicon + domain templates, keep the lexicon reading as the label (record the generator in the data manifest).

## 5. Metrics

1. **oracle@k** (k = 1, 3, 5): fraction of facts with an accepted reading in the WFST top-k. Upper bound for any scorer; also the grammar coverage metric.
2. **Top-1 reading accuracy** (reading in `accepted(f)`), per class, per language pair, per tie-vs-no-tie facts (the interesting subset).
3. **MRR** of the first accepted reading.
4. **End-to-end:** frontend text-level score on 500 replies (`frontend_pipeline/eval/text_e2e`, `p3score.fact_said`): reply score, fact accuracy. Audio bench later (OmniVoice + 3 ASR) for the finalists.
5. **Cost:** ms per reply (CPU and A100), parameters, extra memory.
6. Paired bootstrap 95% CI on all differences vs A0 (the repo's scorer has `paired_boot`).

## 5b. Experiments

| id | Compare | Hypothesis | Decision |
|---|---|---|---|
| E0 | oracle@1/3/5 of the grammar alone; A0 accuracy | many facts are *not* ambiguous; coverage gaps are where we lose | fix grammar gaps before any scorer work |
| E1 | A0 vs A1 | zero-shot MLM scoring is worse than the hand weights (probe) | confirms we need training |
| E2 | A0 vs A2 (pointwise vs listwise loss; 1 vs 3 epochs) | a trained cross-encoder fixes language-of-reading choices | baseline for the "BERT scoring" claim |
| E3 | A2 vs A3 (custom span head) | A3 matches A2 at ~1/5 the inference cost | pick A3 if within 0.5 pt, else A2 |
| E4 | k = 1, 2, 3, 5, 8 candidates | k = 5 is enough; accuracy saturates | choose k |
| E5 | A0 vs A5 (WFST cost + w * score) | interpolation beats either alone | production candidate |
| E6 | A4 zero-shot (and LoRA if promising) on ABBREVIATION / LETTERS ties | an LM prior is needed for abbreviation expansion beyond the lexicon | decide whether abbreviations need an LM |
| E7 | ablate context window (0, 3, 6, full sentence) | most of the gain comes from +-3 words | set inference window |
| E8 | robustness: ASR-style noise, ALL-CAPS, missing punctuation, mixed Hinglish spelling | scorer does not collapse off-distribution | go / no-go |

## 6. Build order (the grammars the n-best needs)

1. DONE: cardinal FSTs en / hi / ta (Indian grouping, Tamil sandhi as rewrite rules), exact against `p3lib` on 81k values. `normaliser/wfst/numbers.py`.
2. DONE (prototype): MEASURE with a 3x3 language lattice, n-best API, tables from NeMo/Kenpath (Apache-2.0, `normaliser/data/tables/NOTICE`).
3. NEXT: curate the unit tables (NeMo has `m -> M`, singular only), plurals, compound units (km/h), decimals, Tamil case suffix; then ORDINAL, MONEY (currency moves to the end, per-unit), DATETIME, RANGE.
4. LATER / optional: ID, PHONE, EMAIL stay Python unless the scorer needs their alternatives.
5. Each grammar ships with a differential test against `p3lib` (`accepted(f)` set equality, not just the 1-best) in `normaliser/wfst/tests/`.
6. Lexicon (abbreviations): v0 done (185 acronyms with reading policy, 75 title rows, mined caps/lower statistics `acronym_stats.tsv`).
   NEXT: hand-review by Hindi and Tamil speakers; grow `titles.tsv` for address / org / honorific forms; wire `LETTERS` spelling and title expansion
   into the grammar as WFSTs (`either` readings and `St.`-style ties become the first real rerank cases).

## 7. Findings so far (2026-11-02)

- Cardinals are fully deterministic and match the reference renderer exactly in all three languages.
- The abbreviation problem is smaller than expected and mostly a *classification* problem: in `token_gold_425`, ABBREVIATION is only
  honorifics (Mr / Mrs / Dr / Ms) and LETTERS is domain acronyms (OTP, EMI, UPI, PAN, KYC). The hard cases are **shouted words**
  (`AAPKA`, `HAI`, `PLEASE`: caps ratio < 0.1 in the pool) and **homographs** (`IPO` vs Tanglish "ipo" = now, `IT`, `PM`, `AM`, `ID`).
  Mined statistics (`acronym_stats.tsv`) are a ready feature for the tagger.
- Zero-shot MuRIL scoring is script-biased: it prefers Devanagari readings even in English sentences (experiments/LOGBOOK.md).
- NeMo tables need curation before use (`m -> M`, no plurals).

## 8. Risks

- Grammar coverage (oracle@5 < 98%) caps everything: measure it first (E0).
- Training labels come from `accepted(f)`, which is a set: the scorer may learn to prefer *any* accepted reading; evaluate top-1 membership, not exact string.
- A learned scorer that only memorises template phrasing: dev uses held-out templates (`tpl_split`); test is handwritten.
- PS rule: contribution must include trained weights (scorer and tagger count); data generated with open models only, recorded in the manifest.
- Latency: A2 needs k forward passes per ambiguous span; batch them, and skip scoring when the n-best has no tie (most facts).
