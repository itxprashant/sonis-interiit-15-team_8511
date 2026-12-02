# Tagger annotation (v1)

Research dump. Live bake-off: [`experiments/tagger_bakeoff/const.py`](../../experiments/tagger_bakeoff/const.py). Agent map: [`docs/tagging.md`](../../docs/tagging.md).

How we turn `dataset_generation/data/tagging_pool/{train,val,test}.jsonl` into gold-shaped span records under `tagger/annotation_guideline.md` / `shared/semiotic.py`. Companion to [`harvest_plan.md`](../research/harvest_plan.md) (carriers) and [`architectures.md`](../../research/literature/architectures.md) (production frontend). This file is the annotation *pipeline*, not the verbaliser.

Harvest already wrote **30,136** carriers (target was 40k; IndicCMix gated) and split them seed **4**: train 25,664 / val 1,494 / test 2,978. Those rows have coarse regex classes only. Scorer val (`frontend_pipeline/data/scorer_val/val.jsonl`, 1,022) has span gold on a **coarser** inventory and is frozen eval — do not train on it, do not harvest it, do use it as a *proxy* bake-off after `scorer_bucket` projection.

**Goal.** Rank annotators on a **small** held-out set first (`dataset_generation/data/tagging_pool/exp.jsonl`, 100 per language). Do not tag the 30k until a teacher is named. Harvest test stays untouched. The tagged pool later trains the Architecture A encoder. It is not the Inter-IIT scorer val.

---

## Decisions (working — freeze after Phase 2)

| Decision | Call until bake-off says otherwise |
|---|---|
| Atomiser | Proteno split: whitespace, then Unicode-class change, with regex *protect* on IDs / UPI / URLs / `+91` phones / `₹…cr` money. Number every atom. |
| Offsets | Recovered in code from atom indices or exact `surface` match. **Never ask a model for Unicode `start`/`end` integers.** |
| Encoding A (generative) | Index-enriched atoms in the prompt; JSON list of `{i, j, class, lang, …}` over atom indices, constrained by JSON Schema. |
| Encoding B (generative, control) | Inline XML copy of the raw sentence. Offsets from the copy. |
| Encoding C (decision models) | Same atoms. WFST/regex proposes NSW spans. Model answers typed questions: merge leftover pairs, then class / lang / style / kind. |
| Primary bake-off models | Encoding A: Gemma 4 31B-IT, Sarvam-30B, Qwen 3.5 27B, Dhee-NxtGen-Qwen3-Indic 4B. IDs in `experiments/tagger_bakeoff/const.py`. Thinking off. System 1 (Clef/Laya) parked. |
| Arms | `dhee` → `qwen` → `sarvam` → `gemma`. Suite unloads between models. `--system regex` is the CPU floor. |
| Also later | Clef, Laya, GLiNER2.5-multi, WFST L1 — parked until Encoding A names a teacher |
| Ranking set | **exp**: 100 rows per `en,hi,ta,bho` from harvest val then train, seed 4, inject ≤25%. English from hi-en/ta-en (~50/50). Never harvest test. Human T0 256 is *after* a teacher is cheap to name |
| Schema | `tn.semiotic.SemioticSpan` is the only legal record. Invalid class/style/kind is a parse fail, not a near-miss |
| Seed | 4, via `shared.rng.rng_for`. JSONL: `ensure_ascii=False`, `sort_keys=True` |
| Compute | This box has no NVIDIA GPU. Four LLMs run on **EC2 `g6e.xlarge`** (1× L40S 48 GB, ~$1.86/h). Sequential unload. Not SageMaker. |

---

## What already exists

| Piece | Path | Role in this plan |
|---|---|---|
| Class set + attributes | `shared/semiotic.py` | Validator. 21 classes, closed `style`/`kind`/`agreement`/`field_order`/`endpoint` |
| Annotator instructions | `tagger/annotation_guideline.md` | GoLLIE-style guideline. 16 worked examples. Quality checklist at the end |
| Coarse regex proposer | `dataset_generation/data/harvest/coarse.py` | Cheap NSW candidates. Not gold. Already on every pool row as `coarse_classes` |
| WFST L1 | `frontend_pipeline/eval/scorer/systems/wfst_tagger.py` | NeMo EN/HI + Kenpath TA. Baseline proposer. Class F1 **0.496** on scorer val (PLAIN dropped) |
| L1 metric | `frontend_pipeline/eval/scorer/metric/l1.py` | Char IoU ≥ 0.5, greedy 1–1. Extend with style/kind/suffix/agreement heads |
| Digit fold | `shared/preprocess.py` | Devanagari/Tamil digits → ASCII before matching patterns |
| Pool / splits | `dataset_generation/data/tagging_pool/{pool,train,val,test}.jsonl` | 30,136 / 25,664 / 1,494 / 2,978 |
| Exp bake-off | `dataset_generation/data/tagging_pool/exp.jsonl`, `experiments/tagger_bakeoff/` | 100/lang, seed 4. `python -m experiments.tagger_bakeoff` |
| Scorer val | `frontend_pipeline/data/scorer_val/val.jsonl` | 1,022 items, coarser `scorer.schema.CLASSES`. Proxy only |

Harvest plan already said gold comes from “WFST + 12B + human on the hard slice.” This file replaces the unspecified 12B with a bake-off, and makes the 12B/27B a *span tagger*, not a verbaliser.

---

## Why this is not NER

A CoNLL PERSON/LOC tagger emits `(start, end, type)`. We emit a **Kestrel-style record**:

```
surface, start, end, class, lang, style, suffix, agreement, kind, field_order, endpoint
```

plus sentence `matrix_lang`. Differences that break off-the-shelf NER recipes:

1. **Spans are operations, not entities.** `1995` is YEAR or DIGIT or CARDINAL from context. `1/4` is DATE or FRACTION. GLiNER type strings help; they do not disambiguate.
2. **One span, one class, no overlap.** Currency + number + scale stay together (`₹2.5 cr`). Tokenisers that split on Unicode class *must* merge.
3. **`lang` is spoken language, not script.** Roman Hindi is `lang=hi`. `₹500` in a Hindi sentence may be `hi` or `en`.
4. **Attributes are closed and class-conditional.** `kind` is required on IDENTIFIER and illegal elsewhere. `style=quarter` is legal on MONEY, illegal on DATE.
5. **`suffix` is a substring of `surface`.** Decision models cannot generate it. Regex or a closed Tamil inventory must.
6. **PLAIN is sparse.** Ordinary words are omitted. Brands, names, and `meeting-ல` are the PLAIN exceptions. Metrics drop PLAIN on both sides (Zhang’s semiotic-class split), but we still need those exceptions tagged.
7. **Bhojpuri has no public TN taxonomy.** Classes are Hindi’s. `lang=bho`. Morphology on `agreement` / `suffix`.

So: **propose atoms → merge into spans → classify → fill attributes → validate.** Generative models can do 2–4 in one string. System 1 models can only do 3–4, and only if 1–2 are given.

---

## Research: how models point at spans

Semin, Dušek, Kasner, *Strategies for Span Labeling with Large Language Models* (INLG 2026) is the taxonomy. Three families, plus our fourth (split-then-merge, which they do not name because it is a System 1 pattern).

### 1. Tagging — copy the sentence, mark spans

| Variant | Shape | Citations |
|---|---|---|
| Custom markers | `@@Rs 2.5 cr##MONEY` | Wang et al. 2025 |
| XML / HTML | `<MONEY lang="hi" style="point">₹2.5 cr</MONEY>` | Treviso 2024; Zhan et al. 2026 (inline XML/bracketed **best** among five generative NER formats) |
| BIO per token | `(Rs, B-MONEY) (2.5, I-MONEY) …` | Obeidat 2025. Ramponi 2025 discarded BIO for LLMs — models lose the sequence |

**Wins.** Robust in INLG 2026 (TAG 73–89 F1 on NER vs INDEX 19–53). Offsets fall out of the copy if the copy is faithful. Attributes ride on the tag. Nested attributes (`lang`, `style`) fit XML naturally.

**Loses.** O(n) output tokens. LLMs “fix” the copy (NFC, hyphen spaces, native digits, Latin punctuation). INLG: requiring exact copy drops F1 ~9 points; they fuzzy-align, which we **cannot** — `surface` must equal `text[start:end]`. Code-mixed Tamil (`meeting-ல`) is a copy-fail magnet.

**Use as Encoding B.** Ask for XML on the *original* string. If the copy fails NFC/exact match, the row is a parse fail and retries under Encoding A.

### 2. Indexing — emit numbers

| Variant | Shape | Result |
|---|---|---|
| Character offsets | `[12:21]=MONEY` | Hasanain 2024 abandoned it. INLG INDEX: 19–27 F1 on 8–24B models. Models cannot count graphemes |
| Word indices, unnumbered input | `[2:5]=MONEY` | Still guessing |
| **Index-enriched** | Prompt shows `[0]refund [1]Rs [2]2 [3]. [4]5 [5]cr` → `{i:1, j:5, class:MONEY}` | INLG: +24–52 F1 over raw INDEX. Still behind TAG/MATCH on weaker models |

NuNER (Bogdanov et al., EMNLP 2024) independently: “we do not ask [the LLM] to return the position … LLMs are not good at counting.” They recover offsets by exact string match.

**Do not** put `"start": 12, "end": 21` in the Gemma schema. That is the current `tagging_prompt.md` output shape, and it is the wrong interface for a generative model. Keep it as the *on-disk* schema; the model emits atom indices or marked text, code writes `start`/`end`.

**Use as Encoding A.** Pre-number Proteno atoms. JSON over `[i, j)`. Constrained decoding: `i`, `j` must be integers in `0..n`, `i < j`, labels from the enum.

### 3. Matching — emit the substring, recover offsets

JSON `[{"surface": "₹2.5 cr", "class": "MONEY", "lang": "hi"}]`. Offsets from `str.find`. Ambiguous repeats (`the`, `1`, `1995`) need `occurrence`. INLG MATCH is token-cheap and competitive on NER (74–87 F1). Failure mode: the model normalises the span (`Saint-Gaudens` vs `Saint - Gaudens`). LOGITMATCH (same paper) constrains logits so `surface` is a contiguous input token span — eliminates match errors, keeps F1.

Lepagnol et al., *Format Matters* (LREC 2026): JSON vs XML vs key-value swings **2–46 F1** on the same model. Pick the format on a 32-row slice, do not assume JSON.

Zhan et al. 2026: inline bracketed / inline XML beat category-grouped JSON and **offset-based JSON** (the last is our tagging prompt).

**Use as a decoder constraint on Encoding A**, not as a third encoding. Combine JSON Schema (structure) with LOGITMATCH or atom-index enums (grounding). Guidance / Outlines / XGrammar (JSONSchemaBench, 2025) enforce the schema; they do **not** enforce that a string field is a substring of the input — that is LOGITMATCH’s job, or atom indices which cannot drift.

### 4. Split-then-merge — System 1 / Proteno

Tyagi et al., *Proteno* (NAACL 2021 industry). Tokenise without a model: split on space, then on Unicode-class change. `1/1/2020` → five tokens. `$2.5 cr` → `$`, `2`, `.`, `5`, `cr`. Classify each token (CRF / BiLSTM / Transformer); merge by label. Money is the exception: do not split `$45.18` before classify. Tamil WER 3.3 on 30k sentences with ~3 coded rules.

This is the native interface of **decision models** (Laya, Clef, Jev): they score options, they do not extract spans. Give them atoms + “merge with next?” + “class of this group?”.

Unified English frontend (arXiv:2305.10666): 19 classes × BIES = 77 tags, then **rules transcribe**. They state the failure of asking the net to say `911`. Same split we already believe: tagger classifies, grammar talks.

Zhang et al., CL 2019: sentence context once; per-token seq2seq only on HARD tokens; covering grammar on the decoder. Full-sentence Transformers are the wrong bias because you cannot attach an error to a span. For *annotation* we still want span records, which is Zhang’s point.

Thutmose (Antonova et al., Interspeech 2022): inverse TN as KEEP / DELETE / replace-from-closed-inventory. Forward analogue for us: emit an **operation** (class + attributes), never a spoken string.

GLiNER (Zaratiana et al., NAACL 2024) / GLiNER2 (EMNLP 2025 demos) / GLiNER2.5 (2026): bidirectional encoder matches type embeddings to span embeddings. GLiNER2.5-multi (`fastino/gliner2.5-multi-v1`, 287M, mDeBERTa) adds span *attributes* and a schema API. Boundary extractor, not a width grid; spans up to the window. This is the encoder-native way to do “open type + attributes” without generation.

GoLLIE (Sainz et al., 2023): fine-tune a code LLM to follow **annotation guidelines**. Ablation: detailed guidelines are the gain. Our `tagging_prompt.md` is already that document. Do not shrink it to a one-line instruction for Gemma.

UniversalNER / NuNER: GPT-3.5 annotates web text, then a small encoder is trained. That is our Phase 4 → Architecture A path. NuNER recovered offsets by string match; we should not repeat their offset-from-LLM mistake.

ICASSP 2024 (*A chat about boring problems*): few-shot GPT-4 + self-consistency beat Kestrel on felicity, still produced **9 unrecoverable errors vs Kestrel’s 1** on 7,551 sentences, including inserting `crore` on a broken Indian grouping. Two examples *per class* beat a long prompt; past ~2k prompt tokens, lost-in-the-middle. Their conclusion: add a class filter. For us: the LLM is allowed to pick a class, not to verbalise.

Bhat & Varma, Eval4NLP 2023: off-the-shelf multilingual LLMs as Indic annotators are **not** a drop-in for NLI/news; sentiment was the only easy task. Treat Tamil and Bhojpuri as the languages that will fail first.

---

## Research: System 1 vs System 2

Kahneman’s labels, as used by Typesafe **Jev / SystemOne** and Cloudflare **Clef** (blog, 2026-10-01).

| | System 1 — decision / encoder | System 2 — generative LLM |
|---|---|---|
| Output | Probability over a schema you pass in | Tokens |
| Extraction | **Cannot** invent span boundaries | Can mark or list spans |
| Attributes | Closed enums only (`choice` / `noul` / `score`) | Free `suffix`, JSON, XML |
| Latency | Clef ~209 ms median; Clef-flash ~39 ms; Laya ~6 ms (Cloudflare Decision Index) | Seconds, grows with output length |
| Failure | Wrong option, well-formed | Unparseable JSON, drifted copy, hallucinated offsets, invented class |
| Calibration | Clef trained with Brier + RLCD | Logprobs exist but are not a schema |

Clef vs Laya on that index (same table): BANKING77 macro-F1 **Clef 94.2 / Laya 14.3**; CLINC150 **97.4 / 3.2**; BFCL case-exact **98.5 / 38.1**. Laya is a different quality class. It is still the right *shape* (typed decisions, Apache 2.0, 322M, CPU), and it is the only one that will run on this machine.

**Hard limit, both Clef and Laya:** they cannot emit `suffix="ல"`. They can pick `ல` from a closed list. Tamil case/clitic inventory in the tagging prompt is small (`ல`, `ஆ`, `க்கு`, `லயே`, `இல்`, `ஆம்`, `வது`, `ம்` and hyphenated forms). Hindi/Bhojpuri ordinal suffixes (`वां/वीं/वें/वाँ/वा`) are also closed. **Regex-from-surface after class is known is the default suffix path**; the model only confirms.

Clef joint head attends across questions, so `class=IDENTIFIER` and `kind=upi` can constrain each other in one forward pass. Laya scores questions independently (one sequence per question). Prefer Clef when several attributes must be consistent.

Clef cap: **64 questions per request**. A 40-word Proteno split can exceed 50 atoms. You cannot ask merge + 21-way class per atom in one call. So Encoding C is **propose first** (WFST/regex/GLiNER), then ≤64 questions on those candidates, not a full lattice over every atom.

---

## Atomiser (shared by every encoding)

Deterministic. No model. Same idea as Proteno §3, with Indian-agent protects.

```
NFC
fold_native_digits          # already in shared/preprocess.py
protect                     # regex spans from coarse.py + IDENTIFIER shapes
split remaining on \s+
split remaining on Unicode category change
reattach known Tamil clitics if they were split off a Latin/digit stem
number atoms 0..n-1
```

Protect list (do not split these; they are already one span):

- MONEY with `₹`/`Rs`/`INR` + number + optional `cr`/`crore`/`lakh`
- TELEPHONE `+91…` and 10-digit mobiles
- IDENTIFIER: PAN, IFSC, vehicle, UPI `*@ok*` / `@ybl` / `@axl`, `PNR \d+`, Aadhaar 4-4-4, PIN 6
- ELECTRONIC: URL, non-UPI email
- TIME `\d{1,2}:\d{2}`
- DATE `\d{1,2}[/-]\d{1,2}([/-]\d{2,4})?` — still ambiguous class; do not split the slash

Worked atomisation:

```
உங்கள் meeting-ல 4:30க்கு ₹2.5 cr refund உண்டு
```

| i | atom | note |
|---:|---|---|
| 0 | `உங்கள்` | |
| 1 | `meeting-ல` | protect clitic; one PLAIN later |
| 2 | `4:30க்கு` | TIME protect + suffix stays on the token |
| 3 | `₹2.5 cr` | MONEY protect |
| 4 | `refund` | |
| 5 | `உண்டு` | |

```
pay 1 lakh to rahul@okicici
```

| i | atom |
|---:|---|
| 0 | `pay` |
| 1 | `1` |
| 2 | `lakh` |
| 3 | `to` |
| 4 | `rahul@okicici` |

Merge of `1`+`lakh` is the model’s job (MONEY). The UPI handle never splits.

Atom records are the only way Encoding A and Encoding C share an alignment. Store them on every prediction row so a human can see what the model saw.

---

## Attribute packing

| Field | System 1 | System 2 | Fallback |
|---|---|---|---|
| `class` | `choice` over 21, or two-step PLAIN/NSW then NSW type | enum in JSON/XML | WFST coarse |
| `lang` | `choice` `{en,hi,ta,bho}` | enum | script majority, then IndicLID on the span |
| `style` | `choice` **filtered to `ALLOWED_STYLES[class]`** | enum, schema-constrained | `default` |
| `kind` | only if class=IDENTIFIER; 9-way | same | regex shape (PAN/IFSC/UPI…) |
| `field_order` | DATE/TIME/RANGE only | same | `dmy` / `hm` for Indian agent text |
| `endpoint` | RANGE only | same | class of the two ends |
| `agreement` | three small choices, hi/bho only | object | leave null unless ordinal/cardinal in Devanagari |
| `suffix` | closed inventory `choice` | string field | **regex: longest known tail that is a suffix of `surface`** |
| `matrix_lang` | one sentence-level `choice` | field on the object | harvest `matrix_lang` |

Hierarchical class for Laya (option budget ~20, descriptions truncate):

1. `nsw?` noul
2. if yes: `numeric | temporal | id-like | letters-like | other`
3. then the 4–8 way leaf

Clef’s 21-way BANKING77 score says a flat 21-way class question is fine for Clef. Use flat for Clef, hierarchical for Laya.

Illegal combinations (`style=quarter` on DATE, `kind` on MONEY) are masked out of the option set at request time. That is the covering-grammar idea applied to annotation.

---

## Models

### Must run (user request)

| Model | HF / API | Size | Kind | Why it is in the bake-off |
|---|---|---|---|---|
| **Gemma 4 31B IT** | `google/gemma-4-31B-it` | 31B dense, 256k, Apache 2.0 | System 2 | Successor to Gemma 3 27B. Native system role. Thinking **off** for tagging. 4-bit ~18 GB. Needs GPU |
| **Clef** | `Cloudflare/clef` | Qwen3.8-27B frozen + joint schema head, 64k, Apache 2.0 | System 1 | Jev/SystemOne API. Prefill-only, calibrated probabilities, joint attributes. 64 questions/call. **Cannot extract spans.** Tamil/Hindi ride the Qwen backbone, untested on Bhojpuri |
| **Laya multilingual** | `convaiinnovations/laya-multilingual` | mmBERT-base 322M, 1k ctx default (encoder to 8k), Apache 2.0 | System 1 | Same typed-decision idea, CPU, ~6 ms. Tamil **0.250** on their own card. Option descriptions share a 256-token head — keep ≤20 options. Uncalibrated until you refit (ECE 0.31 → 0.11). Zero-shot typed-decisions ~chance (0.34) |

Clef-flash (`Cloudflare/clef-flash`, Qwen3.5-9B, ~39 ms) is an optional Encoding C control (`--system clef_flash`). The bake-off teacher candidate is full Clef. If flash later matches Clef on T0 class F1 within 2 points, freeze flash for the 30k.

### Indic / multilingual generative (run if T0 disagrees or Gemma is weak on ta/bho)

| Model | HF | Size | Notes |
|---|---|---|---|
| **Sarvam-M** | `sarvamai/sarvam-m` rev `01534a53c46f2788e392dbb3d994e0fa8f04d3fd` | 24B | Already the L2 ranking baseline. Indic-post-trained Mistral-Small. Thinking **off**, same as Appendix C. Do not change the revision mid-bake-off |
| **gnani-evon-v3.3** | `gnani/gnani-evon-v3.3-30B-A3B` | 30B MoE / 3B active | Best public MILU among listed Indic models (ta 78.1 vs Sarvam-30B 65.6). 128k. Strong extractive-QA claim — worth a T0 shot on Tamil mix |
| **Krutrim-2-instruct** | `krutrim-ai-labs/Krutrim-2-instruct` | 12B | Indian-context DPO. Smaller GPU. Likely weaker JSON discipline |
| **Qwen3.8-27B** (instruct if released) | Clef’s backbone as a *generative* control | 27B | Isolates “Qwen as LLM” vs “Qwen as Clef head”. If generative Qwen ≈ Gemma and Clef ≫ both on Encoding C, the head is the gain |
| **Gemma 3 12B IT** | `google/gemma-3-12b-it` | 12B | Cost control. IndicGenBench 61.7 vs 63.4 at 27B — small drop |
| **Param2** | BharatGen, 17B MoE / 2.4B active | 22 scheduled languages, **no Bhojpuri**. Include only if weights are actually loadable |

Skip as annotators: Navarasa (Gemma-7B alpaca SFT, 2024, too small, translation-tuned), Hex1 4B, Sarvam-1 2B (completion-only), Airavata/OpenHathi (Llama-2 era). Useful later as *student* encoders, not teachers.

Bhojpuri: none of the above advertise it. Hindi transfer + the 16 tagging-prompt examples, including worked example 16. Budget extra T0 rows on `slice=bho`.

### Encoder / proposer (System 1 extractors)

| Model | HF | Use |
|---|---|---|
| **GLiNER2.5-multi** | `fastino/gliner2.5-multi-v1` | Zero-shot span proposer with type strings = our 21 classes. Span attributes if the schema accepts `lang`/`style`. CPU. Run as Encoding D |
| **GLiNER-x-large** | `knowledgator/gliner-x-large` | 0.9B mT5 NER. Backup proposer |
| **WFST L1** | NeMo EN/HI + Kenpath TA | Already scored. Class F1 0.496 on scorer val; Tamil looks strong because Proteno-like digits, Hindi/English over-split MONEY |
| **regex coarse** | `dataset_generation/data/harvest/coarse.py` | Floor. Always on |
| **IndicBERTv2 / MuRIL** | `ai4bharat/IndicBERTv2-MLM-only`, `google/muril-base-cased` | **Student**, not teacher. Fine-tune BIO+attribute heads on the LLM-tagged train after Phase 4. This is Architecture A |
| **IndicLID** | AI4Bharat | Sentence/token LID prior for `lang` when the annotator abstains. Not a tagger |

Jev (Typesafe SystemOne) is API-compatible with Clef. Closed weights, unknown size. Skip unless a teammate already has a key; Clef is the open stand-in.

---

## Bake-off arms

Four *encodings*, crossed with the models that can speak them. Not every cell is valid.

| Encoding | Gemma 27B | Sarvam-M / gnani | Clef / flash | Laya | GLiNER2.5 | WFST |
|---|---|---|---|---|---|---|
| **A** index-enriched JSON (atom `i:j` + attributes, constrained schema) | **primary** | yes | no (cannot emit JSON spans) | no | no | no |
| **B** inline XML on a copy of `text` | control | yes | no | no | no | no |
| **C** typed questions on proposed spans (merge + class + lang + style + kind) | wasteful | wasteful | **primary** | **primary** | no | no |
| **D** open-type span extract (type strings = class names) then a second pass for attributes | optional | optional | Clef as pass 2 | Laya as pass 2 | **primary** | proposer only |

Hybrid arms, run after the 2×2 of A-Gemma vs C-Clef:

| id | Pipeline |
|---|---|
| **H1** | regex+WFST propose → Clef labels attributes → Gemma A only on `confidence < τ` or schema fail |
| **H2** | GLiNER2.5 proposes → Clef labels → schema |
| **H3** | Gemma A alone, constrained, no proposer |
| **H4** | atomiser → Laya hierarchical class → regex suffix → schema (CPU floor) |

**Freeze rule.** On T0, rank by (1) schema-valid rate, (2) class F1 with PLAIN dropped, (3) lang F1, (4) style+kind exact on applicable spans, (5) GPU-seconds per 1k rows. Promote a hybrid if it beats the best single model by ≥2 class-F1 points or cuts GPU time ≥3× at ≤1 point drop.

Do not freeze on scorer-val class F1. That number is lossy (`ORDINAL`/`YEAR`/`MEASURE` all bucket to `CARDINAL`/`DATE`) and Tamil is in-domain for Kenpath.

---

## Prompts

### Encoding A (Gemma)

System: the full `tagger/annotation_guideline.md` minus the “Output” JSON-with-char-offsets block. Replace that block with:

```
Atoms are numbered. Return JSON:
{"matrix_lang": "en|hi|ta|bho",
 "spans": [{"i": 0, "j": 2, "class": "MONEY", "lang": "hi",
            "style": "default", "suffix": "",
            "agreement": {"gender": null, "number": null, "case": null},
            "kind": null, "field_order": null, "endpoint": null}]}
i inclusive, j exclusive, atom indices. Omit ordinary PLAIN. Do not emit character offsets.
```

Few-shot: the 16 worked examples, already atomised and converted to `i:j`. That is ~2k tokens of examples plus the guideline — ICASSP 2024’s danger zone. Split:

- Always: guideline (classes + attributes tables + quality checks) + **4** examples retrieved by primary NSW bucket of the *input* (harvest `primary_nsw_bucket`) from a frozen example bank.
- Example bank = the 16 prompt examples + T0 items already tagged (leave-one-out when scoring T0).

Decoding: vLLM / SGLang + XGrammar JSON Schema. Enums from `tn.semiotic`. `i`/`j` integers. Greedy (`do_sample=False`), `max_new_tokens=1024`, thinking off if the model has a think switch.

Post: `surface = concat(atoms[i:j])` with original separators reconstructed from the atomiser’s map into `text`. If concat ≠ `text[start:end]`, fail the row.

### Encoding B (Gemma control)

Same guideline. Output is the original sentence with XML tags. A parser extracts well-formed tags, checks they are substrings, fills attributes from tag attrs. Any copy drift → fail.

### Encoding C (Clef / Laya)

`state` is JSON:

```json
{
  "text": "pay 1 lakh to rahul@okicici",
  "matrix_hint": "hi",
  "atoms": [{"i": 0, "surface": "pay"}, {"i": 1, "surface": "1"}, ...],
  "proposals": [
    {"id": "p0", "i": 1, "j": 3, "surface": "1 lakh", "coarse": "MONEY"},
    {"id": "p1", "i": 4, "j": 5, "surface": "rahul@okicici", "coarse": "IDENTIFIER"}
  ]
}
```

`questions` (Clef, one call):

- `matrix_lang`: choice en/hi/ta/bho
- per proposal: `class`, `lang`, `style` (style criteria filtered by coarse class), `kind` (only if coarse ∈ {IDENTIFIER, DIGIT, ELECTRONIC})
- per adjacent pair of *uncovered* atoms that look numeric/punct: `merge` noul
- `ambiguous_slash`: noul “is 1/4 a date in this sentence?” when a slash proposal exists

Laya: same questions, possibly split across calls (independent scoring). Keep criteria short; Laya truncates option text.

Instructions field: a **compressed** class table (one line per class), not the full markdown. Full guideline overflows Laya’s 256-token head and wastes Clef prefill.

---

## Ranking set: exp (do this first)

Cannot rank annotators on harvest val as it stands — there are no gold spans. Do **not** spend GPU on the 30k, and do **not** wait on a 256-row human T0, to find out that Laya is chance or that Gemma cannot parse JSON.

**exp = 100 rows per language (`en`, `hi`, `ta`, `bho`) ≈ 400 unique**, seed 4, `python -m experiments.tagger_bakeoff sample`.

| Rule | Why |
|---|---|
| Val first, train backfill | ta val is only 74; the rest come from train. Harvest **test never enters** |
| English from `hi-en` + `ta-en` (~50/50) | KEEP_CELLS dropped the exclusive `en` slice. English lives in the mix |
| Stratify on `(script, primary_nsw_bucket)` | Representative without 30k. Inject capped at 25% so templates do not dominate |
| Metrics without gold | `schema_ok` (gate), coarse-regex IoU F1 (floor), pairwise class F1 between arms, fallback rate, all **per `exp_lang`** |

Arms, in suite order. Hybrids reuse cached singles, so Gemma and Clef each run **once** per row:

```
regex | laya | clef | gemma | clef_gemma (τ=0.7) | laya_gemma (τ=0.7)
```

```
python -m experiments.tagger_bakeoff sample
python -m experiments.tagger_bakeoff suite                 # GPU box; caches singles
python -m experiments.tagger_bakeoff suite --systems regex,laya   # this machine
python -m experiments.tagger_bakeoff report
```

`--limit` is only for smoke tests. The recorded bake-off is the full 400.

**T0 = 256 human-tagged harvest-val rows, seed 4**, is the *next* gold, after exp names a teacher. Drawn after the split, from val only (harvest plan: do not burn gold on train). Do not start T0 tagging until schema_ok on exp is high enough that humans are not debugging JSON.

Strata for that later T0, in order, until 256 fill:

| Quota | How |
|---:|---|
| 64 | covering-array phenomena from `frontend_pipeline/data/scorer_val/seed.py` `PHENOMENA` that appear in harvest val (slash date vs fraction, PNR-vs-year, UPI, `meeting-ல`, Apple brand, साढ़े, crore decimal, Tamil suffix, Bhojpuri ordinal) |
| 48 | one row per `(slice, primary_nsw_bucket)` cell that has ≥1 val row |
| 32 | `slice=ta-en` mixed-tamil-latin |
| 32 | `slice=bho` |
| 24 | IDENTIFIER inject (`has_inject=true`) |
| 24 | mix-only / PLAIN-heavy (brands, names) |
| rest | seeded fill from remaining val |

Instrument: the tagging prompt + a tiny TUI or JSONL editor that **writes offsets from selected substrings**, never from typed integers. Double-tag 32 rows (two people or two passes) for IAA; Cohen’s κ on class of matched spans. If κ < 0.7, stop and tighten the prompt, do not bake-off.

Store: `dataset_generation/data/tagging_pool/gold/t0.jsonl` (gitignored like the rest of `dataset_generation/data/tagging_pool/`). Manifest SHA in `dataset_generation/data/tagging_pool/gold/t0.manifest.json`. Schema = tagging prompt output + harvest metadata (`id`, `slice`, `split=val`).

**Scorer-val proxy (optional, Phase 2b).** Run the same annotator on `frontend_pipeline/data/scorer_val/val.jsonl` `raw` fields. Project predicted classes with `scorer_bucket`. Score with existing L1. This checks detection on NeMo/Proteno-like digits. It cannot check `style`/`kind`/`suffix`. Tamil numbers will flatter Kenpath-like proposers — do not pick Clef vs Gemma from this number alone.

**Do not** use harvest test for T0 or for encoding search. Test is the frozen holdout after the pipeline is chosen.

---

## Metrics

Extend `scorer.metric.l1`, do not fork a second IoU. New heads are exact-match on *aligned* spans (same IoU ≥ 0.5 greedy 1–1).

| Name | Gold vs pred | Rank? |
|---|---|---|
| `schema_ok` | fraction of rows that parse and pass `SemioticSpan` | **gate** — below 0.95 the arm is illegal |
| `det` F1 | boundaries, ignore labels | diagnostic |
| `class` F1 | PLAIN dropped both sides | **primary** |
| `lang` F1 | on aligned spans | primary-2 |
| `style_exact` | on aligned spans whose gold style ≠ default or pred style ≠ default | |
| `kind_exact` | gold class IDENTIFIER | |
| `suffix_exact` | gold suffix ≠ `""` | |
| `agreement_exact` | any gold agreement field set | |
| `unrecoverable_tag` | pred class in {MONEY, TELEPHONE, IDENTIFIER, DIGIT} with digit sequence ≠ gold’s digits | kill flag, like L2 |
| `parse_fail` / `copy_fail` / `offset_fail` | INLG error types | |
| `gpu_s_per_1k` | wall clock | tie-break |

Report **per `slice`**. A mean that hides Bhojpuri and ta-en is useless. Same spirit as scorer reports.

Secondary: disagreement rate between the top two arms. Those rows become the human 1,000 later.

---

## Production path (after freeze)

Default hypothesis, to be replaced by the bake-off winner:

```mermaid
flowchart TD
  Raw["harvest row"] --> Atoms["atomiser + regex protect"]
  Atoms --> Prop["WFST ∪ coarse regex proposals"]
  Prop --> Clef["Clef Encoding C: class lang style kind merge"]
  Clef --> Val{"SemioticSpan + digit check + confidence ≥ τ"}
  Val -->|ok| Out["jsonl span record"]
  Val -->|fail| Gemma["Gemma Encoding A constrained JSON"]
  Gemma --> Val2{"schema ok?"}
  Val2 -->|yes| Out
  Val2 -->|no| Quarantine["quarantine for human"]
  Out --> Suf["suffix regex overlay"]
  Suf --> Disk["dataset_generation/data/tagging_pool/tagged/{split}.jsonl"]
```

Order of annotation after freeze:

1. Remaining harvest **val** (1,494 − 256 T0 already gold).
2. Harvest **train** (25,664). This is the student-encoder set.
3. Harvest **test** (2,978) with the frozen pipeline, then human-audit a stratified 400. Test is not used to pick the pipeline.

Human 1,000 (harvest plan): val+test only, ambiguous buckets (`1/4`, year vs PNR, Tamil suffix, brand vs fruit, Bhojpuri ordinal). Disagreement union of Gemma vs Clef is the sampling frame. Two annotators on 100 of those 1,000.

Quarantine budget: cap at 5% of train. If higher, the pipeline is not frozen.

Student (Architecture A): IndicBERTv2 or MuRIL, BIES×class plus linear heads for lang/style/kind, trained on tagged train. That is a later plan. Do not start it until schema_ok ≥ 0.95 and class F1 on T0 ≥ WFST+10 points.

---

## Code (landed)

```
experiments/tagger_bakeoff/
  atomize.py      Proteno split + protect + numbering
  suffix.py       closed inventory; Latin ordinals only after a digit
  questions.py    Encoding C: Clef 21-way, Laya hierarchical leaf
  encoding_a.md   Gemma guideline (atom indices, no char offsets)
  prompt.py       retrieve 4 examples by harvest bucket
  parse.py        JSON / decision answers → SemioticSpan list
  sample.py       100/lang, seed 4, never harvest test
  systems.py      regex, laya, clef, gemma, clef_gemma, laya_gemma
  report.py       schema_ok, coarse proxy, pairwise
  run.py          python -m experiments.tagger_bakeoff sample|run|suite|report
```

Outputs:

```
dataset_generation/data/tagging_pool/exp.jsonl
dataset_generation/data/tagging_pool/exp.stats.json
outputs/tagger_bakeoff/<system>/
  freeze.json         model ids, seed, prompt hash, τ, git
  tags.jsonl
  fails.jsonl
outputs/tagger_bakeoff/report.json
```

Suite caches Clef/Laya/Gemma by row id so `clef_gemma` / `laya_gemma` do not pay a second forward pass. `freeze.json` records git SHA and `prompt_hash`. Prompt drift is a silent eval break.

---

## Compute and cost (400-row suite, not 30k)

This machine: CPU, ~15 GB RAM. Regex and Laya here. Full Clef and Gemma 4 need CUDA.

**Box:** `p5.4xlarge` (1× H100 80 GB, 256 GiB RAM, 100 Gbps) ≈ **$6.88/h** us-east-1. Cloudflare tested Clef on H200; H100 80 GB is the 1-GPU AWS stand-in. Weights are ~55 GB bf16, so an L40S 48 GB (`g6e.xlarge`) **cannot** load full Clef. Suite unloads Clef before loading Gemma 4 31B NF4 (~18 GB).

Optional cheaper card if it exists in-region: `g7e.2xlarge` (96 GB, ~$3.36/h) can hold Clef bf16 + Gemma 4-bit together. Do not use `g6e.xlarge` for this stack.

| Step | Wall clock | Notes |
|---|---|---|
| pip + HF pull | 20–40 min first time | Clef ~55 GB + Gemma 4 ~62 GB. Cached later |
| regex | seconds | Already done here |
| Laya | minutes, CPU | Overlay while GPU downloads |
| Full Clef, 400 rows | 5–15 min | Prefill-only, ~209 ms median on their index; our state is longer |
| Gemma 4 31B 4-bit, 400 rows | 15–40 min | Greedy, thinking **off**, `max_new_tokens=1024`. The long pole |
| hybrids | seconds | Row cache, no extra forward pass |
| **First suite, total** | **~1–2 h** | **~$8–14** on p5.4xlarge |
| Repeat (weights cached) | **~25–55 min** | **~$4–7** |

Do **not** self-consistency-sample, do not run Encoding B, do not tag the 30k until this table names a teacher. After freeze, train 26k is the expensive step (Gemma-only ≈ 15–25 GPU-h ≈ $100–170 on H100; hybrid at 20% Gemma is 3–6 GPU-h).

---

## Phases

### 0. Exp set and harness (CPU, this box)

1. Atomiser + suffix overlay + Encoding A/C parsers. Round-trip tests (`surface == text[start:end]`, Tamil `4:30க்கு`, UPI, `₹2.5 cr`).
2. `python -m experiments.tagger_bakeoff sample` → 100/lang, seed 4, harvest test untouched.
3. `python -m experiments.tagger_bakeoff suite --systems regex,laya` here. Schema_ok + pairwise report.

Done when: `dataset_generation/data/tagging_pool/exp.jsonl` exists, regex tags 400 rows, report.json writes.

### 0b. GPU bake-off (p5.4xlarge, ~1–2 hours first time)

`python -m experiments.tagger_bakeoff suite` with full Clef, Gemma 4 31B-IT 4-bit (thinking off), hybrids. Optional `clef_flash` is a 9B control, not the teacher candidate. Rank by schema_ok, then pairwise, then coarse proxy, then fallback rate, **per exp_lang**. Tamil and Bhojpuri can veto an otherwise good English number.

Done when: one teacher (or hybrid) is named in the decisions table. Then, and only then, T0 humans.

### 1. Encoding bake-off (Gemma only, T0)

Same weights, three decodes: A, B, A+LOGITMATCH if vLLM allows. 32-row format probe first (Lepagnol: pick format on a slice). Then all 256.

Done when: one generative encoding wins on schema_ok then class F1. That encoding is frozen for every later generative model.

### 2. Model bake-off (T0)

Run: Gemma-A, Clef-C, Clef-flash-C, Laya-C, GLiNER-D, WFST, Sarvam-M-A, gnani-A if it loads, H1 hybrid with τ ∈ {0.5, 0.7, 0.9} chosen on 64 T0 rows held out from the τ search (seed 4 split of T0 192/64).

Optional 2b: scorer-val proxy for Gemma-A, Clef-C, WFST.

Done when: a table like `baseline.md` L1 exists for annotators, and one arm is named **teacher**.

### 3. Freeze and quarantine policy

Write `docs/plans/tagging.md` decisions table to **frozen**. Pin model revisions. Pin prompt hash. Pin τ. Pin atomiser version.

### 4. Generate the 30k

Teacher on train + remaining val. Quarantine fails. Do not touch test until a 400-row audit plan is filled. JSONL as specified. Update `dataset_generation/data/tagging_pool/stats.json` with tag coverage (class floors vs harvest plan §“Class floors”).

If a class floor is still empty after tagging (SCORE, ROMAN, a rare IDENTIFIER kind), inject templates into *train only* and retag those rows. Do not inject into val/test after the split.

### 5. Human 1,000 + student

Disagreement ∪ low-confidence ∪ slash-date ∪ bho ordinal. Then Architecture A encoder, separate plan.

---

## Risks (and the counter)

| Risk | Why it will happen | Counter |
|---|---|---|
| Gemma emits char offsets anyway | The on-disk schema in the prompt teaches it to | Delete offsets from the *model-facing* schema; atom indices only |
| Gemma copies `₹2.5 cr` as `Rs 2.5 crore` | INLG copy-fail | Encoding A never copies surface; code concatenates atoms |
| Clef cannot see `meeting-ல` as one span | Unicode split | Atomiser protect for Latin-stem + Tamil clitic |
| Laya zero-shot is chance | Their typed-decisions number is 0.34; Tamil 0.25 | Still run it; if schema_ok is high but class F1 ≈ WFST, drop Laya as teacher, keep as student or skip |
| 21-way class on Laya truncates criteria | 256-token head | Hierarchical 3-step |
| Clef 64-question cap | Long sentences | Propose first, questions only on proposals + a few merge noul |
| Slash `1/4` | Needs sentence context | Dedicated noul + the two T0 examples; never leave it to regex (coarse.py currently DATE-then-SCORE-then-FRACTION by rule order) |
| Bhojpuri `lang` collapse to `hi` | No model saw bho | T0 quota 32; `slice=bho` prior; agreement morphology as a hint |
| Teacher tags train, we evaluate the student on the same teacher labels | Circular | T0 and the human 1,000 are the only numbers that count; harvest test after audit |
| Prompt too long, lost-in-the-middle | 16 examples + full guideline | Retrieve 4 by bucket; keep the class table |
| Unrecoverable IDs | ICASSP 2024 crore-insert analogue: model “fixes” a PAN | Digit-sequence kill flag; IDENTIFIER surface must equal the protected atom |

---

## What this plan does not do

- Verbalise. No spoken strings, no L2, no covering-grammar lattice (that is Architecture B, after we have a tagger).
- Train IndicBERT until Phase 5.
- Tag harvest test to pick the pipeline.
- Tag the 30k pool before the 400-row suite names a teacher.
- Use scorer val / Proteno / NeMo / Svara / handwritten as training gold.
- Ask any model for Unicode character offsets.
- Self-consistency 20-way on 26k rows.
- Fine-tune Clef via Cloudflare RL (optional later if T0 saturates).
- Change `tagger/annotation_guideline.md` class set without a T0 retag.

---

## Done when

1. `dataset_generation/data/tagging_pool/exp.jsonl` is 100/lang, seed 4, harvest test untouched.
2. Phase 0b table: regex, laya, clef, gemma, hybrids — schema_ok, pairwise, coarse proxy, per `exp_lang`.
3. One teacher named in the decisions table, revisions pinned, prompt hashed. Then T0 256 + 32-row IAA.
4. `python -m experiments.tagger_bakeoff run --system <teacher>` on train writes schema-valid JSONL for ≥95% of train; fails.jsonl is the rest.
5. `dataset_generation/data/tagging_pool/stats.json` includes per-class span counts on the tagged train.

Until (3), every number is diagnostic. Until (4), there is no training set for Architecture A.
