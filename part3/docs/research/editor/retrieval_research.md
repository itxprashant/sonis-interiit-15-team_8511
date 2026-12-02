# Retrieval reader and agentic grammar research

Started 2026-11-17. Research questions and decisions are updated here; individual runs are recorded in LOGBOOK. Novelty means a specific difference supported by evidence, not an assertion that no related work exists.

## Verified primary sources

| Work | Relevance | What our experiment must distinguish |
|---|---|---|
| [Gorman & Sproat 2016, Minimally Supervised Number Normalization](https://aclanthology.org/Q16-1036/) | Learning numeric normalization with explicit structure | Reusing number atoms is not a new numeric induction method |
| [Wu, Gorman & Sproat 2016, Minimally Supervised Written-to-Spoken Text Normalization](https://arxiv.org/abs/1609.06649) | Contextual candidate ranking with a maximum-entropy objective summing probability over acceptable candidates; covering grammars and language lexicons | The multi-positive ranking objective and generation/selection decomposition are established; our hypothesis concerns the incremental value of retrieved evidence |
| [Zhang et al. 2019, Neural Models of Text Normalization for Speech Applications](https://aclanthology.org/J19-2004/) | Contextual neural readers constrained by covering grammars | Constrained candidate selection alone is established prior work |
| [Bakhturina et al. 2022, Shallow Fusion of WFST and Language Model for Text Normalization](https://arxiv.org/abs/2203.15917) | Language models rank legal readings | Isolate gains from trained evidence use versus grammar coverage or LM scoring |
| [Pramanik & Hussain 2019, Text normalization using memory augmented neural networks](https://doi.org/10.1016/j.specom.2019.02.003) ([preprint](https://arxiv.org/abs/1806.00044)) | XGBoost normalization gate plus a context-conditioned DNC encoder/decoder; English/Russian, memory ablation | Memory-assisted normalization and removing memory at test time are established; test the incremental benefit of retrieved examples against a separately trained no-evidence control |
| [PolyNorm 2025, Few-Shot LLM-Based Text Normalization for Text-to-Speech](https://arxiv.org/abs/2511.03080) | Normalization from curated examples | Retrieval prompting alone is not the trained contribution; measure trained weights and unseen families |
| [Lin, Martins & Schütze 2025, XAMPLER](https://aclanthology.org/2025.findings-naacl.221/) | Trains a multilingual example retriever using LLM positive/negative signals, evaluated on multilingual classification | Learned cross-lingual example use is established; our experiment holds retrieval fixed and trains the reading selector |
| [Chen et al. 2023, Teaching Large Language Models to Self-Debug](https://arxiv.org/abs/2304.05128) | Iterative repair using execution feedback and code explanation | A writer/critique loop alone is not a new synthesis method; evaluate the actual grammar's coverage and correctness |
| [Li et al. 2026, StreamTN](https://arxiv.org/abs/2609.24267) | September 2026 preprint: trained Qwen3-0.6B with dual input/output tracks for streaming Chinese TN | Streaming alone is also established; a future Hindi/Tamil lookahead study needs matched latency/quality evidence |
| [Lai et al. 2021, A Unified Transformer-based Framework for Duplex Text Normalization](https://arxiv.org/abs/2108.09889) | A shared tagger/normalizer supports TN and ITN using task prefixes | Bidirectionality or an inverse model alone would not establish novelty |
| [Wang et al. 2023, Large Language Models are not Fair Evaluators](https://arxiv.org/abs/2305.17926) | Evidence before scores, balanced candidate positions, human review of disputed judgments | Our judge order tests are established calibration practice, not the learned-reader contribution |
| [Zheng et al. 2023, Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) | Documents position bias and failures to grade elementary reasoning, including misleading candidate context | A larger judge and valid JSON do not establish correctness; numerical controls and human audits remain necessary |
| [Gupta & Latorre 2024, Positional Description for Numerical Normalization](https://arxiv.org/abs/2408.12430) | Annotates each source digit with its place value before sequence-to-sequence normalization | Explicit place-value features are an established possible ablation if numeric errors dominate; Hindi/Tamil transfer is unmeasured |
| [Manohar, Pillai & Sherly 2024, What is lost in Normalization?](https://arxiv.org/abs/2409.02449) | Shows Indic ASR evaluation can improve artificially when normalization removes vowel/virama marks | Preserve meaningful Unicode marks in any downstream text metric and retain raw transcripts; WER remains a proxy |

Bibliographic identities were checked against the primary publication pages during planning. Detailed claims require reading the paper, not relying on inherited literature summaries. Extend the search to current retrieval-conditioned learning, episodic generalization, counterexample-guided synthesis and agent-written normalization grammars before making final novelty claims.

Paper-reading notes, 2026-11-17 (download hashes in campaign `literature/sources.json`):

- Zhang et al. explicitly model a token in sentential context and guide generation with covering grammars; they discuss errors such as “3 cm” becoming “three kilometers.” Our conservative checks are incomplete and do not inherit the guarantees of a covering grammar.
- Bakhturina et al. §2 prune WFST paths then use pretrained LM scores, including masked-LM pseudo-likelihood. Their evaluation is English; the contextual EngConf slice has 231 sentences, with 94.37% for WFST+LM. A multilingual trained selector with retrieved examples is an experimental difference, not proof of research novelty.
- PolyNorm's eight languages are American English, German, French, Mexican Spanish, Italian, Lithuanian, Japanese and Mandarin Chinese. §2 uses DeepSeek-R1 generation followed by internal language-expert editing/verification. Our independent open-model judgments do not reproduce that human quality assurance; Hindi/Tamil correctness remains a proxy until reviewed.
- The team's exp14 retrieval additionally uses E5 semantic similarity. The initial portable bank here retains character/layout/value features only. It is a declared ablation and cannot be described as exact reproduction of the hybrid retriever.
- XAMPLER's abstract and §1 distinguish off-the-shelf and task-trained retrievers and transfer example retrieval from English to many languages. This rules out claiming novelty merely from combining multilingual retrieval and learned weights. Our narrower hypothesis is source-faithful candidate selection conditioned on evidence, tested against a matched no-evidence scorer and global family exclusions. Positive results would support a project architecture improvement; publication novelty still requires a broader review.
- The arXiv API was searched through 2026-11-17 for TN/speech and recent TN titles; raw result feeds are saved with the literature artifacts. StreamTN uses a fine-tuned 0.6B streaming model, while our current reader is an offline component and makes no first-audio-latency claim. Self-Debugging shows that iterative execution-guided repair predates this agentic pilot.
- [Alania-2 (November 2026 preprint)](https://arxiv.org/abs/2611.13845), §4, reports a rule normalizer and native-author lexicon review. Its normalization ablation is explicitly on a TTS model trained on normalized text; that effect must not be generalized to every TTS model. This reinforces measuring our actual downstream voice, not inferring audio correctness from normalized text.
- Wang et al. §3.1–3.2 generate evaluation evidence before scores and aggregate swapped response positions. Our fresh suite measures position consistency on exact numeric invariants, including no correct option and multiple correct options. The original 4B run's many A responses suggest an issue but do not alone isolate position bias from language difficulty; the reversed pairs provide that controlled test.
- Zheng et al. §3.3–3.4 show that graders can be misled by answers even on problems they can solve independently. Their math example has 14/20 failed judgments under the default prompt, 6/20 with reasoning and 3/20 with an independently generated reference. These small English-domain results motivate possible prompt/independent-inversion probes; they do not predict Hindi/Tamil accuracy. No such probe has been run in this campaign yet.
- Lai et al. §2 use task indicators and a shared Transformer tagger/normalizer for TN and ITN; their data augmentation expands selected span boundaries. An inverse-reading verifier is a possible future ablation if numerical faithfulness remains limiting, but it must be compared with existing duplex/grammar approaches and cannot be sold as new simply for reversing the mapping.

Additional primary-paper reading, 2026-11-18:

- Pramanik & Hussain, §2.2 and §4–5, use English/Russian Wikipedia inputs with Kestrel-generated targets, an XGBoost normalization gate and a character-to-word DNC with surrounding context. Their dynamic memory is read/written within transduction; it is not our fixed bank of retrieved examples. The paper nevertheless rules out novelty claims based merely on memory-augmented normalization or few-data learning. We do not adopt their training labels.
- Their §5.1 ablation zeros memory read vectors in an already trained model at inference. That is a useful dependence test, but it cannot by itself show a gain over a model trained without that information. Our separately trained no-evidence control addresses that distinction; removal/shuffling remain supplementary diagnostics. The report records selection and evidence-contribution gates separately.
- Candidate/checkpoint tuning uses validation. Bootstrap intervals computed on that same selected validation set are descriptive; they do not substitute for the later frozen held-out evaluation. No model-judged interval supplies human naturalness evidence.
- Downloaded primary preprint `1806.00044v3`, SHA-256 `5e409144c84b568f03e6cfc2a6f11bd32acf1308825bfb9a26fd453fc820b177`. Crossref follow-up search records and the arXiv feed are saved. One additional Crossref query was rate-limited; this is not an exhaustive novelty search.
- Wu et al. (2016), §3, already train a ranker with log probability mass summed over a set of good candidates, rather than insisting on one reference. Our multi-positive loss follows that established objective; a MuRIL feature model and explicit abstention do not make the objective new. Their §2 covering grammar uses 75 English/220 Russian lexical specifications plus separately learned number readers. The bounded agentic pilot similarly declares its reused number primitives, rather than claiming it induced numbers without prior structure. Primary preprint `1609.06649v1`, SHA-256 `db4047a89d6cc5b5179ddf9e6e7266f2553987d8852f5eddc4dde9d525e4032b`.
- Gupta & Latorre (2024), §3, annotate source digits with face/place values without changing the model architecture; §4 uses mT5 and Kestrel-generated English/Polish/Russian TN data, and §5 also reports an internal English/Spanish listener study. Neither establishes performance in Hindi/Tamil. Four unreliable classes (ELECTRONIC, ADDRESS, FRACTION, TELEPHONE) were omitted from their reported average. If actual validation errors show source-number confusion, a separately versioned place-value input ablation is justified; the currently queued baseline stays unchanged. Their experimental fatal-error counts are finite-sample findings, not a universal guarantee. Primary preprint `2408.12430v1`, SHA-256 `d2d8e59a543a20d7b75600e2df044f1245071944b96f607223e0fedb128f890b`.
- Manohar et al. (2024), §2–3, identify removal of Unicode marks as a source of misleading Hindi/Tamil ASR scores: vowel signs and viramas carry pronunciation. Audited our current `eval/scoring/text.py` canonicalizer and retrieval literal guard: both retain categories L/M/N. No new audio score has been produced. Preserve the original transcript as well as any canonicalized view when the audio stage runs. Primary preprint `2409.02449v4`, SHA-256 `ac0e17d568bb073e528d5690bf23d47436ba07d126fcdadc861e417155453a17`.

## Existing team evidence (not new campaign results)

- exp10: a MuRIL ranker improves known-mark readings; an initially positive hidden-mark result leaked across pairs. The corrected split does not establish unseen-mark improvement.
- exp14: four generated candidates provide materially more oracle coverage than greedy choice. The old numeric guard rejects some valid readings, so it is not an independent correctness oracle.
- exp15: cleaning the real example bank improves an untrained Gemma reader, but supervision and evaluation were from Claude reviewers. Those figures are historical diagnostic evidence, not compliant training labels or listener scores.
- Agentic renderer: code exists on the server, with evidence-backed tests, separate roles, numeric mutation checks and a hidden hand-written ruler. Default configuration uses paid APIs; this campaign must use self-hosted open models instead.

## Relationship to the existing architecture

| Existing work retained | Campaign extension or control |
|---|---|
| exp13–15 retrieved-example reading and exp14 four-beam candidates | Same retrieval/generate/select decomposition; independently checked open-model bank and globally separated source families |
| MuRIL spelling-ranker LoRA and candidate pooling | Train a numeric-reading selector from the public encoder, conditioning on source facts and retrieved evidence; compare identical candidates with a no-evidence selector |
| Existing regex renderer and en/hi/ta number verbalizers | Fixed-span incumbent control and explicit partial invariants; regex readings never become new training targets |
| Agentic renderer's evidence, counterexample and revision protocol | Bounded declarative MEASURE/ORDINAL grammar with self-hosted models and at most two writer rounds |
| Existing legacy tagger | Kept as inherited pipeline context; the new selector does not inherit its contaminated task weights, and current span results are not end-to-end claims |

The initial Gemma4 teacher is preserved but cannot be accepted by a same-family
Gemma31 judge. After independent small judges failed, the campaign tests a
Sarvam-M teacher/generator with a Gemma31 composite judge. This is a declared
backbone change; matched selector comparisons still share the same bank and
candidate generator. It is not a numerical reproduction of the team's Gemma
scores. The fixed-span regex control likewise is not full pipeline evaluation.

A missing phone zero exposed a judge copying the source into its purported
candidate facts. The literal digit-sequence guard addresses a known, explicit
invariant, and is not the novelty claim. Fresh phone controls plus date/time,
range, ordinal and fraction mutations must pass the declared composite gate
before broad proxy supervision. Raw judge scores remain visible; no constructed
diagnostic is used as a training or retrieval example.

Implementation update, 2026-11-18: the existing E5 signal is restored as an
optional frozen source-only vector cache; the planned main cycle defaults to the
hybrid mixture before candidate results are observed. The character-only port is
retained as an ablation. This does not recreate the team's old slot grouping or
its reviewed example bank. User-confirmed native reviewer unavailability means
all pending model-judged quality results remain proxies.

## Initial experiments

1. Reproduce the generator/coverage behavior using eligible independently labeled examples; freeze an honest split before optimization.
2. Compare untrained top candidate, trained contextual ranker, and trained evidence-conditioned ranker on identical candidate sets. Record unconditional accuracy, conditional selection accuracy and oracle coverage separately.
3. Use globally held-out writing and meaning families; cap large families so one currency or layout cannot dominate a slice.
4. Build MEASURE/ORDINAL readers with the agentic approach and compare coverage, correctness and total compute. Test whether their outputs complement retrieved candidates.
5. Only promising candidates proceed to matched audio evaluation and blinded review packs. Preserve negative results and explain when the candidate bank, rather than ranking, limits progress.

## Provisional component improvement under the original judge (2026-11-18)

Validation analysis exposed a specific failure of the incumbent decomposition:
the coarse MONEY tag routes numeric fragments through a rupee reader even when
the span already writes a foreign currency, scale or weight denominator. Some
source decimals also get rounded. The opt-in `native_money_literal_v1` candidate
instead expands exact digits with the existing number primitives and copies
native-written words. Unsupported structure abstains to the frozen regex reader.
This is an engineering upgrade; neither source copying nor symbolic number
expansion is claimed as a new general algorithm.

| Joint model-proxy validation | Regex | Source-preserving MONEY + regex fallback |
|---|---:|---:|
| All fixed spans | 534/600 (89.00%) | 556/600 (92.67%) |
| MONEY | 63/90 (70.00%) | 85/90 (94.44%) |
| hi-en | 190/217 | 203/217 |
| ta-en | 344/383 | 353/383 |

All 600 judgments are usable under the same calibrated judge; 22 selected-span
fixes and no proxy regressions. Mean-reply gain is 3.63 percentage points with a
descriptive selected-validation bootstrap interval [2.22, 5.14]. A separate fresh
72-case precision/currency/scale diagnostic passes with zero false accepts in
all three languages. One baseline answer changes judgment when presented jointly;
giving it the benefit of the earlier acceptance still leaves a 3.50-point micro
gain. Unseen-meaning cases improve, but the unseen-writing effect is too small for
a positive lower interval. Complete artifact bindings and the sensitivity audit
are preserved under `outputs/retrieval_research/baselines/source_literal_v1/`.

The small learned-selector compatibility run and the first bounded grammar pilot
both show no gain. The full selector is now complete: 479/598 with evidence and 484/598 without, against guarded top 479/598. Neither passes the reliable-gain gate.
The subsequent compiler ablation admits individually valid rules from the same
two writer outputs. Its frozen union covers 53/240 training probes and 23/156
validation spans with no numeric mutation failures, but every covered validation
reading exactly equals regex. Thus regex fallback still makes identical decisions
on all 156 cases. This diagnoses response-level rejection as a coverage problem,
without claiming that fixing it improves factual accuracy; no redundant GPU
judging run was needed.
Held-out confirmation waits for frozen policies/checkpoints. The matched audio
probe has now completed all 60 alternatives for the 30 changed validation spans:
60 waveforms and 60 native-mode transcripts, with every source, voice and waveform
binding verified. The full allocation used 134 seconds after a 62-second small
compatibility run. A separate blinded audio pack contains the recordings and
empty review forms. Native reviewers remain unavailable, so these artifacts
establish audio-path completion, not human naturalness or full-pipeline scores.

The frozen-reader inference path now also accepts unjudged candidate cohorts.
It constructs no targets and reports no accuracy until labels exist. This allows
later complete-cohort predictions before model judging, including failed/empty
candidate sets, instead of limiting inference to the judge-usable subset. GPU
compatibility predicts all 216 original inputs and exactly reproduces the earlier
72 validation choices/logits, with maximum absolute difference zero.

Before full-selector results, the next complete-cohort comparison fixes eight
policies: regex, source-preserving regex fallback, the guarded first beam, both
learned selectors, and three corresponding routers. The routers preserve the
literal MONEY branch, use a reader for remaining MONEY/RANGE spans, and retain
regex elsewhere or on reader abstention. These classes were selected from the
earlier incumbent validation errors. All policies share one fresh joint judgment
pool, including failed generations. Evidence attribution needs matched guarded
and trained no-evidence contrasts; a routing benefit alone does not establish a
learned-model contribution. Selection remains on validation, and proposed call
fractions are not latency measurements.

## Superseding supervision limitation and main follow-up

The new surface diagnostic fails: 79/96 composite, zero false accepts but 17
false rejections and nine order inconsistencies. Thus the earlier 92.67% result
is provisional under the original v2 proxy protocol, not confirmed factual
improvement. All original labels and predictions remain preserved. The subsequent
hash-distinct v3 admission with fresh surface values passes **537/540**, zero
false accepts and every suite gate, with three remaining ordinal-quote false
rejections. Complete joint rescoring accepts all 600 verdicts: source+regex
**562/600**, regex **542/600**, 20 fixes and no regressions. Mean-reply difference
+3.28 pp, CI95 [+1.95,+4.70] pp. These are unchanged predictions under the repaired
proxy, not six new code fixes relative to the old 556 result. Original corpus
holdout and human listening remain separate and incomplete.

The user's main contribution proposal is now a learned pronunciation editor
with source-referenced fact-preserving edits, and counterfactual consistency
compared with ordinary augmentation on identical examples. Mechanical mutations
reduce judge dependence; multiple spoken forms share semantic targets. The
first bounded numerical experiment, its limitations and later listening/streaming
gates are specified in `frontend/experiments/pronunciation_editor/README.md`.

The completed learned group editor improves the constructed exposed numeric
program score to 718/720 and field-context accuracy to 455/720, versus the legacy
task-trained MuRIL control's 610/720 and 333/720 with the same executor/fixes.
This is not a capacity-matched architecture comparison: the editor uses frozen
23.57B Sarvam features. Neither consistency nor audio quality has an established
incremental gain. The production frontend remains unchanged.

The November 18 execution-equivalence audit narrows the representation claim.
Two index-head plans omit a native scale word from their fact/group record but
leave it intact in exactly the accepted whole spoken text. Its raw score is
686 complete programs plus two positive execution proofs, versus the group's
718; with shared fixes the union is **719 versus 718**. This is sufficient
positive evidence, not single-reference string matching as a negative criterion.
The frozen program metrics remain intact and should not be described as counts
of definite speech errors. Human pronunciation/naturalness is still unmeasured.

Canonical frozen 4B and 9B controls are substantially weaker. The subsequent
matched numeral-visible/blinded prompts show no reliable context solution:
4B changes 376→424/720, Sarvam 398→390/720; coarse structural intervals include
zero for both. Sarvam masking plus fixes has 716 complete numerical programs
and four additional equivalent executions (720/720), but weaker context than
the learned editor. No model, masking policy or post hoc router is promoted.
The next preregistered experiment compares candidate-conditioned source-token
attention with a parameter-matched wide final-state head, each under the same
original/augmentation/consistency recipe. This tests the representation bottleneck
while preserving exact execution and the existing training boundaries. Full
training is now complete: wide heads reach720/720 numerical and1,438/1,440 old
context validation, while every source-token arm selects its untrained step0.
The matched separate exposed transfer is queued; the old-validation gain is not
yet a generalization result. Consistency adds no selected-validation cases.

A complete supervision audit also finds that canonical program labels omit
conservatively proven alternatives in256/2,400 numerical training examples,
with276 additional programs. Four validation examples also admit alternatives;
both context splits admit none under this sufficient-positive proof. Native
currency copying and English ordinal suffix composition can produce exactly
accepted complete text through different operation/fact/group records. This
motivates distinguishing execution validity from one preferred decomposition,
without relabeling active runs or declaring other unmatched realizations wrong.

Additional primary-source review is archived under
`outputs/retrieval_research/literature/value_binding/` with URL and PDF/text hashes.
[Andor et al., 2019](https://arxiv.org/abs/1909.00109v2) already combine learned
operation/argument selection with executable arithmetic; this is direct prior
art for the general design. [MAPGN](https://arxiv.org/abs/2102.07380v2) uses masked
pointer-generator pretraining for spoken-style to normalized-style rewriting,
not this numerical-visibility diagnostic. [NormEval](https://arxiv.org/abs/2511.20409v2)
evaluates stemming/lemmatization and vocabulary compression, not TTS number
readings. Neither should be presented as a direct benchmark result for our task.
