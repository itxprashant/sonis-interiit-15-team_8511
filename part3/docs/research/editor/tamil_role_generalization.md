# Can the editor tell a Tamil identifier from a quantity in an unfamiliar sentence?

This study follows the [architecture and results checkpoint](part3_research_checkpoint_2026_11_18.md). The [new adapter architecture](sarvam_role_adapter_architecture.md) shows the complete inference and training paths. Its [fixed protocol, training recipe, and literature](../../../frontend/experiments/pronunciation_editor/ROLE_GENERALIZATION.md) precede fitting. These are source-text development experiments. A correct edit selects the intended source span, operation and factual record; the executor then realizes the edit. A valid reading need not match one spelling or spoken string.

**Result:** training the existing wide head on role constructions and numerical rehearsal improved Tamil from **131 to 155/192 (68.23% → 80.73%)** on six unseen construction families. Of that gain, only **3/192** separated six-family from matched two-family training. Adapting Sarvam internally gave **152/192**; adding consistency gave **153/192**. The strongest new Tamil result here came from the trainable head with a frozen backbone. It has an identifier/quantity tradeoff and is not an estimate of production or spoken accuracy.

## What changed

The earlier Tamil numbers **155/240** (wide augmentation) and **175/240** (index consistency) are complete edits on an *older, already exposed* constructed context set. They do not measure generalization to new constructions. The natural validation Tamil result **180/196** is different again: a judge proxy for the practical frontend. All three measurements and their denominators are retained. None of them is the baseline accuracy on the new set.

The new set separates role information from the digits. An identifier reading of `00804` preserves both leading zeros; the quantity is 804. Each digit surface appears in both roles, with both role phrases present in each sentence. Swapping which phrase is selected changes the required edit without changing the bag of words. Reversing the order of the mentions makes a first/last shortcut useless. Each matched group also changes the value or inserts a leading zero. For a quantity the inserted zero does not change the value; for an identifier it changes the factual string.

Two sets of 1,152 training rows have identical languages, numbers, roles, mutations, scripts and number of updates. The narrow set uses two sentence families; the broad set uses six. Six other families supply 576 development rows (192 per language, 96 per role per language). There is no overlap in normalized number values or exact sentences between training and development; 7,668 normalized fingerprints from earlier constructed sets were excluded. Numeral-only, first-, last- and nearest-role choices score exactly 50% within every language and family. The development families are authored, not a random sample of Tamil usage: two involve references to position and two involve lookups. No native-speaker validation or audio judgment has been performed.

A blinded written ambiguity check is ready for eventual native review: [Tamil sheet](../../../outputs/retrieval_research/diagnostics/role_meaning_review_v1/reviewer/ta.tsv), [Hindi sheet](../../../outputs/retrieval_research/diagnostics/role_meaning_review_v1/reviewer/hi.tsv), and [instructions](../../../outputs/retrieval_research/diagnostics/role_meaning_review_v1/reviewer/instructions.txt). Each has 24 items chosen without model outputs, covering all six development families, both mention orders and both intended roles. Counterfactual twins are separated in the shuffled sheets. The organizer key is separate; response columns are blank. A reader can mark a sentence ambiguous or awkward. There are **zero responses**. Validating what the written sentence means would still not validate synthesized pronunciation or voice naturalness.

## First result: broader training wording helped English, not Tamil, for a local lexical model

Both CPU models learn which words and punctuation occur within four tokens of each of the two known role phrases. They see neither the digit identity nor generator metadata. Exact training replay reproduced the weights, all 1,152 development predictions across the two arms, and every score below.

| Learned local-cue control | English /192 | Hindi /192 | Tamil /192 | All /576 |
|---|---:|---:|---:|---:|
| Two training families | 92 | 112 | 104 (54.17%) | 308 (53.47%) |
| Six training families | 104 | 112 | 104 (54.17%) | 320 (55.56%) |

All 12 net gains were in English. Tamil identifier recall was **56/96** and quantity recall **48/96** for both arms. Tamil performance conceals different construction failures: route/destination **8/32**, counterfactual **32/32**, and ordinal reference, exception, mark/key and column lookup **16/32 each**, unchanged across arms. On role flips both sides were correct for **48/96** Tamil pairs, although the operation/fact relation alone was satisfied for **88/96**. A model can flip the reading in the right way while starting from the wrong role. For both numerical mutation types, all 48/48 relations were preserved but only 26/48 pairs were fully correct. These are reasons to report both metrics. The paired six-family descriptive interval for the Tamil broad-minus-narrow effect is [0, 0] on this set; it gives no population-level guarantee.

Equal totals do not mean identical readings. An item-by-item replay after the experiment gives the transitions below. It also proves a stronger shortcut bound: even an oracle that memorizes the best role for the **complete unordered multiset** of exact input tokens (including digits and punctuation) gets only **288/576**, or **96/192** in each language. Every unordered signature is perfectly balanced. Any gain over this bound must use order or relationships between tokens on these sources.

| Language | Both correct | Fixed by broad | Regressed under broad | Both wrong |
|---|---:|---:|---:|---:|
| English | 92 | 12 | 0 | 88 |
| Hindi | 84 | 28 | 28 | 52 |
| Tamil | 88 | 16 | 16 | 72 |

`eval.experiments.pronunciation_editor.role_lexical_audit` re-fits both controls, re-executes their saved predictions, enumerates every unordered signature, and writes these counts by language, family and role to `independent_lexical_audit_v1.json`. It introduced no new fit or selection choices. This is a descriptive analysis of the same development experiment.

There is a separate positional cue in the **neural prompt**. Its displayed menu is shuffled deterministically from source text; the preceding unordered-token bound does not apply to that shuffle. The unordered menu alone (including the exact digit surface and character offsets) is perfectly role-balanced. Using *only the six displayed operation permutations* and per-language label frequencies from broad training gives **301/576** (en 103, hi 100, ta **98/192**). Narrow training gives **286/576** (ta **84/192**). An oracle that sees the development answers and chooses the best role independently for each language and permutation reaches **333/576**, Tamil **111/192**. That ceiling is descriptive, not a fitted test score; combining menu order with other cues is outside its bound. The lexical controls above do not receive the menu order as input. Full order counts, every fixed-index and first/last non-COPY control are in `diagnostics/role_menu_v1/report.json`. A future menu-order intervention would need to rerun neural inference with the presented choices permuted; shuffling saved logits cannot test it.

Corpus and evidence: `dataset_generation/data/pronunciation_editor/out/role_constructions_v1/manifest.json`; `outputs/retrieval_research/diagnostics/role_lexical_v1/{report.json,*.predictions.jsonl,wrong_cases.jsonl}`. All **524** erroneous policy memberships (268 narrow, 256 broad) are retained; **312** distinct source/actual/expected failures. These are errors of the research comparator.

## Follow-up: is the lexical window too short?

After the first result, commit `01fc9e3` fixed a secondary test before fitting: extend only the four-token window to the whole sentence, retain relative-position features and all six development families, and replay the old fits byte for byte. This does not give the model a pretrained representation. The four-token checkpoints and all their predictions reproduced exactly.

| Training coverage and window | English /192 | Hindi /192 | Tamil /192 | All /576 |
|---|---:|---:|---:|---:|
| Narrow, four tokens | 92 | 112 | 104 | 308 |
| Narrow, whole sentence | 112 | 104 | 88 | 304 |
| Broad, four tokens | 104 | 112 | 104 | 320 |
| Broad, whole sentence | 108 | 104 | 104 | 316 |

The principal contrast, broad training on Tamil, is **0/192 net**: 24 corrected and 24 regressed, six-family interval **[−12.5, +12.5] percentage points**. Identifiers fell **56→52/96**, while quantities rose **48→52/96**. With the full sentence, the role-flip relation was satisfied for **96/96** pairs, yet both edits were factually correct for only **52/96**. In **44** pairs the two roles were consistently reversed. Under narrow training the larger window cost 16 net correct Tamil readings. This tests one lexical estimator on exposed data; it does not show that longer context is useless to a neural model. All four fits, weights, predictions, errors and per-family comparisons are in `outputs/retrieval_research/diagnostics/role_window_v1`.

An exact check explains how this can happen. Give each source's correct plan probability 18/20 and its other two legal plans 1/20 each. Compare that with assigning 18/20 to the *opposite* reading on every source. The first construction is **576/576** correct and the second **0/576**, yet their standalone consistency losses are **both exactly zero**: every mass on every transformed fact and operation/group agrees, for all **576 intervention edges** (1,152 projection checks per constructed policy). The supervised edit loss distinguishes them: **0.1054 vs 2.9957** mean cross-entropy. A third construction giving COPY the largest probability also has zero projected loss, but correctly fails the nonempty-fact hard-pair check. These are mathematical counterexamples using known labels, not fitted systems. They explain why correctness on both sides and an ordinary supervised comparison matter more than a fall in consistency loss. The certificate is `outputs/retrieval_research/diagnostics/role_loss_symmetry_v1/certificate.json`.

## Testing a change inside the learned model

The previous Sarvam experiments changed the head that reads the final hidden state; the 24B backbone was fixed. The new comparison fits **four low-rank updates**: one for each query and value projection in the final two transformer layers (two learned factors per projection). All original Sarvam parameters remain frozen. The same wide head, candidate generator, source prompt, fact executor and numerical rehearsal are used in all four fitted arms:

| Comparison on identical evaluation sources | What it isolates |
|---|---|
| Broad vs narrow training, same trainable head | Diversity of sentence construction at fixed exposure |
| Broad plus adapters vs broad head only | Updating the contextual representation, in addition to the head |
| Broad plus adapters and consistency vs broad plus adapters | Projected counterfactual loss beyond ordinary matched augmentation |

Eight historical policies, including all three index heads, also predict all the new sources. The full study measures 576 construction rows and replays 720 existing numerical plus 720 existing context rows per policy. It is a single-seed development experiment. All four arms run regardless of pilot accuracy; full testing requires an independently verified compatibility run. No full-data result, fresh confirmation, real-world Tamil accuracy or listening gain is implied by the CPU result. The production frontend, including its MuRIL path, is unchanged.

The cluster compatibility job **190617** completed in **155 s** on one A100 (440 s requested, exit 0). All five allocated tests passed. Each arm took three updates and reproduced its two probe score vectors after restoring its checkpoint. The two adapter arms had maximum absolute adapter gradients **0.250** and **0.316**; all underlying frozen parameter versions and the disabled-backbone probe were unchanged. The audit independently executed **1,440** decisions (12 policies × 120 sources) and checked every stored score report. The eight frozen controls made zero changed decisions on their two 24-row guard subsets. The sampled construction for each pilot language happened to be one of the narrow families, so the pilot also cannot measure the value of broad training.

After this audit, full cluster job **190627** completed on one A100, **1,150 s used / 1,440 s requested**, exit 0, peak allocated GPU memory **48.89 GB**. Both allocations used the identical archive of `6e59259446b2ef0f8a1b95bfb4ebb5f72247c869`. The [independent full audit](../../../outputs/retrieval_research/runs/editor_role_lora_full_01/out/independent_role_audit_v1.json) replayed **24,192 decisions** (12 policies × 2,016 sources), all 288 updates' schedule per arm, saved canonical errors, family comparisons and advancement criteria. The report digest is `45a041604699cccc827892761ea237c9f7bdfc9432012a5475023baf05cba057`.

The [pilot audit](../../../outputs/retrieval_research/runs/editor_role_lora_pilot_01/out/independent_role_audit_v1.json) and [pilot reading review](../../../outputs/retrieval_research/runs/editor_role_lora_pilot_01/out/reading_review_v1/results.md) record only compatibility. The [full results card](../../../outputs/retrieval_research/runs/editor_role_lora_full_01/out/reading_review_v1/results.md) contains all 12 policies, early index/group controls included. Seven of 4,977 canonical-error memberships had a positively proven equivalent spoken execution; all seven were in frozen controls. The other 4,970 memberships map to 780 distinct examples (665 existing, 115 newly catalogued). Neither an exact match nor a nonmatch substitutes for listening.

## Full results: trainable head versus internal adapters

| Policy | English /192 | Hindi /192 | Tamil /192 | Tamil IDs /96 | Tamil quantities /96 | All /576 | Older numeric /720 | Older Tamil context /240 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Sarvam prefix only | 125 | 113 | 141 | 57 | 84 | 379 | 664 | 150 |
| Historical index augmentation (best frozen learned head on new Tamil) | 129 | 124 | 137 | 50 | 87 | 390 | 686 | 171 |
| Historical index consistency (best prior head on old Tamil context) | 128 | 127 | 134 | 47 | 87 | 389 | 693 | 175 |
| Historical wide augmentation: same initialization as all new arms | 155 | 118 | 131 | 35 | 96 | 404 | 720 | 155 |
| Narrow training, head only | 152 | 126 | 152 | 67 | 85 | 430 | 716 | 191 |
| Broad training, head only | 154 | 127 | **155** | **69** | 86 | **436** | 718 | 189 |
| Broad training, head + adapters | 154 | 128 | 152 | 63 | 89 | 434 | 719 | **193** |
| Broad training, head + adapters + consistency | 152 | 131 | 153 | 63 | 90 | **436** | 719 | 188 |

The unchanged wide → broad-head comparison is **+24 Tamil edits, +12.50 percentage points** and **+32/576** overall. It includes all new training, not just wording diversity. On Tamil it fixed 34 prior errors and regressed 10. Identifier recall nearly doubled (**35→69/96**), including **21→42/60** on identifiers that actually begin with zero. All ten newly wrong Tamil readings in this comparison were quantities (**96→86/96**). On the older Tamil context guard it exceeded the strongest historical index head **189 vs 175/240**; on the numerical guard it lost **two** relative to the historical wide head (**720→718/720**).

| Prespecified Tamil contrast on six new families | Correct delta /192 | Fixed / regressed | Descriptive family interval (percentage points) |
|---|---:|---:|---:|
| More wording coverage: broad head − narrow head | +3 | 3 / 0 | [0.00, +3.65] |
| Train internal adapters: broad adapter − broad head | −3 | 4 / 7 | [−3.65, 0.00] |
| Add consistency: adapter + consistency − ordinary adapter | +1 | 2 / 1 | [0.00, +1.56] |

The six broad-head Tamil scores, each /32: route **23**, ordinal reference **32**, exception **21**, counterfactual **29**, mark/key **26**, column lookup **24**. The adapter lost two net mark/key cases and one route case, with the other family totals unchanged. Consistency recovered one route case; it added a quantity reading but no net identifier. Both sides of the Tamil role flip were correct for **63/96** broad-head pairs, **58/96** adapter pairs and **59/96** adapter-plus-consistency pairs. No higher Tamil identifier recall or positive family interval for ordinary adapters over broad-head training: the preregistered confirmation gate **did not pass**. No new confirmation set was opened.

A [separately specified component test](../../../eval/experiments/pronunciation_editor/ROLE_COMPONENT_REPLAY.md) held each adapted head fixed and removed only its internal adapter. It reused unmodified Sarvam hidden states and LM scores for the **older guards**, without running the 24B model again. All **7,200/7,200** control decisions reproduced (three historical wide heads plus both new head-only arms × 1,440); maximum absolute logit difference **0.00001526** (limit 0.001).

| Same trained head, adapter off → on | Older numeric /720 | Older context /720 | Older Tamil context /240 |
|---|---:|---:|---:|
| Broad, ordinary augmentation | 720→719 | 536→542 | **188→193** |
| Broad, consistency training | 720→719 | 536→537 | **188→188** |

The ordinary internal adapter made a measurable difference on the older Tamil field constructions: **six** repaired identifiers and **one** newly wrong quantity. With the consistency-trained head it repaired two identifiers and regressed two quantities. This within-checkpoint effect on old guards is compatible with a negative adapter-vs-head comparison on new constructions: the tests ask different questions. The [component report and source-bound predictions](../../../outputs/retrieval_research/diagnostics/role_component_full_v1/report.json) retain both arms. No new-development activations were available for this particular adapter-off intervention.

## How the full comparison informs the next experiment

**Follow-up outcome.** The proposed source-mention pointer has since been
trained on the cluster. On the same 192 Tamil rows the broad head stayed ahead:
155 correct, versus 147 for the matched mean-mention model and 134 for the
actual-mention model. The latter recovered identifiers at the expense of
quantities. See the [full result and paired comparisons](tamil_mention_full_result.md).
The rationale below records what motivated the experiment before these results.

The broad head is the reference for the next round. Treat its **80.73%** as single-seed constructed development accuracy. Before a future **separate** confirmation, freeze the comparison and use new frames, unseen role wording and disjoint numeric stems. On a balanced subset, rerun neural inference with alternate menu permutations and remap decisions to the underlying edits. Multiple seeds, real usage and native review remain necessary before proposing a serving change.

Because the internal adapter did not clear those criteria, the next proposed change is to learn **which source mention governs the number**. On the authored training rows both candidate role mentions and the active one can be located mechanically. A shared mention scorer could compare their contextual representations before choosing the matching legal fact edit. On these two-role examples the active-mention label is derivable from the existing operation label: any gain must be credited to the representation, not new independent human supervision. Compare against the equally trained broad head with identical rows, optimizer exposure and numerical rehearsal; include a control with identical extra supervision weight. Test changes to the governing clause separately from changes to the distractor and the menu order. An attention visualization or high standalone flip consistency is insufficient. This is a proposed follow-up, not a trained result.

Three related primary sources help delimit that proposal. [Kaushik et al.](https://arxiv.org/abs/1909.12434v1) used minimally revised, label-changing documents in sentiment and inference; their results motivate the ordinary augmentation control. [Sohn et al., FixMatch](https://arxiv.org/abs/2001.07685v1) used a confident weak-view pseudo-label to supervise a stronger image augmentation; that does not prove that a self-predicted textual anchor has the correct factual orientation. [DeYoung et al., ERASER](https://arxiv.org/abs/1911.03429v1) evaluated annotated rationales and their faithfulness; agreement with an annotated span and causal sensitivity to that span need separate tests. Versioned primary abstracts and hashes are preserved in `outputs/retrieval_research/literature/role_supervision_v1`. None is evidence of performance on Tamil numerical speech.

## Next Tamil experiment: which mention identifies the role?

See the [complete mention-pointer architecture and evidence](tamil_role_mention_pointer.md)
for source alignment, the exact score correction, controls and measured results.
The current locator covered every authored Tamil construction but **0/361**
distinct raw Tamil-English validation replies. The pointer isolates the role
selection question; it is not yet an end-to-end gain on the project corpus.

The [source mention protocol](../../../frontend/experiments/pronunciation_editor/ROLE_MENTION_POINTER.md)
was frozen before the first coverage measurement. On the 192 Tamil construction
rows, the two literal field names can be located unambiguously **192/192** times.
The correct field is first on 96 rows and last on 96. This also holds for Hindi
and English. The older Tamil context guard is eligible **240/240** times; the
older numerical guard **0/240**. Those numerical cases retain the broad head's
scores. These are coverage counts, not successful role selections.

The GPU pilot trains a 327,680-parameter shared pointer, first on real mention
states and then on training-only mean states matched by language, role and
order. The underlying broad head and Sarvam remain frozen. Both arms get the
same 144 training rows; the other 144 rows check only the frozen baseline.
The [separate audio question](../tamil_audio_delivery_handoff.md) concerns how
those words sound, which none of these scores measures.

A separate [local-word control](../../../eval/experiments/pronunciation_editor/ROLE_MENTION_LEXICAL.md)
trained a small linear selector on the three tokens before and after each
mention. Its broad-training row scored **104/192 Tamil** (52/96 identifiers
and 52/96 quantities), **128/192 Hindi**, and **112/192 English**. Training
means carried no local clue: they tied on all 576 development rows (**96/192**
per language). Narrow actual training scored **88/192 Tamil**. The broad
actual-versus-mean Tamil gain was eight edits, with **52 fixed and 44
regressed**; its six-family interval was **−12.5 to +25.0 percentage points**.
Of the six families, counterfactuals gained 16/32, routes lost 8/32, and four
tied the mean control. Local wording is useful on some constructions but is
far below the 155/192 full-sentence Sarvam head; an explicit phrase span alone
does not solve scope. See the [machine-readable scores](../../../outputs/retrieval_research/diagnostics/role_mention_lexical_v1/report.json).

## An independent result on the earlier architecture

After the historical checkpoint was frozen, the cluster job **190597** completed (73 s on one A100). A fixed factorization reduced each of the original/augmentation/consistency wide heads from **1,313,547 to 35,928 stored parameters** (97.26% fewer). Across **35,280** paired comparisons on previously evaluated inputs, **zero** legal edits changed; maximum COPY-relative logit drift was **0.00001145**. The independent CPU audit replayed every decision, execution and slice. This establishes a smaller representation of the *head*. It does not establish better quality, a smaller 24B backbone, or faster end-to-end inference. See `outputs/retrieval_research/runs/editor_compact_replay_01/out/independent_compression_audit_v1.json`.

Job **190596** also completed after the historical cutoff (309 s, one A100). It tested a different question on the old rank-4 heads: can admitting all source programs that execute an accepted positive reading improve the loss or its consistency target? It removed **296** legacy projection conflicts among positive numerical training-program pairings; the new loss has **zero** such conflicts while preserving all **2,772** doubly nonpositive combinations previously mapped to zero conflict. No resulting accuracy gain was observed on selected validation. All seven arms scored **720/720** numerical complete edits and **1,434/1,440** context edits (English **480/480**, Hindi **476/480**, Tamil **478/480**). The same four Hindi and two Tamil sources failed in all seven arms, with and without shared fixes. All 84 policy-error memberships map to six existing open cases (WC-51, 52, 56, 110, 111, 112). The [run audit](../../../outputs/retrieval_research/runs/editor_execution_full_01/out/cycle_audit_v1/audit.json) and `diagnostics/execution_full_review_v1/case_mapping.json` bind this finding to the exact decisions.

Job **190619** (516 s, one A100, exit 0) evaluated those seven frozen heads on the **older exposed transfer sets**, independently of both the selected validation and the new construction study. The trained heads' raw canonical and proven-positive counts are identical here.

| Older rank-4 head | Numerical /720 | Context /720 | Tamil context /240 |
|---|---:|---:|---:|
| Canonical original | 718 | 455 | 161 |
| Canonical augmentation | 718 | 455 | 162 |
| Canonical consistency | 718 | 450 | 160 |
| Execution-equivalent original | 716 | 457 | 163 |
| Execution-equivalent augmentation | 716 | 454 | 162 |
| Execution-equivalent, legacy consistency | 718 | 451 | 160 |
| Execution-equivalent, revised consistency | 717 | 452 | 160 |

The revised consistency objective recovered **one** context edit over its matched legacy version (**451→452**) and lost **one** numerical edit (**718→717**); Tamil context stayed **160/240**. Applied to matched augmentation, the expanded positive target produced **one fewer** correct context edit (**455→454**) and **two fewer** numerical edits (**718→716**). Shared fixes bring the verified numerical count to **718/720** in all seven arms. The highest Tamil entry here, **163/240**, is below the older index-consistency control's **175/240** on the same sources. Resolving a conflict in the loss is a measurable improvement in supervision; this transfer test does not establish better pronunciation selection.

The [independent transfer audit](../../../outputs/retrieval_research/runs/editor_execution_transfer_01/out/independent_transfer_audit_v1/audit.json) verified the training and selected head bindings, validation replay, predictions, intervals and execution proofs. The frozen prefix reproduced exactly on both 720-row guards. The 3,765 raw/fixed error memberships across the seven trained arms correspond to **286** distinct unresolved examples (284 already catalogued, two new MONEY misses). Six exact equivalent-output proofs belong to the historical control policies and were not counted as new errors; see `diagnostics/execution_transfer_review_v1/case_mapping.json`.
