# Editor and retrieval research: data builders

Moved verbatim from `docs/components/dataset_generation.md` on 2026-11-28 so the component map holds only the training-data pipeline. Everything here builds research data (`dataset_generation/data/pronunciation_editor/`, `dataset_generation/data/retrieval_research/`); see their READMEs. Index of the studies: [part3_research_agents_notes.md](part3_research_agents_notes.md); frontend side: [frontend_commands.md](frontend_commands.md); evaluation side: [eval_commands.md](eval_commands.md).

## Tamil reader-role pack

The authored [Tamil reader-role pack](../../../dataset_generation/data/pronunciation_editor/tamil_reader_roles.py)
separates numeric stems and sentence frames between training and development.
Role-swapped replies share the same two numerals; no legacy predictions
provide supervision.

## Retrieval research data versions and supervision requests

Complete unjudged split views also live in these versions. The full reader's
`unjudged_validation_v1` retains all 600 source-aligned candidate records in parent
order, including generation failures, before judgment usability is considered.
Its manifest binds the parent decisions, source file and complete beam outputs.
Frontend research `compose` prepares a separate joint policy comparison from
frozen inference; these predictions do not become training targets.

`supervision candidates --embeddings PATH` optionally uses frozen source-only
E5 vectors. Evidence records retain the retrieval method, semantic weight and
cache hash separately from the example-bank hash; neither judgments nor teacher
readings are inputs to that encoder.

The CPU frontend experiment `source_baseline` prepares matched regex/literal-MONEY
candidate decisions and factual requests under `data/retrieval_research/out/`.
Its outputs are validation predictions for joint judging, never supervision. It
requires exact source/ID agreement with the frozen incumbent and retains uncovered
or empty outputs rather than dropping them from the comparison.

Research `supervision fact_prompts` makes a new, hash-distinct judge request
version that decodes each candidate's facts before giving its verdict. Existing
candidate IDs/order are preserved, and prior judgments cannot be reused.

`python -m dataset_generation.data.retrieval_research.supervision --help` prepares
independent judgments, filters an eligible example bank, builds retrieved-example
candidate prompts and converts blinded, multi-answer judgments into ranker decisions.
Gemma proposes readings and a separately pinned Qwen model judges them. These are
model proxies; no human verification is implied. Usable-subset and original-request
denominators are recorded separately. Held-out inputs require an explicit split choice
after model selection is frozen.

Judgments identify shuffled candidates by explicit letter IDs, never unlabelled
numeric list positions. Unknown IDs or malformed responses are excluded and
reported. Teacher and judge identifiers must name different supported model families.
Each judgment is bound to its exact request hash. Prepared files are immutable:
identical reruns are harmless, while changed contents require a new version path.

## Pronunciation-editor data builders

Fact prompts also accept `--fact-policy fact_comparison_v3` for semantic rather than verbatim fact records; v2 remains the default for reproducibility. Every policy change creates new request hashes and needs fresh calibration.

`data/pronunciation_editor/` constructs mechanical amount/identifier/context/quantity/ordinal pairs; command `python -m dataset_generation.data.pronunciation_editor.build`. Owning path `EDITOR_DATA`, ignored bulk `out/`. Numerical stems are globally split across languages; confirmation currency layouts/native digits/context remain sealed until model freeze. No model-judge or incumbent-reading targets.

Its `context_scope` builder creates `context_scope_v2`: both identifier/quantity
cues are present, role swaps preserve the word multiset, and zero/value mutations
have exact context-dependent targets. Clause templates and numerical stems are
split; all already evaluated constructed v1 stems are excluded. Original roles
are balanced per template. New confirmation stays sealed after construction.

`pronunciation_editor.fresh_context` prepares a separate confirmation-only v3
with twelve fresh clause blocks and numerical stems excluded from all v1/v2
splits. It copies v2 training/validation bytes without alteration, consults no
predictions, and records every parent hash. Keep confirmation closed after
construction; the experiment README declares the validation gate for opening it.

The editor research `program_choice prepare` writes source-only instruction
requests and their complete validation-pair bindings under `EDITOR_DATA/out/`.
Gold fields remain solely in the separate source-pair file; prompts include
only source, language and legal operation/group alternatives. Inputs and prompt
policy are immutable; compatibility caps are balanced by language/kind.

`pronunciation_editor.context_order` builds balanced-order **development** views
of v2 train/validation only. Opposite role positions preserve target facts and
numerical interventions. Counts 2,880/720 pairs, grouped into 1,440/360 original
parents through `cluster_id`; first/last controls each must be 50%. No confirmation
file is read or generated. This repairs a demonstrated v2 positional shortcut.

`program_order prepare` writes separate immutable instruction requests for balanced
validation under `EDITOR_DATA/out/`. It reconstructs views against the complete
exposed v2 validation before caps; caps retain whole parents. Prompt generation
uses source/language/legal plans only and is unchanged from `program_choice`.

`pronunciation_editor.group_confirmation --model-freeze PATH` constructs
`group_confirmation_v1` only after verifying the preregistered seven-policy
freeze, all copied files and unchanged runtime sources. Two separate 360-pair
cohorts cover new numerical-format combinations and twelve new context clauses.
No training/validation copies are produced. All earlier constructed v1/v2/order/v3
numeral fingerprints are excluded across languages and new families; original
natural-corpus holdout is never read. Exact arithmetic, identifier strings,
operations and source spans supply targets, with the existing lattice used only
for coverage checks. Context first/last/nearest controls each score exactly 50%
overall and per language. Constructor, exclusions, policy freeze and immutable
cohort hashes enter the manifest. These are mechanical tests, without model
predictions or human linguistic labels; a separate frozen inference contract is
still required before evaluation.

`pronunciation_editor.lexical_inventory` audits explicit Dakshina Hindi/Tamil
train/dev TSVs from a checksum-verified staging manifest. It preserves attestation
counts and source line references, reports all Roman alternatives and ambiguous
Roman-to-native mappings, and measures split overlap after NFC/case folding.
No globbing over test files, silent quality filtering, model fitting or fresh
evaluation. Outputs are written-transliteration evidence only; pronunciation,
contextual disambiguation and stem–suffix generalization need separate checks.

Editor research `value_binding prepare` copies only the previously prepared
backbone compatibility/full packs into new immutable request versions. It adds
matched numeral-visible/blinded prompts and an exhaustive pair-level input
invariance audit; original source/target/reference files remain byte-identical.
These contain 300/7,200 requests over 150/3,600 exposed sources. No fresh source
data, target generation, additional annotation or original corpus holdout is used.

`python -m dataset_generation.data.pronunciation_editor.role_constructions --out
NEW_DIR` generates the [Tamil construction study](tamil_role_generalization.md)
pack from the versioned frames and five previously exposed numerical exclusion
inventories. The two equal training sets match the facts and exposure while varying
the wording; globally disjoint construction families supply development. The
manifest pins every file and checks each language, role order, mutation, script,
number and exact executor target. No natural holdout or fresh confirmation.

## Tamil numeric-role evaluation data

`python -m dataset_generation.data.pronunciation_editor.tamil_role_1000 --out outputs/retrieval_research/diagnostics/tamil_role_1000_v1`
recreates the 1,000 shuffled sentences, their source offsets and factual
targets, a UTF-8 CSV, and a separate raw-text-only inference file. The
[measurement protocol](../../../eval/experiments/pronunciation_editor/TAMIL_SENTENCE_1000.md)
pins all three artifacts. This is an evaluation set, not training data.
