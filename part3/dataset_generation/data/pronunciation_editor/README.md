# Mechanical editor pairs

`tamil_reader_roles` generates the [Tamil whole-reply comparison](../../../frontend/experiments/pronunciation_editor/TAMIL_READER_UNION.md):
256 training replies, 288 development replies and 24 unchanged-output guards.
The two integers in each role reply have identical digits. The GPU pack
contains only raw text and its digest.

The [construction-family protocol](../../../frontend/experiments/pronunciation_editor/ROLE_GENERALIZATION.md)
specifies matched narrow/broad training and globally disjoint development
constructions for the Tamil identifier/quantity study. The natural holdout stays sealed.

`python -m dataset_generation.data.pronunciation_editor.build --out VERSION`
creates constructed amount, identifier, context-switch, quantity and ordinal
pairs. Exact fact/operation targets come from the construction, not an LLM or
the incumbent renderer. Both sides and their family identity stay in one split.
Train, validation and sealed confirmation use disjoint numerical stems globally
across languages. Confirmation also withholds currency layouts and script forms.
The manifest records complete file hashes and the split/specification version.

This measures numerical compositionality, including numeral–ordinal-suffix
combinations; it does **not** provide lexical stem–suffix or audio preferences.
Bulk files live in ignored `out/` via `shared.paths.EDITOR_DATA`.

`python -m dataset_generation.data.pronunciation_editor.context_scope
--exclude-data-dir V1_DIR` builds immutable `context_scope_v2`. Both role words
occur in every sentence; swapping their asserted/excluded positions changes the
required operation with the same word multiset. Zero insertion is applied to
both digit identifiers and rational quantities. Five intervention kinds across
en/hi/ta give 1,440 training, 360 validation and 360 confirmation pairs. Clause
templates and numerical stems are split; all constructed v1 stems are excluded.
The old constructed confirmation has already been evaluated and can contribute
only stem exclusions, never new training examples. The original 600-span corpus
holdout is unrelated and remains unopened. New confirmation is sealed after
construction until the model freezes; template-level scores are required.

`fresh_context --source-data-dir V2_DIR --exclude-data-dir V1_DIR` prepares
`context_confirmation_v3`: unchanged v2 train/validation bytes plus a separate
360-pair confirmation on four new clause templates per language and stems absent
from all v1/v2 splits. Both roles remain balanced per template. No source-model
prediction is consulted. Keep the new confirmation closed after construction;
evaluate it only after a frozen candidate beats the predeclared validation gate.

`context_order --source-data-dir V2_DIR` creates a separate development-only
`context_order_v1`. It retains as-written examples and paired opposite-order
clause rewrites with the same facts, numbers and mutation relations. It reads
only v2 train/validation, never confirmation. Both views share `cluster_id`;
2,880/720 train/validation pairs represent 1,440/360 independent parent families.
First/last-role controls must each score 50% in every base clause. The old v2
validation is confounded by asserted-role position; its previous admission gate
is suspended. Rewrites are mechanical, without human fluency validation.

## Public lexical source inventory

`lexical_inventory --data VERSION --out AUDIT` audits checksum-staged Dakshina
Hindi/Tamil **train and dev only**. Question: can the next lexical experiment
retain human-attested spelling alternatives and separate word types without
importing the older ranker's mixed-source pack? Four explicit TSV paths are the
input allowlist; no test file or natural-corpus holdout is read. Report raw and
normalized word/pair counts, ambiguous Roman inputs, alternative spellings and
normalized train/dev overlap before selecting a training recipe. Preserve all
records and attestation counts; a collision is reported, not used to redefine
the official split.

This inventories written transliteration evidence. Multiple Roman spellings do
not establish equal spoken pronunciation, and a Roman spelling shared by different
words requires context. Dakshina documents automated lemma separation, but this
inventory cannot independently certify unseen morphemes or stem–suffix
combinations. Those need an explicit later construction/review. Use the public
encoder for new learning and retain the legacy ranker as an inference-only
comparator; pretraining exposure remains separate from the new experiment's
split discipline. No model fitting or quality claim here.
