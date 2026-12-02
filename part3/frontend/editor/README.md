# Source-referenced numerical editor (opt-in prototype)

See the [architecture note](../../docs/research/editor/pronunciation_editor_architecture.md)
for the established candidate-group head, what is learned versus rule based,
and how it differs from the original production pipeline. Earlier readouts below
remain separate experimental variants.

`facts.py` enumerates bounded source groups and executable editing operations.
All numbers use exact fractions; identifiers keep character strings, including
zeros. Execution copies text outside the selected character interval exactly.
Several realizations can denote the same record. The experiment learns group and
operation scores over source encoder states, without generating candidate readings
with an LLM. No default pipeline change.

Initial scope is one numerical anchor with optional currency, scale or ordinal
suffix. Unsupported syntax is explicit; COPY is an unresolved choice rather than
a correct spoken fact. It is not yet a lexical transliteration/morphology editor.
See `frontend/experiments/pronunciation_editor/README.md` for matched ablations.

`context_model.py` adds an experimental direct readout of surrounding source
tokens, conditioned on the proposed numerical group. Language/special/padding
tokens and the group's own tokens are excluded from this additional attention;
the underlying public encoder still sees the complete source. No gold fields
enter either readout. Training selects it with `--context-attention` and saves
all extra heads; it changes no executor or default production path.
The optional attention-output API exposes the same source-only scores for
training/diagnostics. The experiment's `--grounding-weight` derives token targets
outside the runtime from constructed training roles; neither targets nor their
spans enter this coder or inference API. It adds no parameters.

`value_mask.py` optionally replaces the numeral with the encoder's existing mask
token and returns offsets translated back to the original text. The exact source
plans/executor still preserve the complete value, currency and identifier zeros.
Training uses `--mask-number`; both model loaders restore the recorded encoding
automatically. This is a source-representation ablation, not broader syntax
coverage or a default behavior change.

Experimental `residual_program.build` returns a small linear correction to frozen
source-program logits. Its zero output initialization reproduces the frozen
policy; no dropout or arithmetic generation. The joint experiment and frozen
feature protocol live in `frontend/experiments/pronunciation_editor/`. This is
opt-in research and has no default frontend integration.

Modules, once each: `facts.py` (source groups and executable operations), `model.py` (source encoder with separate group
and operation scores), `group_program.py` (shared source-group correction to frozen legal-edit scores), `source_program.py`
(candidate-conditioned attention over frozen source-token states, zero-initialised), `residual_program.py` (small linear
correction to frozen logits), `context_model.py` (direct readout of the surrounding source tokens), `value_mask.py` (numeral
replaced by the mask token). Tests: `pytest frontend/editor/tests`.
