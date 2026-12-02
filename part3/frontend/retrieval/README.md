# Evidence-conditioned span selection

Opt-in research primitives, not the default frontend. `bank.py` retrieves
source-preserving, independently reviewed open-model examples. `ranker.py`
loads the public MuRIL base, rank-16 LoRA and a candidate-pooling score head.
It sees the source span, reply context, candidate and optionally retrieved
examples; a separate candidate permits abstention. Multiple faithful readings
can be training positives. The task-trained legacy tagger is never the encoder.
`ranker.infer` constructs no targets and does not read judge labels; a candidate
set with no readings still produces its explicit NONE choice. Supervised batches
require actual labels rather than treating a missing judgment as a negative.

`constraints.py` rejects malformed outputs and reports `pass`, `unknown`, or
`reject`. Only literal cardinal atoms and exact ordered phone digits can pass;
this is not a general semantic verifier. Unknown unit, scale, date, suffix or
grouped-digit readings cannot be advertised as proven correct.

Training and experiment drivers live in
`frontend/experiments/retrieval_research/`. Candidate generation and independent
judgment preparation live in `dataset_generation/data/retrieval_research/`.
Runtime modules do not import either research package. Dependencies for bank
retrieval: scikit-learn, numpy; ranking: torch, transformers, peft.

`ExampleBank(..., embeddings=PATH)` combines character similarity with the team's
frozen multilingual-E5 signal, equally weighted before tag/language/layout/value
bonuses. The optional cache contains source spans only and validates exact ID/text
hashes, finite unit vectors and its own artifact hash. Without it, retrieval is
the declared character-only ablation. This ports the semantic signal; it does
not reproduce the old slot-group selection or closed-model example bank.

`source_reader.read_source_numbers(row)` is an opt-in MONEY candidate generator
for Hindi/Tamil spans whose words are already written in the requested script.
It copies those words and combines existing cardinal atoms with an exact decimal
digit sequence. It infers no currency or extra scale from the MONEY tag. It requires a numeral and
at least one word; every word must contain at least two native base letters.
Signs, symbols, Latin text, leading zeros, malformed grouping, and periods outside
decimal tokens abstain. Some legitimate short words and final full stops therefore
also abstain. Limits are 512 source characters, 12 integer digits, 32 fractional
digits and 60 output words. Word spellings/combining marks are preserved; whitespace
is collapsed. Inherited number pronunciation and natural phrasing still require
independent evaluation. The `source_baseline` experiment compares it jointly with
frozen regex predictions; it is not wired into the default frontend. The renderer's own opt-in switch `RIME_SOURCE_READER=1` calls
a variant of this reader, `frontend/common/reading/tags/source_money.py`, on MONEY spans.
Tests: `pytest frontend/retrieval/tests`.
