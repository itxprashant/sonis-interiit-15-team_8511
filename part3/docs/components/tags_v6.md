# Tag schema v6: m_ind's two-level labels

Code: `shared/tags_v6.py` (the source of truth). Only `m_ind` (`tagger/mind.py`, a loadable reference) and its trainer (`tagger/experiments/attr_v6/`)
use this schema; the final tagger uses schema v7 (`docs/components/tags_v7.md`), which keeps the two levels and widens the context values to five subheads.
Leaves are prompt v5a's 15 classes (its 16 tags without PLAIN; `docs/components/tags_v5.md`), unchanged. v6 adds two levels:

| Level | What | Values |
|---|---|---|
| 1 | parent BIO CRF (+ reading language) | NUM (MONEY MEASURE DATETIME RANGE SCORE CARDINAL ORDINAL FRACTION), CODE (PHONE EMAIL ID LETTERS), ABBR (TITLE SHORT), NAME; PLAIN = O |
| 2 | `leaf.context` per span | `leaf.default` for every leaf + the context values below (18 subclasses) |

`leaf.default` means "read as the renderer reads it". `leaf.*` is a partial label: the leaf is known, the context is not (rows the
attribute pass did not cover); the loss sums the leaf's subclasses.

## Context values

Only values that the context decides, that the renderer cannot get from the written shape, and that have a consumer:

| Subclass | Meaning | Consumer (the span renderer) |
|---|---|---|
| `ORDINAL.fem` | Hindi ordinal whose noun is feminine (aapki 4th kist, 2nd baar; a written 5वां keeps its form) | `frontend/renderer/rules/hi/numbers.star` (`attr == "fem"`) -> चौथी |
| `ID.as_number` | a code whose digits are one number (Section 498A, coach B2, model X200) | `as_number_code` in `frontend/renderer/codes.py` (guarded by `as_number_ok`, which keeps versions, decimals and ratios out) |
| `SCORE.by` | a/b said "X by Y" (BP 130/85, sizes) | `frontend/renderer/rules/common/SCORE.star` (`attr = "by"`) |

Surface-decided kinds (DATETIME date / time / year, RANGE kind, SCORE dose / ratio) stay in the renderer's rules; PLAIN look-alike buckets
(digit, caps, dotted, symbol, month) are computed by code for false-positive rates only.

## Renderer contract

`SpanFrontend` (`frontend/renderer/pipeline.py`) adds `~<value>` to each label of a span (`B-ORDINAL.hi~fem`) from the tagger's `attrs` (a value per word,
None = default). `frontend/renderer/spans.py` parses the suffix into the span's attribute. The switch is `RIME_ATTRS` (on by default; `0` drops the
values; `frontend/settings.py`). No suffix = the default reading. Scorers never see the suffix.

## Data

- Attribute pass: `dataset_generation/data/tagging_v6/attr.py` (Gemma 31B, enum per span, temperature 0, seed 4) over v5a-labelled rows.
- Gold on validation: `tagger/experiments/attr_v6/gold_attrs.py`, derived by code from the accepted readings, never trained on.
- Oracle ceiling and the `m_ind` result: `frontend/experiments/attr_oracle`, `docs/reports/tagger_v6_goal2.md`, `docs/results.md`.

## Shape guards (`attr_ok` in `shared/tags_v6.py`)

Used by the training targets of `tagger/experiments/attr_v6/train.py`: `ID.as_number` only for a 1-3 digit run with a Latin letter, no hyphenated
word, no capitals right before digits (SG-990, MH370), no 4+ digits, no digit-separator-digit; `ORDINAL.fem` never over a written
masculine Devanagari ordinal (5वां stands). The renderer applies the same `as_number` shape through `shared/tags_v7.py` `as_number_ok`.
