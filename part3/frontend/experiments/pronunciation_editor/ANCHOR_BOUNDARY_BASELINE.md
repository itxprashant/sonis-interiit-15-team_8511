# Source-context boundary prediction on raw Tamil-English replies

Freeze this diagnostic before fitting. Use only the existing 2,400 retrieval
training spans and the already exposed 600 validation spans, bound to their
file hashes; require disjoint raw reply hashes and IDs across splits.
The tags are from the open Gemma tagging run; there is no reading teacher,
no closed-model corrected bank and no human boundary label. Never open test.

**Conditional grouping task.** Within each reference span, supply the index
of its first whitespace word containing a decimal digit. This is an anchor,
not its boundaries. Every policy gets exactly this index. Raw text and the
language pair are the only other inputs. Do not pass tag/class, reading
language, source/dataset ID, metadata, reference text or length. An inference
system can enumerate every digit-bearing word but that introduces extra anchors;
this diagnostic cannot claim end-to-end detection precision or deduplication.

Compare the one-word anchor, the training pair's most frequent joint
(left,right) extension, and two models with the same two independent
multiclass logistic heads. Predict 0, 1, 2, 3 or overflow additional words on
each side. Train overflow explicitly; abstentions and invalid boundaries are
misses and never removed from the denominator. Do not clip a prediction to
the reference. The shape model sees the language pair and word-shape features
at offsets −4 through +4 (script, digit/letter/punctuation shape, casing,
and sentence edges). The lexical model adds case-folded words at the same
positions with each contiguous decimal sequence anonymized. Vocabulary is
fitted on training only. Fix L2 logistic regression C=1, LBFGS, seed 4 and a
500-iteration convergence limit. Use the same data; no validation selection.

Report exact whole-word boundary agreement, left/right agreement, excess
versus missing words and coverage of the three-word ceiling for all, each
language pair, and Tamil-reading spans separately. Compare fixes/regressions
against each baseline on Tamil-English. Bootstrap paired gains over distinct
raw replies, not individual words or independent span labels. A score is
agreement with provisional source boundaries, not a correct fact, listening
score, improvement to MuRIL or permission to speak a selected span.
