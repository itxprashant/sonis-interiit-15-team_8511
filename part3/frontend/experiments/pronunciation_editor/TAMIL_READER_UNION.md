# Tamil full-reply reader selection

The practical parser can already execute native rupee amounts which the
experimental grammar cannot. Test two separate questions: does this help
against the actual MuRIL frontend, and does a learned choice between digit
and quantity readings help beyond adding that parser? Never count a new
candidate as a successful output by itself. Work in the no-LLM Part 3 text
frontend; TTS pace is a separate study.

1. Baseline: load the same V2 MuRIL+CRF checkpoint, IndicXlit, public MuRIL
   spelling reranker, and practical regex readers as the default no-fallback
   path. On the cluster render whole raw replies. Store word labels, source-bound
   renderer items, and final tagged and plain text. Rejoin the unchanged
   items and require byte-identical output. The GPU input may contain only
   text and its opaque digest, never a span, role, or reading. Smoke first on
   the previously audited seven native-rupee expressions crossed with their
   three spelling/value alternatives. Deduplicate *whole text* before inference.
2. New authored Tamil support replies: two integral numerals of identical
   shape and value in each reply. One is an identifier, one a count. Swap
   the two contexts holding the digit strings fixed. Include a third money
   expression in a balanced subset and leading zeros for **both** roles.
   Include separate guard replies with dates/times, units, ranges, phone
   numbers and codes. Use separate numeric stems and carrier frames in
   training and scoring. Report familiar cue surfaces, new forms of familiar
   Tamil stems, and unseen cue roots separately. All results are development
   evidence, not representative corpus accuracy. Train on exact authored
   facts only. The 600 natural test spans stay sealed.
3. Compose edits only on complete, non-overlapping, source-bound renderer
   items. If an incumbent item would be cut or a neighbouring fact might be
   swallowed, abstain. Keep the default item for all other text and run the
   original final joining and sandhi. On this comparison, bare integers are
   3–5 digits; compounds, signed forms and protected phone/unit/date contexts
   are outside scope. Currency candidates require an explicit source marker,
   an independently valid positive-syntax amount and an existing practical
   reader with the same exact typed fact.
4. Compare the actual unmodified baseline, baseline plus explicit money,
   a fixed exact-cue reader, a learned word-only reader, and a learned reader
   with Tamil character fragments. Keep the offered candidates and money rule
   identical in the last three. Use a local clause window, anonymize numbers,
   train balanced logistic regression (C=1, seed 4), and select an integer
   reading only at probability >=0.70; otherwise preserve the baseline.
   No tuning on the development output. Credit Tamil and English approved
   factual readings, preserve all digits of identifiers, and test counts as
   numbers; do not force string identity across valid styles. Separately
   report full paired-role accuracy, abstentions and changed guard outputs.
   A learned improvement requires positive paired differences against money
   alone and the fixed rule on new Tamil forms; a syntax gain alone is not
   evidence for a learned improvement. No default promotion or naturalness
   claim from this study.

**Frozen inputs and model.** Training: 256 replies / 512 integer roles,
SHA-256 `650ad9c7fdf9b080e59fc6523fe0380f1785f00cdde7af49060e1714acf62fcd`.
Development: 96 replies in each of three strata and 24 separate guards.
The blind 312-reply pack is `e7d87dc800fd19d141ba980b6780f9e35241955c8d551449d99c37647e7e01e5`.
The two stored logistic fits together hash to `d71af7c557b2d5fbe6c4e1d83117c5b777aa05c14fd439e0ef7fbf7339a46e69`.
The fixed rule uses complete training cue phrases. Learned models see up to
five words on either side in the same clause: word identity and side, plus
three- to five-character fragments for the subword fit. The numeric value,
source labels, template IDs, and the other clause never enter the classifier.
Training and scoring use different frames. The inflected subset has its own
grammatical frames: comparing raw difficulty across subsets does not isolate
an inflection effect. Compare the word and subword models on the *same* rows.

Score the actual output around each original digit occurrence. Temporarily
mark its rendered items, then remove the markers and require byte-for-byte
recovery of the complete plain text. Count clean mappings that express the
typed fact in approved Tamil or English forms. Report a proved opposite role,
unknown reading and unavailable alignment separately; absence of proof is
not a human verdict. Bootstrap the paired difference in replies getting
both integers right over cue-pair-by-frame cells, keeping swapped replies
and numeric draws together. Cells share linguistic material so these
intervals describe the authored pack, not the population of Tamil speakers.

## Practical repair replay

The baseline GPU trace of the 27 natural inputs exposed a real adjacent-amount
boundary error. The second native rupee abbreviation can be parsed as the end
of the first amount, introducing a full stop absent from the source and losing
the word break. Restrict the repair to adjacent, independently parseable scaled
amounts. Preserve sentence stops, amount suffixes, range connectives, and the
current style on equivalent amounts.

For the post-repair replay send only raw strings for those same 27 sources
plus the 192 precision and 96 regular-amount inputs of the independent decimal
audit. No new model fitting or target fields go to inference. Compare complete
natural replies directly across two GPU executions. For authored decimals,
decode the amount in the actual complete output, count incorrect, unverifiable
and crashing cases separately, and compare the old renderer on the same
GPU-predicted tags. Require a byte-exact replay of the corrected GPU text
before claiming a matched renderer comparison. These are targeted regression
measurements on existing data, not a new natural holdout or a listening test.
