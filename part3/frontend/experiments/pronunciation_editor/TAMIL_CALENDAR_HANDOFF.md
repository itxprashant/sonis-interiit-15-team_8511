# Preserve a Tamil date in the practical renderer and experimental editor

The real 190720 GPU replies show two separable problems. With the original
Tamil labels, a multi-fact span ending in an ordinal month/day synthesizes
the word தேதி. If the next source word is already தேதி, the output can say
it twice. Correct only the interface between an ordinal date fact and its
explicit following noun. Preserve a written repeat, genuine sentence breaks,
case endings and independently parsed years. Do not deduplicate general text.

Separately the trained evidence-agreement editor actually replaced three
whole years with spelled digits in two natural replies. All three were
DATE items in the practical readout. Add an opt-in alternative after the
existing whole-number + evidence-agreement arm: an ID edit to a four-digit
1900–2099 source already parsed as a *standalone year* requires explicit
same-clause ID support from the existing conservative training-head index.
The broad-veto control declines such edits even when the context explicitly
says ID. Preserve existing experimental results; do not deploy this rule
as a general year/ID detector. Report what changes in the earlier 69
natural replies and 288 authored replies without calling them fresh tests.

For separate raw-source verification use the same 69 original natural
replies, a fully crossed authored date-noun matrix (year present/absent,
two months, two days, two ordinal spellings, three noun endings and two
sentence punctuation styles), written repetition/boundary controls, and
matched year-shaped values in explicit ID, quantity and calendar contexts.
Send only raw strings through the ordinary GPU frontend. Check full emitted
words, including exact inflection and punctuation, and compare the former
renderer on the same observed tagger decisions. Count irreproducible or
unverified cases separately; do not equate them with wrong facts. The
matrices are controlled regressions, not a Tamil-wide listening score.
