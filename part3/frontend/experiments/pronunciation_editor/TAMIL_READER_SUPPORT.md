# A selective guard for unfamiliar Tamil role cues

On the original, now exposed development pack the subword selector picked
the right role on 453/576 sites, picked the other role on 78, and abstained
on 45. All 78 mistakes were on the new-head stratum. The word-only model
was correct on 321, wrong on 12, and abstained on 243. A more aggressive
selector cannot be called safer solely because it commits more often.

Freeze a follow-up before measuring it. The role vocabulary is only the
last word of each ID or count phrase from the original authored **training
set** (a Tamil nominal-head assumption). All other Tamil words in those
training replies form the background vocabulary. Compare a local token with
the head and background vocabularies by Unicode edit similarity, without
stripping vowels. Require a score of at least 2/3, a 0.15 margin against the
other role and a 0.05 margin against background. Ignore words without Tamil
script. Decline a clause with negation or conflicting supported roles. Use
exactly the original local window; values and evaluation labels are not
features. Test (a) the support rule on its own and (b) only when it agrees
with the already frozen subword classifier. No threshold search. Retain the
practical frontend's reading on rejection. This is an additional guard,
not a revision to the original five-arm comparison.

Re-evaluation on the old pack is **post hoc**. Separately freeze a small
new authored stress set before scoring: clitic and object-case forms of known
role heads, near-spelling non-cues, and clauses explicitly rejecting or
contradicting a cue. Do not count an abstention as an improved reading:
report correct/wrong commitments and abstentions separately; compare
to the original subword model and the support-only control. Negated and
unlicensed examples test whether the layer leaves the frontend alone, not
whether every incumbent reading is correct.

As an external **diagnostic only**, evaluate token acceptance on nominal forms
in the training partition of [UD Tamil-TTB r2.16](https://github.com/UniversalDependencies/UD_Tamil-TTB/tree/d7432d3963ff9107764d869dd3c6598417884f3d).
It originates with Loganathan Ramasamy's Tamil Dependency Treebank; UD
contributors Loganathan Ramasamy and Daniel Zeman. The [treebank license](https://github.com/UniversalDependencies/UD_Tamil-TTB/blob/d7432d3963ff9107764d869dd3c6598417884f3d/LICENSE.txt)
is CC BY-NC-SA 3.0. Do not train the selector or its guard on that file or
copy sentences into this repository. Compare observed one-token NOUN/PROPN
forms to their annotated lemmas; report accepted forms of known head lemmas
and acceptances of other lemmas, without equating a lemma match with a
number's semantic role. This is linguistic coverage, not listening evidence.

The fresh 144-row stress pack hashes to
`8fde3b47982c5a7f5b636a8d8f6a463716edc7937cb96a957d835a59a3f96c9e`.
It has 64 positive role sites (32 clitic and 32 object case), 32 near-word
controls, 32 negations and 16 conflicting-cue controls. The external
treebank's training file hashes to
`39b9bfbe31027ddf27e323f2ef7bc07c73426d4cffa74479a43d99d06be1acb2`.

## Reach of the new whole-reply selector on exposed natural text

A coverage check on the original training partition found 216 bare-integer
proposals in 1,413 distinct Tamil-English replies. Four-digit years near named
months appeared among them. Before scoring validation, freeze a diagnostic:
run all five unchanged integer policies on each complete raw reply in the
same exposed train and validation partitions. Count proposals, commitments,
abstentions, distinct affected replies, and digit-by-digit decisions in an
explicit calendar context. For that context require a 1900–2099 four-digit
year immediately next to a written month, optionally with its day, or
immediately before a Tamil year unit. The test is deliberately narrow.
Calendar-year contexts license a distinct reader; report ID decisions as
potentially inappropriate interventions, not proof of a spoken error.
The proposal and policy receive only the original raw string. No tags,
teacher judgments or annotations enter them. This is coverage, not accuracy;
unknown numbers remain unlabeled. Do not open original held-out files.
