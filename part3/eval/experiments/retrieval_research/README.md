# Matched reader evaluation

Question: does the trained evidence-conditioned selector improve over the first
candidate and the trained no-evidence selector on exactly the same decisions?

Also compare with `guarded_top_candidate`: the first beam not mechanically
rejected, or abstention if all fail. It reads only the stored literal checks,
never judge labels. A gain over the raw top beam that merely matches this cheap
control does not demonstrate a benefit from learned selection. The report keeps
that paired gate separate, and marks it unavailable for legacy inputs without
candidate checks. Candidate generation and training remain unchanged.

Inputs: independently judged, provenance-preserving decisions and model picks.
Labels are open-model proxies, not human annotations. Report unusable requests
from the preparation stage alongside usable-subset results. Four-beam candidate
zero is the top beam, not an independently measured greedy decode.

`python -m eval.experiments.retrieval_research.report --help` reports factual
accuracy, abstention, candidate oracle, conditional selection accuracy and paired
bootstrap intervals clustered by original reply (seed 4). Language, tag and
global-family slices remain separate. The positive lower interval criterion is
a necessary gate only: end-to-end regression, soundness and audio checks are
also required before promotion. Initial results use one training seed.

The primary paired effect gives each original reply equal weight (mean of its
selected-span accuracies). Also report the micro span effect explicitly. This
avoids allowing replies with many selected numeric spans to dominate the gate.
It remains a component proxy, not the PS's listener score for a complete reply.

The held-out split is evaluated only after checkpoint and inference settings
are frozen. Iterative error inspection and grammar repair use training and
validation data, never held-out errors.

`review` builds blinded CSV packs balanced across pair/tag/generalization slice.
It deduplicates identical readings, randomizes options with seed 4, omits machine
verdicts, and saves the private system mapping outside the reviewer directory.
It never overwrites an existing review version. Audio request lists support a
later matched synthesis stage; text-only packs do not imply listening evaluation.

`judge_controls` constructs 30 numeric-value and leading-zero diagnostics in the
three reading languages. Their labels are explicit invariant checks, not human
gold, and are never used for reader training or example retrieval. Inspect false
acceptance and invalid-response rates before admitting model-judged labels.

The frozen `--suite extended` adds 132 fresh-value diagnostics: both display
orders, zero/two acceptable candidates, omitted signs/leading zeros, and changed
units/currencies. The minimum for bulk proxy labeling is zero false accepts,
at least 95% exact sets overall and 90% in each language. Order inconsistency
is reported. This is an engineering filter, not a general correctness guarantee.
All scores verify the output's request hash before interpreting candidate IDs.

`--suite money_precision` adds a separate, fresh diagnostic for the literal MONEY
hypothesis: inserted rupees inside dollar amounts, a lost fractional digit,
changed scale and currency inserted into a weight denominator. It uses existing
cardinal atoms and copied source words, independently of the proposed reader.
All three languages, both orders and zero/one/two acceptable sets yield 72 cases.
Use the same zero-false-accept / 95% overall / 90% per-language threshold. These
cases supplement the frozen 372-control gate; they do not retroactively change
an in-flight job or become training data. A failure limits confidence in the
corresponding proxy comparison even if the older, broader gate passed.

`--suite surface_variants` tests a newly observed supervision weakness: a model
can reject faithful readings because they omit source commas/quotation marks or
change harmless phone grouping, despite the policy allowing such variation.
Fresh cardinal, ordinal, money and single-phone controls pair equivalent readings
with changed-value distractors, in both orders and all three languages (96 cases).
Require the existing exact-set/false-accept thresholds; false rejection matters
because it can teach a selector to prefer formatting over numeric correctness.
These diagnostics never become prompts or reader targets. Preserve current runs
and labels; a failure requires an explicit new supervision version before any
strong learned factual-gain claim, rather than silently editing old judgments.

`joint_report` scores a validation challenger and its explicit regex fallback
from joint judgments. The original preparation manifest binds system identities
to candidate strings before scoring. Before creating a new decision/report version it recomputes
control scores, verifies readiness and artifact hashes, requires identical model
and runtime configurations, and checks every source/candidate/request binding.
Missing/duplicate predictions or a favorable subset are rejected. Empty candidate
sets stay failures; judge-unusable cases and the requested denominator are both
reported. This makes the literal-MONEY comparison reproducible without treating
proxy decisions as training supervision or selected-validation intervals as a
held-out result.

Repeat `joint_report --system NAME` to audit a multi-system pool whose exact
reading mappings were frozen before judging. `--contrast LEFT RIGHT` adds matched
comparisons against an improved fallback or an ablation control. All policies
share the same usable set and requested denominator. Multiple-system reports use
the explicitly prepared fallback policies; they add no implicit final fallback.
Selection across these validation comparisons still needs frozen confirmation.

`audio_probe` uses the existing OmniVoice and Indic Transcribe core assets and
the benchmark's fixed FLEURS reference voices. Question: do the changed readings
remain distinguishable in actual speech, and does the audio path execute reliably?
Inputs are the blinded review pack for **all changed validation MONEY spans**,
without filtering on judge correctness. A one-case-per-pair compatibility run
precedes the complete change slice. Both alternatives use seed 4, batch 1, the
same voice and pinned generation settings; identical text shares a clip. Preserve
raw native-mode ASR transcripts, waveform hashes, failures, timing and asset/code
fingerprints. The compatibility criterion is complete synthesis/transcription
without errors. These are span-level audio diagnostics; human listening and full
pipeline quality remain separate gates. No default frontend change is implied.
