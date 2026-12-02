# Frozen 1,000-sentence Tamil role comparison

Compare the existing no-fallback practical frontend, the previous guarded
character editor, and the previously fitted contextual-mask MuRIL editor.
Show the existing mask + empty-context agreement arm separately. No new
head, tuning, threshold change, sample removal, or selection on these rows.
The character weights SHA256 is
`d71af7c557b2d5fbe6c4e1d83117c5b777aa05c14fd439e0ef7fbf7339a46e69`;
the archived contextual heads SHA256 is
`f840622fe848d5a9d57cc4f01b3118aba9450036fe3c4633ee8710b57027bcf7`.
All editors use the published complete-group/equivalent-reading/year guards.

Exactly 25 authored service domains (library to sports), 40 different
sentences each: 300 explicit IDs, 300 explicit counts, 100 with both
operations on the *same* digit string, 200 where an editor should leave
the practical reading alone, 50 calendar years and 50 exact scaled INR
amounts. The 300 single ID/count pairs match the written digits and
carrier frame. Half have leading zeros. The 100 double-role sentences
counterbalance clause order. Of the 200 KEEP rows, 50 each are neutral,
negated, conflicting or have a cue in a different clause. 700 sentences
use Tamil script without English words; 300 intentionally mix English
and Tamil. These are constructed examples, not natural recordings.
The 1,000 entire sentences remain unique after all digits are removed;
frames and subject matter repeat. Report distinct local model windows and
their overlap with the old benchmark and training separately.

The public dataset is generated from [the authored topics and constructor](../../../dataset_generation/data/pronunciation_editor/tamil_role_1000.py).
Seed 4. Shuffled complete sentences SHA256
`f696c6c5a0e0bc5cf611375d69f6c8775368eec77922d23672ff0e83c248ebf7`;
gold JSONL `22b7c31261ce9c1b589720de6144ba7be947b6560bd7393e0289fed0bfb47f0b`;
CSV `390469273c57b21da7b8ef042b5973cd1b94adc439bc8d86f5389b835027b650`.
No earlier natural-corpus holdout is opened. Only ID + raw text goes to
the practical checkpoint on the cluster. The frozen experimental head sees
only the same five-word clause window with one [MASK], not the digits,
role, section or domain. Use the locally reproduced public encoder and
check the resulting logits/decisions against anchors from the previous
The cluster run before using them. Do not train on the new sentences.

**Scoring decided before inference.** Score the final complete text,
locating each authored fact by source offsets with the same existing
verifier for all systems. Accept the supported Tamil/English spoken
variants: all digits and their order matter for an ID, the integer value
matters for a count, calendar-year alternatives are valid, and an INR
amount includes its exact coefficient, currency and scale (or a fully
equivalent subunit-free INR value). Failure to verify is retained as a
non-pass and reported separately from a proved opposite role. Dual-role
sentences require both sites. A KEEP sentence passes if the full output
is byte-identical to the practical frontend; this tests intervention,
not whether the incumbent pronunciation was correct. Report the raw
selector's abstention rate separately from the actual kept text.
The total /1,000 is explicitly the mix of these different requirements.
Show totals by stratum, style, leading zero, matched pairs, and
case-by-case wins/losses; provide a paired interval resampling the 25
domains and disclose shared frames. No TTS or listening claim.

**Supplement added after the source-only analysis, before seeing any new
practical output:** replay all 50 INR rows under the historical renderer
`b24d345` on the same practical GPU-predicted tags. First require the
current renderer to reproduce all 50 actual outputs exactly. Distinguish
verified monetary errors from forms that cannot be verified. This asks
what the already-shipped decimal repair contributed and does not change
the four primary policies, examples or scoring rules.
