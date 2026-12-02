# Tamil pacing and punctuation: handoff after the role experiment

The reported problem is audible: unnatural gaps near facts, uneven timing, and
punctuation that does not shape the delivery of whole replies. The Tamil editor
experiments score the chosen reading, not these properties. The earlier 60
OmniVoice clips were isolated MONEY alternatives with FLEURS references and no
listener ratings. They cannot establish how a Tamil-English reply sounds through
the pooled speaker's Part 2 system.

The parent project's `docs/ps.md` §4.6 gives Part 3 **two points** for a
listener passing all three mixed-reading checks: language, same speaker and
natural bilingual delivery. It expressly lists unnatural pauses at language
changes, misplaced stress and flat reading. The separate three-point measure is
fact/name correctness. Neither character error rate nor an aggregate silence
statistic is the competition naturalness score.

**Where to look.** [The renderer](../../frontend/regex_based/render.py) emits
punctuation and language tags. [The plain-text path](../../frontend/regex_based/pipeline.py)
removes tags and collapses whitespace (including line breaks). Check the actual
render trace: commas inside amounts and dots inside decimal facts are not phrase
breaks. [The Part 3 evaluation runner](../../eval/runner/audio.py) passes full
strings to OmniVoice with one FLEURS reference per language. The parent project's
`docs/part2_progress.md` §5 describes a different prompt: enrollment followed
by native audio converted into the speaker's voice (`pvc_mix`), plus a
verification/reseed policy. A FLEURS-only reproduction is a control, not a
reproduction of the reported speaker. Past Part 2 runs found prompt-dependent
rate changes and reported 12 garbled Tamil outputs under fixed duration. The
parent `OMNIVOICE_EXPERIMENTS.md` measured the latency of chunking but explicitly
left its effect on quality **untested**.

**First audio comparison once this track resumes.** Use fresh, authored,
full Tamil-English replies with a fact inside a clause, adjacent to a legitimate
boundary, and next to a language switch; include punctuation-matched nonfact
controls, questions, and lists. Record raw text, labels, normalized surface,
exact text/token sequence delivered, exposed chunk boundaries, reference
waveform/transcript hashes, and seed. Compare one change at a time:

1. Current handoff; punctuation removed as a sensitivity control; then only
   restore **source** clause punctuation lost during normalization. Check
   exact word sequence, protected fact span and reading in all arms.
2. With identical lexical text, test default generator chunking against a
   single whole-reply call with chunking explicitly disabled where supported.
   Only then test clause-based chunks that never split an amount, date, ID,
   name, or language switch alone. Log actual chunking and any joining silence.
3. Repeat paired conditions with the same pooled Part 2 prompt as the reports;
   compare the FLEURS control separately. Use the same seed/voice for each
   within-speaker comparison, record first-pass errors and report any fallback.
   Never select a seed by listening to its answer.

Measure boundary-specific silent gaps with validated word alignment, articulation
rate *excluding* silence, duration of uninterrupted fact readings, question
contours, and errors in the spoken facts. Manually check alignment on a subset,
especially at code switches; exclude uncertain word boundaries with coverage
reported. Punctuation need not imply literal silence. A pause detector or
ASR cannot prove naturalness. Blind native listeners should separately assess
fluency, gaps, stress, speaker continuity and heard fact; record ties and
randomize side/order. No listeners or scored recordings are claimed here.
The current active allocation is for Tamil role selection; these audio arms are
not part of that allocation.
