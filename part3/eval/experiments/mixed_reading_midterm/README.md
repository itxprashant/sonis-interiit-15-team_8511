# mixed_reading_midterm

**Question.** What do ours and the Sarvam-M baseline score on the PS Part 3 measure `mixed_language_reading` (PS §4.6) on our
development data, for the mid-term `results.csv`? The measure comes from listeners, so we run an in-house blind listening test that
copies the end-term protocol.

**Inputs.**
- Bench run `v7_rules`, the run behind `docs/archive/midterm/results_part3.csv` and Table 5 (`docs/archive/midterm/RESULTS.md`; baseline trace md5
  `3a3c70a2…`). Ours = `regex@e2e`, baseline = `baseline@e2e`. Same OmniVoice voice per pair, the same audio the `facts_and_names`
  rows were transcribed from.
- Replies: `eval/data/clean` `test` split (269 hi-en, 250 ta-en).

**Selection (genuine switching, then Appendix A, then a manual review).** The first draw (plain Appendix A over all `test`
replies) gave replies that were mostly one language with a few borrowed nouns, and two hi-en replies with no English word at all.
Those barely test switching, so the sample is now drawn in three steps:
1. **Prefilter** (`mixing.py`). Over the plain words, skipping facts and names, a reply needs an English run of 3+ words, a native run of
   3+ words, and 2+ changes between runs of 2+ words. Both the gold labels **and** the tagger's labels (`v7_rules/labels_tagger.json`)
   must pass, and the reply has at most 40 words (PS limit). This leaves 65 hi-en and 56 ta-en candidates.
2. **Order:** Appendix A `select` with seed **4** (ours; the organizers' seed is not out), selection names `part3_replies_hi-en` / `ta-en`.
3. **Manual review** (`review.json`): candidates read in that order until 25 per pair were accepted (46 hi-en and 35 ta-en read; 21 and
   10 rejected, each with its reason). Accept: genuine switching, a realistic agent reply (no user messages or social-media posts),
   coherent and clean text (no all caps, glued typos, garbled or implausible content), PS script format.

This is a harder, switching-heavy slice of the `test` split, not a random sample of it. Say so next to the numbers.
The clip order on each page is the same hash over the blind codes (`listening_order_<pair>`), with ours and the baseline mixed.
Blind code = sha256(`4|blind|item|system`)[:6]. Our item ids contain `:`, which Appendix A's ID alphabet does not list. The hash is
still well defined.

**Audio provenance.** `v7_rules` synthesized only 141 new clips. The rest, 40 of our 100 included, were reused by clip key
(md5 of `pair|text`) from earlier runs with the same model, voice, seed 0 and batch 8, and the WAVs stayed in those runs' folders.
`wav/SOURCE.txt` on the cluster records the source of each clip: 65 from `holy_out/v7_rules/wav`, 35 from `holy_out/v6/wav`. These are the
clips whose transcripts the table run reused.

## Scoring criteria (what listeners answer, what we compute)

Each listener does the 50 clips of their native pair. Per clip, three yes/no questions, word for word from PS §4.6:

1. **Right language:** was every word said with the sounds of its own language? No if a word is read in the wrong language (the
   Hindi *the* read as English "the"). Also no if an English word does not sound the way an Indian English speaker says it.
2. **Same person:** did the voice stay the same person across every change of language? No if, at any change, the voice sounds like
   a different speaker or its quality jumps.
3. **Natural:** does it sound like a fluent bilingual speaker? No for unnatural pauses at changes of language, stress in the wrong
   place, or a flat, robotic reading.

Our additions, which the PS does not specify (stated in the report):
- Listen once and replay only after a playback problem. The export logs play counts.
- Playback speed control (1x, 1.25x, 1.5x, 1.75x or custom 0.5–3, pitch kept). Listeners judge Natural as at 1x. The export
  logs the speed of the last play of each clip (`rate`), so sped-up answers can be split out.
- The original reply text is shown under each player. It is the same for both systems.
- Fact correctness is out of scope unless a word is in the wrong language or sounds unnatural. `facts_and_names` scores it.

Computation (`score.py`; `scorer.html` runs the same code in the browser, and both agree to the digit on a fake set):
- A listener **passes** a clip iff all three are yes. A clip with any answer missing is dropped for that listener.
- **Reply score** = passes / listeners for that reply and system. **Measure** = mean over replies that have at least one listener for both
  systems. `all` pools the 50 replies. Value is a 0–1 fraction. End-term points would be 2 × measure.
- **CI:** Appendix A bootstrap, key `mixed_language_reading`, replies sorted by UTF-8 id, 1,000 replicates, positions 24 / 974.
  Ours and the baseline share draws (paired), and so does their difference.
- A listener who exported twice for a pair: the later `exported_at` wins.

**Criterion.** No pass/fail threshold. Report the measure for both systems with n replies and listeners per reply. Ours beats the
baseline only if the CI of the paired difference excludes 0.

**Caveats for the report.** The listeners are team members (not blind to the project, though blind per clip). There are fewer than
the PS's ≥5 listeners per reply. With n = 25 per pair, the CIs are wide.

## Run

```
python -m eval.experiments.mixed_reading_midterm.sample        # key.json, wav_list.txt (committed); needs review.json to cover the order
# fetch: copy the 100 WAVs named in wav_list.txt from the cluster holy_out/v7_rules/wav (else v6/wav) into outputs/mixed_reading_midterm/wav/
python -m eval.experiments.mixed_reading_midterm.build         # outputs/mixed_reading_midterm/listen_{hi-en,ta-en}.html, scorer.html
# drop every returned mlr_*.json into answers/ (files from an older page version are skipped by name of their version)
python -m eval.experiments.mixed_reading_midterm.finalize      # scored.json + the rows in docs/archive/midterm/results_part3.csv + Table 5 block
python -m eval.experiments.mixed_reading_midterm.finalize --dry   # print the CSV and the table without writing
python -m eval.experiments.mixed_reading_midterm.score         # numbers only
```

Send `listen_hi-en.html` to Hindi listeners and `listen_ta-en.html` to Tamil listeners. Each page is one self-contained file
(about 6.4 MB, audio inline as MP3). It saves answers in the browser and exports `mlr_<pair>_<name>.json`. **Never send `scorer.html`**:
it holds the unblinding key.

`finalize` is safe to rerun as files arrive, with any number of listeners per pair (1, 2 or 3; the caption states the count). It only
touches the `mixed_language_reading` rows of the CSV and the lines of `sections/tab-p3.tex` that end in `% mlr` plus the caption sentence
starting "Last block:". If `eval.runner.results_csv --tex` regenerates Table 5, run `finalize` again.
