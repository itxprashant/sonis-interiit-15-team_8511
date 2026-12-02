# endterm_listening

**Question.** What do ours and the Appendix C baseline score on the PS Part 3 listening measures, `facts_and_names` (3 pts) and
`mixed_language_reading` (2 pts), when our own listeners follow PS §4.6 to the letter? The organisers run the official listening;
this is the rehearsal.

**Inputs.**
- The `generate` command's out dir: `manifest.csv` (only `system`, `pair`, `pooled_id`, `wav` are read) and the wavs.
- Replies `<pair>.jsonl` (`{id, text}`) and answers `<pair>.jsonl` (`facts` with `span`, `start`, `end`, `readings`; `names` with
  `recording`, paths relative to the answers dir) in the PS format. Stand-in: `eval/data/handwritten/submission/{inputs,answers}`.
  A pooled id `team/item` maps to the answer row `item`.

**Criterion.** No threshold. Report both measures and their points for ours and the baseline, per pair and over all 50 replies, with
Appendix A CIs and the paired difference. Rules (PS §4.6, `docs/reference/ps.md`; Appendix B, `eval/scoring/appendix_b.md`):
- Every listener hears each reply in two versions, once each, blind, mixed. The two versions of a reply are never adjacent.
- Facts: the listener types the words heard for each numbered fact, in any script. A fact is correct when it equals an accepted
  reading after normalisation (`match.py`: NFC, lowercase, punctuation, symbols, spaces and format characters dropped; no
  transliteration, so only the same script matches), or when the adjudicator marks it `correct` or `correct_unlisted`
  (follows Appendix B). Names: the listener plays the reference recording and answers same / different.
- Listener score for a reply = correct / (facts + names); reply score = mean over listeners; measure = mean over replies; points
  = 3 x measure.
- Mixed language: Q1 to Q3 word for word from the PS; a listener passes a reply only if all three are yes; reply score = share
  of passing listeners; points = 2 x measure.
- CI: Appendix A bootstrap over replies (`eval/scoring/appendix_a.py`), keys `facts_and_names` and `mixed_language_reading`,
  ours - baseline with identical draws, seed `--ci-seed` (default 4; the organisers' seed is not ours).
- Every decision (auto, adjudicated, name) is a row of `decisions.jsonl`.

## Run

```
OUT=outputs/endterm_listening      # ignored folder
python -m eval.experiments.endterm_listening.build GEN/manifest.csv REPLIES ANSWERS $OUT --seed 4 --listeners 5
#   -> $OUT/listeners/<pair>-NN.html + $OUT/listeners/audio/   (send the whole listeners/ folder; --listeners is per pair)
#   -> $OUT/private/key.json                                   (clip -> system, pooled id; never send)
# listeners open their page, finish, press "Download answers"; collect the JSON files in $OUT/exports/ (score --exports DIR to read another folder)
python -m eval.experiments.endterm_listening.score prepare $OUT ANSWERS
#   -> $OUT/results/adjudicate.html   (every answer that did not auto-match)
# the adjudicator marks it and sends back adjudication_<name>.json
python -m eval.experiments.endterm_listening.score finish $OUT ANSWERS --adjudications adjudication_*.json --ci-seed 4
#   -> $OUT/results/decisions.jsonl, scores.json, REPORT.md
pytest eval/experiments/endterm_listening
```

## Design

- **Audio** sits in a sibling `audio/` folder, not in the pages: the same bytes serve every listener, nothing is transcoded and a
  page stays small. Clip files carry the opaque clip id, so no name leaks the system or the reply.
- **Order** is per listener: Appendix A `select` over the clip ids (selection `listening_order/<listener>`), then a swap repair so
  two versions of one reply never touch (`mixing.py`). Clip id = sha256(`seed|blind|pooled id|system`)[:8]. Pages hold no system
  name and no pooled id; the key is only in `private/`.
- **Page** (offline, no network, no CDN): a play button that works once and has no player, no seek and no replay (a failed
  playback re-enables it); then the written reply with numbered, highlighted facts and names, a text box per fact, a reference
  button (replayable) and same / different per name, Q1 to Q3 yes / no, all required before Next. Answers are kept in
  localStorage and downloaded as one JSON. The accepted readings are never in a page.
- **Adjudication** is blind: the page shows the fact's written form, the accepted readings and the typed answer, nothing else
  (opaque ids). One adjudicator should mark all of it.

## Choices where the PS leaves room

- A reply with no fact or name has no facts score and is left out of the facts measure for both systems.
- A listener's clip with a missing answer is dropped for that listener; a listener who exported twice: the later export wins.
- `--listeners N` is per pair, each listener hears the 25 replies of one pair (50 clips). The PS asks for at least five per reply.
- A fact the listener could not make out is typed `?`; it goes to the adjudicator like any non-match.
- The `all` rows pool the 50 replies (the PS measure); pair rows are the same measure over 25.
- Two listeners' pages share one clip id per (reply, system); the order and the answers differ per listener.

## Manual

Recruiting the listeners (native speakers of the pair, at least five per reply), sending the `listeners/` folder, collecting the
exports, and the adjudicator's pass over `adjudicate.html`.
