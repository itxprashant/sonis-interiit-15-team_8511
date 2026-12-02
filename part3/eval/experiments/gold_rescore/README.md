# Rescoring finished runs against the merged eval gold

**Question.** The merge of 30 Nov (endterm -> 84276a2f) widened the eval gold of `clean`, `devr` and `handwritten`: numbers in the reply's language,
mixed-code readings, Latin letters with native digits for ID / LETTERS, Ms. read as Miz, and a few spelling variants in `eval/scoring/text.py`.
Every end-term run before it was scored against the old gold. What do those runs score against the new gold?

**Inputs.** A finished run folder under `$W/holy_out/<run>` (its traces, transliterations, ASR transcripts, speaker similarity and audio are
used as they are; nothing is rendered or spoken again).

**Method.** `rescore.py <src> <dst>` (`rescore.sh` passes `$W/holy_out/<run>` and `$W/holy_out/$DST/<run>`, `DST` default `g2`) copies the folder (its sub-folders, `wav/` and `part4*/`, are linked, not copied), rewrites
the copy's `items.json` from the current `eval/data/<set>/final.jsonl` (facts, others, names, the gold spoken text, flags; same items, same
reply text, asserted), and runs `bench score` there with the run's own SET / SPLIT / SANITIZE and `AUDIO` set to the systems it spoke. The original folder is never written.
The systems scored by ear are the ones the run spoke (its `tts.json` record, else the systems with a heard score in its own
rows), never the bench's default list. When the run spoke the gold text, the `oracle` row keeps the text its audio was made from
(the old gold text) and is scored against the new facts; a new gold text was never spoken.

**Correction (30 Nov).** The first pass (`g2/`, jobs 223801 and 223806) set neither: runs older than the `tts.json` record lost the heard
scores of systems outside the default list (`rules@e2e`, `baseline_clean@e2e`, `spans_noplan@e2e`, `spans@decode`), and the oracle row
read the new gold text, whose clips do not exist (oracle heard 6.2 on hand-written). Its text columns stand. The runs with audio
are rescored again into `g3/`.
The LLM judge is not rerun (its verdicts were given against the old gold).

**Criterion.** None (a measurement). Reported next to the original numbers in the end-term runs report.

Run: `submit -v RUNS="r1_test+r1_hand" eval/experiments/gold_rescore/rescore.sh` from the repo root of the synced code (`DST=g3` for another output folder; a run folder that exists is skipped).
