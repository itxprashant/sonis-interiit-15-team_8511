# tagging_v5

The v5 sprint's labelling set (plan `docs/archive/plans/tagger_two_level_sprint.md`, schema `docs/components/tags_v5.md`). Question: do labels that follow the
eval definitions, plus denser synthetic replies with confusers, give a better tagger? Results: `tagger/experiments/two_level/README.md`.

```
prompt.py        labelling prompt v5a (16 tags + lang): v4a with TITLE / SHORT split from ABBREVIATION, and SCORE. tag.py --prompt <this file>
targets.py       phenomenon catalogue: key -> (family, weight, description), incl. confusers (looks like a fact but is not)
write.py         Gemma 4 31B writes K=5 replies per brief (pair x domain x register x act x script x targets); resumable; --dry prints prompts
rows.py          synth_raw.jsonl -> rows_synth.jsonl (dedup, train/dev split by brief)
jobs/gemma.sh   the cluster: serve Gemma (fp8) and run STEPS=write+synthrows+waitrows+label
```
Decontamination against eval happens in `tagger/experiments/two_level/build_data.py`. Criterion: `tagger/experiments/two_level/accept.py` (v5a labels vs eval gold spans).
