# Part 4 scoring code (problem statement rules)

The PS asks every team to compute the automatic measures itself, with the required selection and
bootstrap code included in `code.zip`. This folder implements Part 4 exactly as the PS defines it:
- `pool_manifests.py`: the released Part 4 inputs -> one pooled manifest for `run_part4` (clip ids `team_id/clip_id`, our own team's clips left out, audio paths relative to the new manifest; README section 3.5).
- `appendix_a.py`: the SHA-256 selection and bootstrap from Appendix A. It reproduces the PS worked example: seed 123, `facts_and_names`, r = 1 gives positions 0, 8, 1.
- `part4_score.py`:
  - agreement with listeners (3 points);
  - word identification (1 point);
  - pairwise ranking (1 point);
  - the usable-coverage rules;
  - the undefined-score rule (a constant vector has correlation 0, a predicted tie is wrong);
  - the moving of points for unavailable measures;
  - the missing-output rule (Part 4 scores 0);
  - 95% CIs from the Appendix A bootstrap, using the exact measure keys.

## Run

```bash
python -m scoring.part4_score --seed <published seed> \
    --set T0001=<released>/part4/T0001 --set T0002=<released>/part4/T0002 \
    --scores system=outputs/part4/system/part4_scores.csv --scores baseline=outputs/part4/baseline/part4_baseline_scores.csv \
    --out evaluation/part4
```

- **Sets.** Each `--set` is a contributed set folder: `inputs/manifest.csv` and `answers/{ratings,heard_words,clip_metadata}.csv`.
- **Scores.** Each `--scores` file holds `clip_id, criterion, score, predicted_word`. `clip_id` is pooled (`team_id/clip_id`), or plain when a single set is scored.
- **Comparisons.** The first `--scores` is the system. Every other one is compared with it on identical bootstrap draws, as the PS requires for paired measures.
- **Partial runs.** `--criteria pronunciation` scores one criterion for development. Such a run is marked PARTIAL and is not a full Part 4 score.
- **Outputs.** `part4_summary.txt` (coverage of every set, each measure with its CI, the points and the paired differences) and `part4_results.json`.

## Interpretation choices (where the PS leaves room)

- **Agreement listeners.** "Listener 1" and "listener 2" of a clip are its two ratings ordered by `rater_id`. If every clip of a set has the same two raters, this is exactly per-listener; otherwise it is the closest reading, since agreement needs only the two ratings of each clip.
- **Pairwise ranking.** Ratings are matched by `rater_id`, not by position. A pair counts only when the same two raters rated both clips and each of them strictly prefers the same clip (that listener's rating of clip A against that listener's rating of clip B). A pair whose clips were rated by different raters is left out, and its coverage line gives the count.
- **Word identification.** An item needs the heard words of two different `rater_id`s, and the same word from both.
- **Word comparison.** Words, predicted words and rater ids are compared after Unicode NFC and stripping outer spaces.
- **Clip count.** A clip without exactly two ratings (or two heard words), or whose two come from the same `rater_id`, is left out, and the coverage report says so.

## Tests

```bash
python -m pytest scoring/tests -q
```

The tests build a labelled set with known answers. Agreement is checked against `scipy.stats.spearmanr`, and word ID against hand counts. They also cover constant scores, missing outputs, the coverage minimums, the point-moving rules and the matching of ratings and heard words by `rater_id`.
