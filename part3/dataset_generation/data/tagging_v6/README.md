# tagging_v6: attribute pass + v6 synthetic replies (goal 2)

Leaf labels stay prompt v5a (`../tagging_v5/`). v6 adds:

- `attr.py` a short Gemma 31B pass per row: every span whose leaf has context values (`shared/tags_v6.py` ASK: ORDINAL fem,
  ID as_number, SCORE by) gets one value from an xgrammar enum (`default` = today's rule); temperature 0, seed 4. Output = the input
  row + `spans` [{i, j, leaf, s}] + `attr_status` ok | none | error + `attr_prompt` sha. Resumable, sharded (`--shard i/n`), `--dry`.
- `targets.py` + `write.py` D2 attribute cells (feminine ordinals, label numbers, BP readings, ...) and D3 look-alikes (PLAIN words
  that look like numbers / codes / caps). Briefs: RNG `tagging_v6_synth`, ids `v6s:<pair>:<i>`. Rows -> v5a labels -> attr pass.
- `jobs/gemma.sh` steps `write6 synthrows6 waitrows6 label6 attr:<set>.<set>` (sets: val v5dev v5train rule16 synth6).

Outputs on the cluster: `workdir/member_a/tagger_v6/data/` (never in git).
