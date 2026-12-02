# endterm_eval

**Question.** What does the team's Part 4 evaluator (`member_d/judge/judge.py` on the shared cluster tree, frozen) say about the
clips of our end-term bench runs: naturalness, pronunciation and speaker similarity of ours (`spans@e2e`), the rules-only control
(`rules@e2e`), the Appendix C baseline (`baseline@e2e`) and the gold spoken text (`oracle`), with the bridge on (R1) and off (R2)?

**Inputs.** A finished bench run folder (`eval/runner`, one per voice, bridge and TTS seed): `items.json`, `trace_<system>.jsonl`,
`tts.json` (the voice folder) and `wav/<clip key>.wav`. Systems are named on the command line, never guessed from the folder:
a text two systems share is one clip, so a system that was not spoken can still find some of its texts there.

**Manifest** (`judge.py`'s contract, its docstring): one row per clip, so a clip two systems share is scored once and joined back
to both.
- `clip_id`: the bench's clip key, `md5(pair|text)[:16]` (unique per clip; `judge.py` rejoins its output by it).
- `audio_path`: `<run>/wav/<key>.wav`. `language`: `hi` or `ta` from the pair.
- `text`: the text the voice was given (`eval.runner.audio.tts_text`: the baseline's completion unchanged, every other text
  stripped). The evaluator grounds its ASR and CTC features in it, so each system is judged against its own text, as Part 4
  judges a voice against its input. How right that text is belongs to the facts and names columns of the bench, not to Part 4.
- `reference_audio_path`: the pair's prompt wav of the run's voice (`tts.json` `voice.dir`/`<lang>.wav`), the speaker the clips
  clone.
- Rows sorted by language, then clip id: `judge.py` scores one language at a time.
- No `target_word` / `contrast`: there are no minimal pairs in a bench run, so `predicted_word` stays empty.

**Gold-text variant** (`--text gold`, `TEXT=gold`; written to `<run>/part4_gold/`, the default folder untouched). The `text` column
holds the reply's gold spoken text for every system, so the evaluator's text-grounded features (Whisper hypothesis vs text, MMS
CTC CER and NLL) share one reference across systems. Why: on R1 hand-written (30 Nov) the spoken-text scores ranked the systems
in reverse of the share of Roman-script words in the text each voice was given (hi-en: baseline 0.00, ours 0.32, rules 0.38,
oracle 0.53), and pronunciation tracked the CTC CER of that text (per-clip Spearman hi -0.58, ta -0.41). Against the gold text
a clip that says the wrong thing is scored down whatever script it was given in. Both variants are reported.

**Criterion.** None (measurement, no gate). Per system: mean of each criterion with the Appendix A CI over replies (seed 4, key
`part4_<criterion>/<system>`), per pair, and the paired difference ours - each other system on the replies both have (key
`part4_<criterion>/spans@e2e-<system>`). Across runs (bridge off vs on, another voice or seed, an ablation arm): the paired difference run - headline per system
(key `part4_<criterion>/<system>/<run>-<headline>`); an arm's own system the headline lacks (`spans_noplan@e2e`,
`spans@decode` on gold labels) against `spans@e2e` there (key `.../<run>-<headline>/spans@e2e`). The evaluator's validity limits are its own (`member_d/judge/MODEL_CARD.md`):
pronunciation is a text-grounded proxy, not phoneme level.

## Run

```
submit -v RUN=r1_hand eval/experiments/endterm_eval/part4.sh              # manifest, judge.py (conda env), report; one GPU
submit -v RUN=r3_hand_fb_off+r3_hand_noplan,SYSTEMS=traced,HEAD=r1_hand eval/experiments/endterm_eval/part4.sh   # arms vs headline
submit -v RUN=r1_hand,TEXT=gold eval/experiments/endterm_eval/part4.sh   # against the gold spoken text, in part4_gold/
python -m eval.experiments.endterm_eval.part4 manifest <run> [--systems spans@e2e+rules@e2e+baseline@e2e+oracle | traced] [--text gold]
python -m eval.experiments.endterm_eval.part4 report <headline run> [<run> ...] [--text gold]
```

Writes `<run>/part4/{manifest.csv, rows.csv, scores.csv, scores_explain.csv, REPORT.md}`; `work/` holds `judge.py`'s features
(delete it to rescore); `--text gold` writes the same files to `<run>/part4_gold/`. A run whose `scores.csv` exists there is not
rescored.
