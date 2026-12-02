# Part 3 results: where `results_part3.csv` and Table 5 come from

One run, one scorer, one generator. `docs/midterm/results_part3.csv` and Table 5 (`sections/tab-p3.tex`, the whole table
environment, caption included) are written together by `eval/runner/results_csv.py`. The table is computed **from the CSV
file itself**, so the two cannot disagree. Do not edit either by hand: rerun the command below.

## The run

- **Bench run `v7_rules`**, the cluster job 173041 (11 Nov 2026, standard queue, 1 A100). Copy on the cluster:
  `workdir/member_a/holy_out/v7_rules/`. Local copy: `outputs/holy_v7_rules/`.
- It is Member B's `v7` run (`workdir/member_b/holy/holy_out/v7`, 10 Nov) plus the `rules@e2e` control. TTS, ASR and score were
  rerun inside the job for every system.
- **Test split:** `eval/data/clean`, 519 replies (269 hi-en, 250 ta-en), 865 facts, 261 names.
- **Baseline:** sarvam-m at the PS revision, run with the fixed (fast) tokenizer and PS Appendix C settings.
  - Its outputs (`trace_baseline@e2e.jsonl`, md5 `3a3c70a2…`) are byte-identical in v7, v8 and v7_rules.
  - The notes Sarvam-M appends are kept. Only the leading "Here is…" line and wrapping quotes are stripped.
- **Ours:** tagger + regex readers + IndicXlit with a second MuRIL as the 8-best picker (`regex@e2e`).
- **Controls:** `rules@e2e` (no trained tagger), `regex@decode` (gold tags), `oracle` (gold spoken text through the same TTS
  and ASR).
- **Voice and ASR:** zero-shot OmniVoice cloning one FLEURS clip per pair. Heard scores use the Indic-Transcribe core
  transcript.
- **Cross-check:** Member B's `v8` (11 Nov) uses the LoRA-adapter picker. Rescored with the same scorer, its heard reply score
  is 91.0 (CI 88.9–92.9), against 91.2 here. That is the Step 3 sentence in the report.
- **Not used:**
  - `v6` (11 Nov): its LLM cache came from the broken-tokenizer server.
  - The first `results_part3.csv` of 11 Nov: it did not match the rows job 173041 wrote (LOGBOOK, 12 Nov).

## The scorer (state of 12 Nov, commit `458c549`)

`eval/scoring/text.py` + `eval/runner/score.py`, default settings. The table below records the 12 Nov audit of Member B's
`fd45162` ("written-answer rule"). The last column is the heard reply score on this run with that rule switched off.

| Rule | PS basis | Kept? | Effect when off |
|---|---|---|---|
| English words in Devanagari / Tamil letters equal the English word (sound-alike tables, some spellings read off v5 and baseline outputs) | "Script, spelling … do not matter" | yes | mostly Sarvam-M: its written facts were 30.5 % under the old scorer, 62.0 % with this rule |
| Digit words in either language inside PHONE / ID / EMAIL; groups of two (thirty six = 3 6); double / triple | App. B IDs | yes | — |
| Day as ordinal or cardinal; currency word before or after | App. B dates, amounts | yes | — |
| Tamil B/P, D/T one letter; Tamil case endings on digit words; ABC = A B C | script, spacing | yes | — |
| Spoken "dash" / "hyphen" ignored inside IDs (both sides) | "every character must be read" cuts both ways | yes | ours 0, Sarvam-M −0.2 written |
| Email name compared by consonant sound | name "can be said as that word", any script | yes | ours −0.5, Sarvam-M −0.6 heard (the ASR writes emails in native script) |
| Forbidden readings checked only in the first paragraph when the reply said the fact right | the listener writes what they heard for the fact | yes | ours 0, Sarvam-M −0.4 written |
| Heard: numbers-only fallback only when the text was right | stricter | yes | — |

**`PS_RULES`** is on by default since 12 Nov. These are general rules from `CONVENTIONS`:
- UPI handle letters and words ("ok s b i" = "o k s b i", "bank" said as a word).
- "a m" = "am".
- In a RANGE, the connector and clock word in either language, and units across languages (a reading may "mix them the way a
  speaker does").

The rupee word and the month order inside a range stay part of the fact.

On this run, ours goes from 86.2 to 91.2 and Sarvam-M from 65.6 to 67.6.
- Most of ours' gain is ranges our renderer reads in mixed language ("three P M से five P M तक"), or with the currency word
  after each end. Appendix B accepts both, but the answer lists did not have them.
- The rules were written while reading our renderer's misses. Their direction favours us, but they are general, not
  item-specific.

**Not in the default** (`REVIEWED=1` only, an upper bound, not reported):
- `CONVENTIONS` beyond the above: the rupee word dropped inside a range, month names as a bag.
- The 73 item-specific readings of `eval/experiments/scorer_audit/extra_readings.json`, written from **test** misses.

Heard reply with all of it: ours 94.4, Sarvam-M 72.1.

**Known contamination (not fixed):** the regex parsers were fixed on 7 Nov using misses from the `test` split (LOGBOOK
2026-11-07, `48b6683`: test facts 82.2 → 85.3 under gold tags). This lifts ours and every control that shares the parsers,
not Sarvam-M.

## Regenerate

```
D=outputs/holy_v7_rules   # or a copy; score writes into the folder
cp -r $D /tmp/run   # outputs/holy_v7_rules holds the pre-PS_RULES scores: rescore before generating
AUDIO='wfst@e2e+regex@e2e+baseline@e2e+oracle+rules@e2e+regex@decode' OUT_DIR=/tmp/run python -m eval.runner.bench score
python -m eval.runner.results_csv docs/midterm/results_part3.csv /tmp/run --tex docs/midterm/sections/tab-p3.tex \
    --tex-detail docs/midterm/sections/tab-p3-detail.tex --tex-classes docs/midterm/sections/tab-p3-classes.tex
```

Without `rules@e2e` and `regex@decode` in `AUDIO`, the controls get no heard rows.

## CSV format (mid-term guidelines 1.2): 8 rows since 12 Nov night (hi-en, ta-en; baseline, current; two measures). `all` and `control_*` rows removed from the submitted file; the controls stay in Table 5

- **Columns:** `track,part,language,system,measure,value,n_items`.
- **`language`:** `hi-en`, `ta-en`, and `all` (both pairs pooled, mean over all 519 replies). The guidelines list only the
  two pairs for Part 3; `all` was added on request.
- **Values:** fractions 0–1.
- **Measure:** only what the PS scores, `facts_and_names`: the heard reply score. Per reply, the share of its facts and names
  right in the ASR transcript of the TTS audio, then averaged over replies.
- **Systems:** `baseline`, `current`, then the controls `control_rules_only`, `control_gold_tags`, `control_gold_text`.
- **`mixed_language_reading`** (6 more rows, after the main facts rows) comes from listeners, not from this run's ASR: an in-house
  blind test on 25 + 25 `test` replies of this run, picked for genuine language switching. Written by
  `python -m eval.experiments.mixed_reading_midterm.finalize`, together with the last block of Table 5 (lines ending `% mlr`).
  Rerun it whenever listener files arrive or after regenerating Table 5. The numbers are in `scored.json`, and the method is in that README.
- **No CI rows:** the format has no interval column, and our bootstrap (`numpy`, seed 4) is not the PS Appendix A
  procedure. Table 5's caption has the CIs, which the generator computes from the same rows.
- **Table 6** (`tab-p3-detail.tex`): text facts, heard facts, heard names and the reply score, both pairs pooled, computed
  from the run's rows (not in the CSV, which carries only the PS measure).
- **Table 7** (`tab-p3-classes.tex`): per class, tag accuracy, text and heard for ours and Sarvam-M, from the run's rows.
- **Table 5:** every cell is a CSV value ("Both" = the `all` row), rounded half-up to one decimal.
- The report's prose numbers (facts wrong in text, error categories, slices) are from the same scored run's
  `rows/spans.csv`.

## Hand-written set (Risks line in the report)

Run `v10_hw`: `SET=handwritten SPLIT=all`, the cluster job 174580 (smoke 174555), on the 100 replies after the 12 Nov revision (native
Tamil review, LLM review with user overrides; `eval/data/handwritten/`). Seeded from `v9_hw` caches. Local copy `outputs/holy_v10_hw/`.
Heard reply score (`reply_core_native`, PS_RULES scorer):

| System | Hi–En | Ta–En | Both (95 % CI) |
|---|---|---|---|
| Sarvam-M | 70.8 | 53.7 | 62.3 (56.4–67.8) |
| Ours | 82.8 | 82.4 | 82.6 (78.1–86.7) |
| Rules only | 80.2 | 73.0 | 76.6 (71.8–81.2) |
| Gold tags | 83.1 | 86.9 | 85.0 (80.5–89.1) |
| Gold text | 92.2 | 91.8 | 92.0 (88.7–95.0) |

Ours minus rules only, paired over replies: 6.0 points (95 % CI 2.0–10.6), against 1.8 on the test split. Ours is 2.4 below gold
tags. Before the revision (`v9_hw`, superseded) ours was 87.7, Sarvam-M 62.1, rules only 78.6: the rewritten Hindi replies are
harder for ours (89.9 -> 82.8) and about the same for Sarvam-M.
