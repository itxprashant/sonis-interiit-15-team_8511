# Baselines

Contract for the three development layers. Official ranking is still the
Part 3 human protocol (`plans/scorer.md`). These numbers are the floor we
beat before we keep an architecture.

Native gold and appendix_b gold are never averaged. Promote a frontend only
on appendix_b. Identity / oracle are metric checks, not ranking systems.

---

## L1 — span tagging

**Question.** Does the tagger find the semiotic spans (class, lang,
keep_source)?

**Metric.** Character IoU ≥ 0.5, greedy one-to-one. Primary score is
**semiotic class F1** (PLAIN dropped on gold and on predictions), Zhang’s
semiotic-class split. Also log detection F1, lang F1, keep_source F1 per
`slice|gold_policy`.

**System.** Sentence LID, then one WFST `ClassifyFst` per language:

| Lang | Tagger | Why this one |
|---|---|---|
| LID | Unicode script majority (Tamil block → `ta`, Devanagari → `hi`, else `en`) | No extra model. Mixed `meeting-ல` takes Tamil; Latin-only agent text takes English. |
| `en` | NVIDIA [NeMo-text-processing](https://github.com/NVIDIA/NeMo-text-processing) `ClassifyFst` `lang=en` | The English grammar behind our NeMo EN gold. |
| `hi` | NeMo-text-processing `ClassifyFst` `lang=hi` | Same for Hindi. In-domain on `nemo_hi` rows — treat that slice as a sanity check, not a win. |
| `ta` | Kenpath [indic-text-normalization](https://github.com/Kenpath/indic-text-normalization) `ClassifyFst` `lang=ta` | NeMo has no Tamil TN grammar. Kenpath is the NeMo-architecture Indic fork that does. |

Kenpath the *dataset* is still skipped for L2 (no spoken gold). Kenpath the
*tagger* is the Tamil L1 baseline.

Needs pynini / OpenFST (`pip install -e ".[l1]"`). If those imports fail the
runner falls back to language-specific regex covering patterns and writes
`backend=regex` in `freeze.txt`. Regex is not a ranking baseline.

```
python -m scorer run-l1 --split val
python -m scorer.jobs l1 --split val
```

Writes `outputs/scorer/wfst/val/{tags.jsonl,report.json,freeze.txt}`.

### Scores

Frozen val, 1,022 items, seed 5. Semiotic spans only (PLAIN dropped). Backend
`wfst`. Scored 2026-10-25 15:39 UTC on CPU. 66 Latin-script Hindi rows routed
to the English tagger (script LID), which is why `hi|native` lang F1 is low.

| slice \| gold | n_gold | n_pred | det F1 | class F1 | lang F1 | keep F1 |
|---|---:|---:|---:|---:|---:|---:|
| all | 908 | 1055 | 0.592 | **0.496** | 0.550 | 0.592 |
| en \| native | 419 | 355 | 0.594 | 0.393 | 0.594 | 0.594 |
| hi \| native | 160 | 433 | 0.344 | 0.307 | 0.206 | 0.344 |
| ta \| native | 309 | 257 | 0.848 | **0.848** | 0.848 | 0.848 |
| hi-en \| appendix_b | 14 | 7 | 0.571 | 0.190 | 0.571 | 0.571 |
| ta-en \| appendix_b | 2 | 1 | 0.667 | 0.667 | 0.667 | 0.667 |
| hi \| appendix_b | 3 | 1 | 0.500 | 0.000 | 0.500 | 0.500 |
| ta \| appendix_b | 1 | 1 | 1.000 | 1.000 | 1.000 | 1.000 |

Primary ranking number is class F1. Tamil Kenpath is in-domain on Proteno-style
digits and looks strong; English/Hindi NeMo over-splits and confuses MONEY with
CARDINAL/DECIMAL. Run: `outputs/scorer/wfst/val/report.json` (gitignored).

---

## L2 — verbalise (text match)

**Question.** After the rewrite, is an accepted reading a contiguous
substring of the normalised hypothesis?

**Metric.** NFC / Latin-lower / punct-strip / space-collapse, then substring.
Kill flags (`scale_change`, `keep_source_error`, digit-sequence) live in
`unrecoverable` and are **not** folded into match.

**System (ranking).** `sarvamai/sarvam-m` rev
`01534a53c46f2788e392dbb3d994e0fa8f04d3fd`, Appendix C prompt, greedy,
thinking off, `max_new_tokens=1024`. Floor `identity`, ceiling `oracle`.

```
python -m scorer run --system sarvam_m --split val   # CUDA
python -m scorer.jobs rewrite --system sarvam_m --split val
python -m scorer.jobs score --system sarvam_m --split val
```

### Scores

Frozen val, 1,022 items / 1,443 spans, seed 5. Scored 2026-10-24 20:23 UTC
on `g6e.xlarge` (`(instance redacted)`).

| slice \| gold | n_spans | sarvam-m | identity | Δ vs identity |
|---|---:|---:|---:|---:|
| en \| native | 616 | 7.8% (48/616) | 14.4% (89/616) | −6.7 pp |
| hi \| native | 400 | 35.8% (143/400) | 3.5% (14/400) | +32.3 pp |
| ta \| native | 406 | 37.4% (152/406) | 1.0% (4/406) | +36.5 pp |
| hi-en \| appendix_b | 15 | 40.0% (6/15) | 46.7% (7/15) | −6.7 pp |
| ta-en \| appendix_b | 2 | 50.0% (1/2) | 50.0% (1/2) | 0.0 pp |
| native all | 1,422 | 24.1% (343/1,422) | 7.5% (107/1,422) | +16.6 pp |

English is worse than copying: 238/404 English items came back
Devanagari-only (those 373 spans match 0%). Hindi/Tamil are the actual TN
lift. Unrecoverable = 5 digit-sequence PHONE/DIGIT rows, no crore→million.

Per-span dump (gitignored): `outputs/scorer/sarvam_m/val/spans.csv`.

---

## L3 — facts-auto (ASR of the waveform)

**Question.** After OmniVoice speaks the rewrite, do Whisper and
IndicTranscribe-core hear an accepted reading?

**Metric.** Same L2 substring match on each transcript.
`whisper_match`, `indic_match`, `match_mean = (w+i)/2`. Report all three;
never hide a judge behind the mean. Lang is passed in (`hi`/`ta`/`en`), not
guessed.

**System.**

| Stage | Model |
|---|---|
| TTS | `k2-fsa/OmniVoice`, clone `data/enroll/hi_enroll.wav` |
| Judge A | `openai/whisper-large-v3` |
| Judge B | `bodhan-ai/indic-transcribe-core` |
| Input text | sarvam-m L2 rewrite, unchanged |

Default TTS set is the **handwritten overlay** (~22 val items). Public wavs
need `--include-public`.

```
python -m scorer.jobs tts --system sarvam_m --split val --skip-existing
python -m scorer.jobs asr --system sarvam_m --split val --judges whisper,indic
python -m scorer.jobs score --system sarvam_m --split val
```

### Scores

| slice \| gold | n_spans | whisper | indic | mean |
|---|---:|---:|---:|---:|
| hi-en \| appendix_b | | | | |
| ta-en \| appendix_b | | | | |
| en \| native (handwritten) | | | | |
| hi \| native (handwritten) | | | | |
| ta \| native (handwritten) | | | | |

_pending GPU TTS+ASR._ Run date:
