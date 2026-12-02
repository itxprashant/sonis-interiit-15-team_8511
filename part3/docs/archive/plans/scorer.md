# Part 3 scorer (v4)

Settled in the grill, then revised: **no Bhojpuri**. Languages are English, Hindi, Tamil, plus mixed `hi-en` / `ta-en`. Code: `frontend_pipeline/eval/scorer/` (data: `frontend_pipeline/data/scorer_val/`).

## Decisions (frozen)

| Decision | Call |
|---|---|
| Ranking baseline | `sarvamai/sarvam-m` rev `01534a53c46f2788e392dbb3d994e0fa8f04d3fd`, Appendix C prompt, greedy, thinking **off**, no extra system message |
| Floor / ceiling (not ranking) | `identity` (raw text) and `oracle` (preferred rewrite). Use them to check the metric, not to pick an architecture |
| Human instrument | Official Part 3: write words heard + name yes/no + three binaries. Preference is optional diagnostic only |
| Val vs human | Atomic covering array (`split=val`) vs packed ≤40-word replies (`split=human`) |
| Languages | Val slices: `en`, `hi`, `ta`, `hi-en`, `ta-en`, reported **separately**. Packed human: `hi-en`, `ta-en`. No packed-English jury. **No Bhojpuri** |
| Gold | `gold_policy=native` (public-set gold) vs `appendix_b`. Never average them. Promote a Part 3 frontend only on `appendix_b` |
| Day-one layers | **L1** span F1 on every item (script LID → NeMo EN/HI + Kenpath TA ClassifyFst). **L2** on every item. **L3** on every waveform item: OmniVoice TTS, then **both** Whisper-large-v3 and IndicTranscribe-core. Store `whisper_match` and `indic_match` separately; `match_mean` is their average |
| TTS | `k2-fsa/OmniVoice`, clone from `frontend_pipeline/data/enroll/hi_enroll.wav` |
| Compute | Stages are separate jobs (`prepare` → `rewrite` → `tts` → `asr` → `score`) so AWS Batch / SageMaker / any GPU queue can run them. Sync `$SCORER_WORKDIR` |

This machine has no NVIDIA GPU and ~15 GB RAM. The 24B 4-bit baseline, OmniVoice, and the two ASR judges **will not load here**. The runners are the frozen path; run GPU stages on a CUDA box. L2 is verified here with `identity` and `oracle`.

## Datasets (public dominate, handwritten verifies)

Public written→spoken gold is the eval. `frontend_pipeline/data/scorer_val/ingest.py` loads **every** row of a quality-checked corpus. Mechanical filters only: empty written, empty spoken, unnormalizable gold. Do not drop yen/won floods, Proteno roman numerals, or other “ugly” rows inside a good dump — those are edge cases. Handwritten items in `frontend_pipeline/data/scorer_val/seed.py` are a thin **verify overlay** for phenomena the public sets do not label (homographs, PNR-as-digits, 911, apple fruit vs brand).

Reject a **corpus**, not a row:

| Corpus | Verdict | What we load |
|---|---|---|
| NeMo Hindi TN tests | Keep, all `written~spoken` class files | Full dir (`frontend_pipeline/data/scorer_val/raw/nemo_hi/`) |
| NeMo English TN tests | Keep; stands in for 403 Google TN | Full dir (`nemo_en/`). Skip `normalize_with_audio` / `punctuation_match_input` if they appear |
| Svara Hindi curriculum | Keep Hindi only | Every `language=hi` row. Skip Malayalam |
| Proteno Tamil | Keep, all 30350 token-aligned sentences | Span = tokens that differ. Empty spoken tokens (sil / dropped punct) are not gold |
| Proteno English | Keep | Same token alignment |
| Kenpath `hi`/`ta`/`en` | **Skip scoring** | `input\|\|\|category` only, no spoken gold. Fetched for inspection, not ingested |
| Kenpath `bho` | Skip | Out of scope |
| Google TN English | Skip | `en_with_types.tgz` HTTP 403 |
| shubham-Bgs Text-Normalization-Hindi | Skip | Systematically garbled (foreign currencies stuffed into farm talk) |

`SEED_VERSION=5`. After clone, `frontend_pipeline/data/scorer_val/val.jsonl` is the frozen baseline. `python -m frontend_pipeline.eval.scorer recreate` fetches dumps into gitignored `frontend_pipeline/data/scorer_val/raw/` and rebuilds it (200 seeded items per public source, `frontend_pipeline/data/scorer_val/sample.py`, `SAMPLE_SEED=4`), stratified by NeMo class / Svara difficulty / majority span class. Handwritten verify items are always kept. `recreate --full` also writes `val_full.jsonl` (gitignored).

Sarvam-M rewrite and `jobs prepare` use the sample (~1k public + 22 handwritten val). L2 identity/oracle on `--full` is optional. L3 (`jobs tts`) still defaults to the handwritten overlay; pass `--include-public` to synth sampled public wavs.

## What an item is

```
id, split, slice, gold_policy, source, phenomena[],
raw, preferred_rewrite,
spans[{ span_id, surface, char_start, char_end, class, lang, keep_source,
        accepted_readings[], forbidden_readings[], name_ref_wav? }]
```

`preferred_rewrite` is the oracle string. Coverage is invalid if oracle L2 span-match is not 1.0 on `appendix_b`.

## Covering array (phenomena)

Every id in `frontend_pipeline/data/scorer_val/seed.py` `PHENOMENA`. Human packs must cover `HUMAN_REQUIRED`.

| id | Why it exists |
|---|---|
| `money.crore_decimal` | `₹2.5 cr` / `Rs 2.5 cr` → dhai / two point five crore, not million |
| `money.trap_million` | same amount; million is unrecoverable (Appendix B) |
| `money.lakh` | Indian grouping / लाख |
| `money.dhai` | ढाई / irandarai |
| `money.tamil_kodi` | kodi / latcham |
| `time.colon` | `4:30` not “four colon thirty” |
| `time.saade` | साढ़े चार / நாலாரை |
| `date.slash_monthday` | `1/4` as a date |
| `date.slash_fraction` | `1/4` as a fraction (EngConf) |
| `id.pnr_digits` | `1995` after PNR is digits, not a year |
| `id.upi` | `@` → at / at the rate; every character |
| `id.phone_double` | 99 → double nine or nine nine |
| `cardinal.911` | nine one one vs nine hundred eleven |
| `cardinal.year` | 1947 as a year |
| `keep.apple_brand` | Apple → एप्पल, never सेब |
| `keep.apple_fruit` | fruit apple may translate |
| `keep.paytm` | brand keep-source |
| `hom.the_the` | `the` → थे |
| `hom.meeting_ta` | `meeting-ல` |
| `letters.std` | letter names |
| `person.aishwarya` | name; L4 waits on a clip |
| `plain.copy` | copy baseline must not look perfect on this set |

## Harness

Local L2 (this box):

```
python -m frontend_pipeline.eval.scorer check-coverage          # uses frozen val.jsonl
python -m frontend_pipeline.eval.scorer run --system identity --split val
python -m frontend_pipeline.eval.scorer run --system oracle --split val
python -m frontend_pipeline.eval.scorer recreate                # optional: refetch dumps and rebuild val.jsonl
python -m frontend_pipeline.eval.scorer run --system sarvam_m --split val   # CUDA, 4-bit
python -m frontend_pipeline.eval.scorer human-sheet
python -m frontend_pipeline.eval.scorer report --run outputs/frontend_pipeline/scorer/oracle/val
```

GPU job graph (AWS Batch, SageMaker, RunPod, or a shared volume):

```
export SCORER_WORKDIR=/mnt/work
export HF_TOKEN=...                         # gated indic-transcribe-core
python -m frontend_pipeline.eval.scorer.jobs prepare
python -m frontend_pipeline.eval.scorer.jobs rewrite --system sarvam_m --split val
python -m frontend_pipeline.eval.scorer.jobs tts --system sarvam_m --split val --skip-existing
python -m frontend_pipeline.eval.scorer.jobs asr --system sarvam_m --split val --judges whisper,indic
python -m frontend_pipeline.eval.scorer.jobs score --system sarvam_m --split val
```

`frontend_pipeline/eval/scorer/jobs/pipeline.yaml` lists the stages. `frontend_pipeline/eval/scorer/jobs/s3_roundtrip.sh` is the AWS pattern: `aws s3 sync` in, one stage, sync out. `frontend_pipeline/eval/scorer/jobs/Dockerfile` is the CUDA image. Do not put boto3 in the scorer; the queue owns storage.

Each run directory:

```
$SCORER_WORKDIR/<system>/<split>/
  freeze.txt
  predictions.jsonl     # {id, text, wav?}
  wav/*.wav             # after tts
  asr.jsonl             # {id, judge, text, lang}  judge in {whisper, indic}
  l2.jsonl
  l3.jsonl              # whisper_match, indic_match, match_mean
  report.json           # {l2, l3}
```

**L2.** After NFC / case / punct-strip / space-collapse: a span matches if any accepted reading is a contiguous substring of the rewrite. Kill flags: `scale_change` (crore→million), `keep_source_error` (forbidden reading present), ID digit-sequence mismatch.

**L3.** Same match on each ASR transcript of the OmniVoice wav. Always run both judges. `match_mean = (whisper_match + indic_match) / 2` when both exist; if one is missing, the mean is that one judge. Report the three columns; never hide a judge behind the average. Pass `lang` into IndicTranscribe-core (`hi` / `ta` / `en`); do not rely on LID. Whisper-large-v3 gets `english` / `hindi` / `tamil`. Indic output is native script, so accepted readings already include Devanagari/Tamil forms.

**L6.** `human-sheet` writes a CSV with official columns. Listeners never see system ids. Score with the Part 3 formulae (share of spans; 3-question AND).

## Sarvam-M (Appendix C)

- Model `sarvamai/sarvam-m`, revision above, ≥4-bit
- Chat template unchanged; messages = one `user` turn; `enable_thinking=False`
- `do_sample=False`, `num_beams=1`, `max_new_tokens=1024`, no repetition penalty
- Strip special tokens; if `</think>` appears, keep only the suffix (thinking should be off)
- Feed **only** the new text to OmniVoice, unchanged

## What v4 does not do

L4 GOP/ABX, L5 switch-SIM, Google TN (403), Kenpath *dataset* scoring (no spoken gold — the Kenpath *tagger* is the Tamil L1 baseline), MOS/CMOS ranking. No Bhojpuri slice. L3 on the full public set is optional (`--include-public`), not the default. L1/L2/L3 baseline contract: `baseline.md`.

## Done when

1. `python -m frontend_pipeline.eval.scorer fetch && python -m frontend_pipeline.eval.scorer check-coverage` exits 0. Baseline val is 200 seeded items × 5 public sources plus the handwritten overlay.
2. `run --system identity` and `run --system oracle` write per-slice reports; oracle match is 1.0 on **native and appendix_b**; identity is not.
3. `run --system sarvam_m` loads the frozen revision on CUDA and writes predictions (not on this CPU box).
4. Packed human JSONL exists for hi-en and ta-en; `human-sheet` emits the official CSV.
5. GPU box: `jobs tts` (handwritten default) + `jobs asr --judges whisper,indic` + `jobs score` writes separate whisper/indic/mean columns.
