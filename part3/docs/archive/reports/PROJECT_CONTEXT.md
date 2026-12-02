# PROJECT_CONTEXT: everything done so far (Rime, Track 1 Part 3 "Say it right")

Written 2026-11-04. Covers 2026-10-19 → 2026-11-04: what we built, what worked, what failed, and what is running now.
`HANDOFF.md` (2026-11-02) still holds the infra details, folder maps and hard rules. This file is newer and adds
everything from 11-02 onwards, plus the failure history in one place.

Sources: the compaction summaries of all past sessions, `HANDOFF.md`, `p3_handoff/00_READ_ME_FIRST.md` (pre-10-20
history), `rime-evalv2/frontend_pipeline/eval/eval_v2/results_v1/` (latest results). Raw transcripts: `_claude/transcripts/`
and `~/.claude/projects/-Users-member_b-Desktop-interiit/*.jsonl`.

---

## 1. The task, in one paragraph
Voice agents must read messy LLM text aloud: Hinglish (Latin and some Devanagari), Tamil–English, and romanised Tamil
(Tanglish). They must get facts right (amounts, dates, times, IDs, phones, UPI) and names. We build a **learned text
frontend** that sits in front of the TTS. We have to beat **sarvam-m 24B** run with the Appendix C prompt (≥4-bit,
greedy, thinking off). Listeners score: 3 × facts-and-names + 2 × mixed-language naturalness. Appendix B lists the
accepted readings. The only valid problem statement is `p3_handoff/01_problem_statement/PS_2026_clarified.txt`.
Training-data LLMs must be open, with checkpoint, prompt and settings frozen (the old 24B cap is gone).

## 2. Current pipeline (what "ours" is today)
```
raw text → MuRIL V2 tagger (14 types + spoken lang hi/en/ta per word, CRF)
         → lookup tables + short forms (server Claude's normaliser)
         → transliteration: IndicXlit top-8 → MuRIL masked-LM rerank
         → rule renderer (Appendix B readings) → TTS (OmniVoice)
```
- **Tag set:** PLAIN, NAME, ABBREVIATION, LETTERS, MONEY, MEASURE, DATETIME, RANGE, CARDINAL, ORDINAL, FRACTION, PHONE,
  EMAIL, ID. Every word also gets a spoken language.
- **Tagger weights (GPU cluster):** `member_b/rime-train/out/models/v1/models/V2_s1234/`.
- **Frontend code:** branch `member_b/synth-v4` (the other Claude's work; commit 768de32 "Frontend end to end").
- **Eval code:** branch `member_b/eval-v2`, merged into synth-v4.

---

## 3. Timeline of what we did

| Date | What | Outcome |
|---|---|---|
| 10-19 | First full system on Kaggle T4: MuRIL tagger (31 labels, synthetic data), a 6.4M char-level transliterator, renderer, DhVaani-0.5 TTS, Whisper ASR | Worked. Audio reply score 88.2 vs lookup-table baseline 74.6 |
| 10-20 | sarvam-m baseline on SageMaker (4-bit, Appendix C, DhVaani + Whisper, 120 replies) | Worked after fixes. See §4.1 |
| 10-21/22 | Renderer v2 (Appendix B IDs, Tamil times, lakh/crore, million). DeepSeek workers did the edits; I audited them | Worked. 164 render tests pass |
| 10-22/23 | LLM tagger bake-off on SageMaker (vLLM, 425-item gold set, 10-token windows, logprob confidence) | **Gemma 4 31B wins.** See §4.2 |
| 10-24 | Audio bench: OmniVoice TTS + Whisper + Indic-Transcribe, 500 replies | Ours beats sarvam, mostly in Tamil. See §4.1 |
| 10-25 | Backbone bake-off on Kaggle (MuRIL, mmBERT, Laya, Laya-large) | MuRIL kept |
| 10-30 | Tagger design agreed: chunker → tagger → reconcile → renderer + xlit → self-check | Saved in memory `final-tagger-design.md` |
| 10-31 | Frontend merged into `ORG/rime` (PR #3); bench_tag (PR #2) | Done |
| 11-01 | Adopted the teammate's 14-type tag set. Prompt v3 a → b → c for Gemma | v3c: tag acc 98.47, span F1 93.21 |
| 11-01 | A100 head ablation V1–V6 on synthetic data | V1 (softmax) best, V2 (CRF) tied |
| 11-01/02 | Gemma 31B tagged real data on the cluster (6 × 1-A100 FP8 jobs) → `gemma_v1`, 411,498 rows | Done |
| 11-02 | Trained V1 and V2 on 386k real rows (the cluster A100) | **V2 chosen.** See §4.3 |
| 11-02 | MuRIL rerank of IndicXlit on Kaggle T4 (Dakshina) | +13 points. See §4.4 |
| 11-02 | Deep error analysis of V2 | See §4.3 |
| 11-02 | DeepSeek (free, opencode) on the synthetic-template framework | Worked for 7 cells; the rerun hung. See §5 |
| 11-02 | Training scripts pushed to `member_b/tagger-train` (e96c17a, no PR) | Done |
| 11-02 | Moved the project to the team server: HANDOFF.md, `_claude/` bundle, sync.sh, the cluster relay rule | Done |
| 11-03 | Gemma serving job 149440 for data generation; Muse Glimmer FP8 attempted | Both paused. See §5 |
| 11-03 | Built eval v2: 1,088 replies + a 64-line lookup-table slice | Done, pushed to `member_b/eval-v2` |
| 11-03 | Eval v2 run on the cluster, job 149541 (ours vs WFST, text and TTS → ASR) | Ours and WFST scored. Gemma, sarvam and Whisper failed. See §4.5 |
| 11-03 | Follow-up job 149544 (Gemma + sarvam rerun) | **Cancelled by the user; on hold until he says so** |
| 11-03 | Analysis of what gets lost in TTS → ASR | Mostly times in ta-en. See §4.6 |
| 11-03 | Results pushed: `member_b/eval-v2` f6ab1bb, `frontend_pipeline/eval/eval_v2/results_v1/` | Done |

---

## 4. Results that worked (every number labelled with its setup)

The setups differ (eval set, TTS, ASR, scorer version), so **only compare numbers inside one table.**

**Reply score**, used in all the audio and text tables: the share of a reply's facts and names said correctly, averaged
over replies (0–100). "Heard" means it was scored on the ASR transcript of the TTS audio. CI is a 95% bootstrap interval.

### 4.1 Early audio benchmarks (old system, superseded by eval v2)

| Date | Setup | Raw text | sarvam-m | Ours | Oracle (gold text) |
|---|---|---|---|---|---|
| 10-19 | Kaggle, synthetic eval, DhVaani + Whisper | — | — | 88.2 (lookup-table baseline 74.6) | — |
| 10-20 | SageMaker, 120 replies, DhVaani + Whisper | 13.6 | 84.6 | 88.2 | 86.7 |
| 10-24 | 500 replies, OmniVoice + Indic-Transcribe flex, v2 scorer | — | 87.4 | 91.5 | 90.5 |
| 10-24 | Same set, text level | — | 86.1 | 98.1 | 99.9 |

- sarvam ties us on Hindi (90.6 vs 91.2) and loses on Tamil (82.2 vs 92.0). 67% of sarvam's Tamil replies contain
  Devanagari.
- Facts lost by both ASRs (3.1%) follow patterns: numbers next to numbers, English clock times, a lone English number in
  Tamil, ordinal dates, fraction words. Times read with `बजे` were never lost.

### 4.2 LLM tagger bake-off (425-item gold set: 235 synthetic, 190 real double-annotated)

| Model | Word acc | Fact F1 | Name F1 | Speed | Verdict |
|---|---|---|---|---|---|
| **Gemma 4 31B (FP8)** | 97.6 | 96.4 | 93.8 | 56 reply tok/s | **Chosen labeller** |
| Gemma 4 12B | 95.5 | 91.7 (after rule repair) | 91.6 | 247 tok/s | Fast but worse |
| Qwen3.8-27B | worse | | | | Dropped the last token in 17% of windows |
| gpt-oss-20b | 83.8 | | | 297 tok/s | Regressed; Tamil mislabelled as Hindi |
| sarvam-m, Mistral-3.2, Qwen3-14B | | | | | sarvam weakest; Mistral would not load in vLLM |

Then prompt v3 (14 types, Gemma 31B, whole reply per request, scored on the 425 gold):

| Prompt | Tag acc | Span F1 | Fact lang | Exact reply |
|---|---|---|---|---|
| teammate's prompt | 96.07 | 85.52 | 66.62 | 32.5% |
| v3a | 97.75 | 91.08 | 77.15 | 47.1% |
| v3b | 97.96 | 91.23 | 80.27 | 49.6% |
| **v3c (frozen, sha1 `7547a3a8ac`)** | **98.47** | **93.21** | 80.62 | 52.0% |

Audio test: Gemma's number-reading language was heard right 94.5% of the time vs the rule's 90.4%, so we use Gemma's
language labels.

### 4.3 MuRIL taggers trained on Gemma labels (scored against Gemma's labels, not human gold)

Data `gemma_v1`: train 386,074 / dev 7,638 / test_in 7,039 / test_b 5,915 (SETU + CivicDex) / test_c 4,832 (COMI LID).
3.4% of training words were masked because Gemma was unsure (p < 0.99). We masked them instead of re-tagging (the user's
choice).

| Metric | V1 (softmax) | **V2 (CRF, chosen)** |
|---|---|---|
| Fact span F1, test_in | 89.4 | **90.1** |
| Fact span F1, test_c | 91.2 | **92.3** |
| Fact span F1, test_b | 98.3 | 98.2 |
| Name F1, test_in / test_c | 79.3 / 85.7 | **80.6 / 89.2** |
| Word language accuracy | 98.8 | 98.8 |
| Latency | 8.9 ms/reply | 13.2 ms/reply |

**Fact span F1:** the balance of precision and recall on fact spans, where the span boundaries and the type must both
match exactly.

V2 per type (test_in, F1):
- PHONE 97.9, EMAIL 94.4, ABBREVIATION 93.2, DATETIME 93.0, LETTERS 91.5, MONEY 91.3
- MEASURE 88.6, CARDINAL 88.0, ID 87.9, RANGE 86.0, ORDINAL 83.8, NAME 80.6
- **FRACTION 0** (only 60 training tokens)

Diagnosis:
- **Undertraining is small.** More epochs would add about +0.5 to 1.
- **Where errors come from:**
  - 27% are rare words (ID 54%, NAME 36%).
  - 63% are a known word in a new context.
- **The answer key is often wrong.** In a hand check of 120 errors, Gemma was right 45% of the time and V2 37%; 18% were
  unclear. So the realistic ceiling against Gemma is about 94–95.
- **By source:**
  - Noisy sources are weak: Tanglish 86, PHINC 83, Sangraha 88.
  - Clean sources are strong: SETU 98, CuCom agent 94.
- **User decision:** matching Gemma 1:1 is good enough. Don't chase Gemma's own errors.

### 4.4 Transliteration (Dakshina test, realistic context)

| | IndicXlit top-1 | + MuRIL rerank of top-8 | Ceiling (gold in top-8) |
|---|---|---|---|
| hi | 63.9 | **77.4** | 85.8 |
| ta | 68.2 | **80.5** | 86.2 |

- Most "wrong" outputs are spelling variants.
- **Tanglish → Tamil script, word exact:** Gemma 31B 76.9% vs IndicXlit 66.6%.

### 4.5 Eval v2, run v1 (latest and authoritative; the cluster job 149541, 2026-11-03)

**Set:** 1,088 replies.
- Generated half (500): the handwritten agent replies (310 hi-en, 190 ta-en).
- Real half (588): held-out `gemma_v1` rows, never seen in training. Hand-labelled by 10 Sonnet labellers and checked
  in code.
- Labeller agreement on 60 double-labelled rows: fact F1 93.9, name F1 94.4.
- A separate 64-line lookup-table slice.

**Pipeline:** TTS is OmniVoice voice-cloned from FLEURS (2,761 clips, 0 failed, RTF 0.062). The ASR is
Indic-Transcribe flex in mixed-script mode, the one that hears the gold text best.

| | Ours | WFST (teammate) | Gold text |
|---|---|---|---|
| Text, all 1,088 | **95.8** (94.7–96.8) | 94.3 (93.2–95.4) | 99.4 |
| Text, generated 500 | **97.4** | 94.6 | 100.0 |
| Text, real 588 | 94.0 | 93.9 | 98.6 |
| Heard, all 1,088 | **88.6** (87.0–90.2) | 87.6 (85.9–89.2) | 90.8 |
| Heard, generated ta-en | **87.8** | 81.0 | 91.8 |
| Heard, real ta-en | 78.3 | 79.4 | 83.5 |
| Lookup-table slice (text) | **91.1** | 45.6 | — |
| Latency, ms per reply | **38.5** | 64.6 | — |

- **Paired, ours − WFST on the same replies:**
  - Text: +1.5 (CI +0.4 to +2.5), wins/losses/ties 61/28/869. **Significant.**
  - Heard: +1.0 (CI −0.1 to +2.1), 65/43/850. **Not significant.**
- **Superseded preview numbers (do not quote):**
  - Text 95.2 vs 93.9: the laptop lacked `indic_transliteration`, so names were undercounted.
  - "Heard +1.4, significant": that came from a partial flex run.
- **Not run:**
  - Gemma 31B and sarvam-m (§5.4).
  - Whisper (§5.4).
- **Files:**
  - Repo: `rime-evalv2/frontend_pipeline/eval/eval_v2/results_v1/` (README, REPORT, generations, asr, rows, logs).
  - Audio on the cluster: `workdir/member_b/rime-eval/outputs/eval_v2/v1/wav/`.

### 4.6 What gets lost between our text and the ASR (ours, flex mixed)

Counts only facts our text had right.

| Type | Lost |
|---|---|
| time | 23% |
| amount | 19% |
| upi/email | 14% (too few to trust) |
| date | 9% |
| num | 6% |
| pct | 4% |
| id | 3% |

- **hi-en times are fine:** heard 55 of 57 times wherever the gold text's time was heard.
- **ta-en times are a renderer problem.** In 15 cases the gold was heard and ours was not:
  - We read times in Tamil words (`மாலை நான்கு மணிக்கு`) where the gold uses English (`four P M`). The ASR drops AM/PM.
  - ta-en dates in Tamil (`டிசம்பர் பன்னிரண்டு`) get heard as a time ("12:00").
  - **Bug:** `12/11` is read as "twelve eleven" (two bare numbers).
- **Amounts and Hindi सवा/पौने fractions:** the ASR mis-writes the numbers. The gold text loses about as many (amounts
  16%, dates 6%), so this part is ASR error.
- **Suggested fixes** (not requested yet; they belong in the other Claude's renderer):
  - English clock times in ta-en ("four P M", "seven oh five P M").
  - English ordinal dates in ta-en ("twelfth December").
  - Fix `dd/mm` dates.
  - Scorer: map காலை/மாலை/இரவு (morning/evening/night) to AM/PM.

---

## 5. What we tried that did NOT work (don't repeat these)

### 5.1 Models and approaches

| Tried | What went wrong | What replaced it |
|---|---|---|
| Char-level 6.4M transliterator trained from scratch | `07_models/xlit_model.pt` in the repo is an untrained stub (garbage output); unseen spellings only 75.6% | IndicXlit + MuRIL rerank |
| DhVaani-0.5 TTS | Fragile deps (`zipvoice` from PyPI breaks it; pydub/torchaudio ffmpeg errors needed soundfile shims) | OmniVoice (current TTS) |
| Whisper large-v3 as the only judge | A single proxy, not human listeners | Indic-Transcribe core + flex added; flex mixed is the main judge |
| HF `generate` + bitsandbytes for LLM tagging | Crawled; OOM-split retries. My entry.sh downgraded transformers, which broke the container's vLLM | vLLM; **never pip install or downgrade inside the SageMaker image** |
| Mistral-Small-3.2 (unsloth) | Mistral3 architecture failed to load in vLLM | Skipped |
| gpt-oss-20b as tagger | 83.8 token acc, Tamil → Hindi errors | Dropped |
| Qwen3.8-27B as tagger | Hybrid Mamba load error (fixed with `max_num_seqs=64`), then dropped the last token in 17% of windows | Dropped |
| sarvam-m as tagger | Weakest of all | Dropped |
| Rule for a number's reading language | Matched gold only ~72% (and 90.4% heard vs Gemma's 94.5%) | Gemma's language labels |
| Laya-large backbone | OOM on T4 even with grad accumulation; worst scores | MuRIL |
| Two-head taggers (V3–V6) on synthetic data | Slightly worse than one joint head | V1/V2. Re-test on real data later |
| Synthetic templates only (31-label tagger) | `{TIME.hi} baje` bug in 59 templates ("five o'clock बजे"); memorisation risk | Real data tagged by Gemma |
| Packing several replies per Gemma request | 272/425 requests went over the 8,192 context | One reply per request |
| Compact Gemma output format | 24% count mismatches | Rejected |
| 10-token windows (teammate's prompt) | Whole reply scored at least as well; LLMs can't reliably count the 2-word context rule | Whole reply per request |
| Haiku review of Gemma tags | My brief stated the rules wrong, so ~16 of 22 flagged "errors" were invalid | Disclosed; not reused |
| Gemma 4 tokenizer on transformers 4.57 (local) | Failed | transformers 5.17 scratch venv |

### 5.2 Infra and ops mistakes

| What happened | Lesson |
|---|---|
| Stopped a SageMaker twin while it said "Starting" (before capacity) | A job counts as started only at Downloading/Training |
| Both Qwen twins ran (~25 billable minutes); the ASR twin was stopped late | Watch twins closely; stop the loser at once |
| `VolumeSizeInGB` 300 rejected on ml.g6e.xlarge | Max 250 (fixed disk) |
| The cluster `submit -v` with commas → "cannot send environment" | Use `+` as the separator inside values |
| Gemma serve job 149440: "Disk quota exceeded" in torch inductor | Put every cache on flash (`member_b/cache`), never in home |
| MuRIL / IndicXlit / wheel uploads to the cluster at 50–120 KB/s, timeouts | Copy from existing cluster folders, gzip + `rsync --partial`, keep archives small |
| A user-rejected command had already run (uploaded 34k rows, started a clean job) | Disclosed. Check before running chained commands |
| Kaggle notebook name clash (409 with the dataset slug); T4 fp16 dtype crash; rerank OOM (bs 512, then full 197k-vocab logits) | Unique slugs; `.to(out.dtype)`; token-budget batching; gather the masked position before `mlm.cls` |
| Zsh doesn't word-split `$FLAGS` | Use arrays |
| Old Python on the cluster login node: f-string SyntaxError | Write scripts to files and scp them |

### 5.3 Data generation with open models (DeepSeek / Gemma / Muse Glimmer)

| Tried | Result |
|---|---|
| DeepSeek V4.1 Flash (free, opencode) on the v3 template framework, 7 cells × 40 lines | **Worked:** 0 invalid, quality near Sonnet. **But:** Tanglish too English-heavy (50–55% vs Sonnet 36%), T17 drifted off-domain, few real names |
| DeepSeek T13 first run | Spent its whole 32k reasoning budget planning. Fixed by asking it to write in batches of 10 |
| DeepSeek T02/T17 | Passed but never exited (killed after 31 min) |
| T13/T17 rerun with the Tamil-first prompt (`_ds2` briefs) | Free endpoint hung (0 events for 11+ min, twice). **Never produced.** User said "stop for now" |
| Gemma 31B serving job 149440 on the cluster (for data generation) | Failed: disk quota. Patched; not resubmitted (user: "Wait for frontend") |
| Muse Glimmer 30B FP8 | Blocked: weights mode 600, owned by another user (`user`); needs vLLM ≥ 0.28 (shared env has 0.23). Wheel upload stopped by the user. **Paused** |

### 5.4 Eval v2 job failures (2026-11-03)

| Stage | Error | Status |
|---|---|---|
| Job 149537 preflight | Shared env's vLLM 0.26 needs `libcudart.so.13` | Fixed: use the teammate's vLLM 0.23 env via the wrapper `member_b/envs/vllm_py` |
| vLLM env (py3.10) | `enum.StrEnum` ImportError from `shared/semiotic.py` | Fixed with a `sitecustomize.py` shim |
| Gemma 31B + sarvam-m in job 149541 | flash_attn undefined symbol (build doesn't match torch) | Fix written (hide flash_attn in `sitecustomize`); it imports. **Never ran with Gemma**: job 149544 was cancelled |
| sarvam vLLM args | `limit_mm_per_prompt=None` | Fixed in `bench.py` |
| Whisper large-v3, all 2,761 clips | `OSError: Could not load ... torchcodec/libtorchcodec_image.so` (transformers 5.16 pipeline) | **Not fixed.** Possible fix: pass pre-decoded audio arrays |
| First upload of pynini wheel (155 MB) | ~50 KB/s | Used the teammate's mfa env's pynini instead |
| Main env lacks omnivoice / pydub / indic_transliteration | | Installed in the venv `member_b/envs/eval` (omnivoice `--no-deps`) |
| TTS speed question | 160 clips/min dropped to ~100/min | Not a bug: clips are sorted shortest first. `TTS_BATCH=8` underuses the A100; 32 might be ~2× faster |

### 5.5 Approaches the user rejected (don't propose them again without a reason)
- Smoke runs before every launch. He prefers a preflight import check inside the real job.
- 3 GPUs for 28k rows ("do all on 1 gpu").
- Re-tagging rows where Gemma was unsure. He chose masking.
- The `high` queue. It costs 2.5×; use `standard` billed to `PROJECT`.
- A separate Gemma serving job for eval. Load the model offline in the eval job, run, free it.
- Re-training MuRIL/xlit inside a baseline job.
- Chasing Gemma's own label errors.
- Audio meant to break other teams' ASR ("Audio Medusa"). Claude declined; that boundary stands.

---

## 6. What is happening right now (2026-11-04)

| Item | State |
|---|---|
| Eval v2 run v1 | Done and pushed (`member_b/eval-v2` f6ab1bb) |
| Gemma 31B + sarvam-m rerun (ex-job 149544) | **On hold: "stop the 149544 job for now till i tell you."** When he says go: `STAGES=llm:gemma+llm:sarvam+tts+asr:core+asr:flex+score`, `TAG=v1`, same `-v` vars as 149541. Print the config, get a yes, then submit |
| Whisper torchcodec fix | Not started (not requested) |
| Renderer fixes for ta-en times/dates, `dd/mm` bug, scorer AM/PM | Suggested only; belong to the other Claude's renderer work on `member_b/synth-v4` |
| Our full frontend (lookup tables, short forms, renderer refactor) | Other Claude, `member_b/synth-v4` |
| Synthetic data for tagger gaps | Next big item (HANDOFF §7.1). Paused since 11-02 |
| Gemma serving / Muse Glimmer for data generation | Paused |

### Branches (`github.com/ORG/rime`; never push to `main`)
| Branch | What | State |
|---|---|---|
| `member_b/eval-v2` | eval v2 set, bench, run v1 results | Pushed, f6ab1bb, no PR |
| `member_b/synth-v4` | full frontend (other Claude) + eval-v2 merged in | Pushed by the other session |
| `member_b/tagger-train` | Gemma-label training scripts | Pushed, e96c17a, no PR |
| `member_a/tagger-wfst` | teammate's WFST frontend (we benchmarked 64d9547) | Teammate's |
| local `rime/` on `member_b/p3-audio-bench` | 2 uncommitted audio-bench files in the old layout | Move to `frontend_pipeline/eval/audio_bench/` before committing |

### The cluster layout we set up for eval v2 (`/path/to/workdir/member_b`)
- `rime-eval/`: code tar of the working tree. Outputs go to `outputs/eval_v2/v1/`.
- `rime-wfst/`: `git archive` of `member_a/tagger-wfst` @ 64d9547.
- `models/indicxlit`, `models/muril-base-cased`, `models/ref_voices/ref_{hi,ta}.{wav,txt}` (FLEURS clips).
- **Python envs:**
  - `envs/eval`: venv on the main env (py3.13, torch 2.11) + omnivoice, pydub, indic_transliteration.
  - `envs/vllm_py`: wrapper on the teammate's vLLM 0.23 (py3.10) + `sitecustomize.py`.
  - `envs/wfst_py`: wrapper on the mfa env with pynini.
- `wheels/eval31{0,3,4}`: offline wheels, since the cluster compute and login nodes have no internet.
- **batch job:** `frontend_pipeline/eval/eval_v2/jobs/eval_v2.sh`, with a preflight import check per env.
- **Submit line for 149541:**
  `submit -P PROJECT -q standard -l select=1:ncpus=16:ngpus=1:mem=128G -l walltime=10:00:00` with these `-v` vars:
  - `RIME`, `TAG=v1`
  - `TORCH_PY` / `TTS_PY` / `ASR_PY` = `envs/eval/bin/python`
  - `VLLM_PY=envs/vllm_py`, `WFST_PY=envs/wfst_py`
  - `ENCODER`, `XLIT_DIR`, `WFST_SRC`, `REF_DIR`
  - `WHISPER=workdir/models/whisper-large-v3`

---

## 7. Open work, in order
1. **When the user says so,** rerun Gemma + sarvam in eval v2 (command in §6). This completes the 4-way comparison.
2. **Fix Whisper** (decode audio first, then call the pipeline) and rerun `STAGES=asr:whisper+score`.
3. **Renderer** (with the other Claude):
   - English times and dates in ta-en;
   - `dd/mm` dates;
   - `7k` read in Tamil context;
   - Tamil suffixes like `7ஆம்`.
   Then rerun eval v2 for ours only.
4. **Synthetic data for the tagger's gaps:**
   - Targets: FRACTION, ORDINAL, RANGE "X to Y", IDs/hashtags/codes, lowercase names in noisy chat.
   - Write it with open models, agentic write → check → fix (`p3_handoff/03_source/p3/data/v3/`, read
     `DATA_GENERATION_LESSONS.md` first).
   - Tag the output with Gemma. Retrain V2 for 5 epochs.
5. **Transliteration:**
   - Lookup table (Dakshina/Aksharantar, SMS forms, names) before IndicXlit + rerank.
   - Word-aligned Tanglish → Tamil script.
   - A sound-based xlit metric.
6. **Deliverables:**
   - Mid-term test set (50 hi-en + 50 ta-en replies + name recordings).
   - Data manifest (teacher checkpoints, prompts, settings).
   - Final report.
7. **Repo:** open PRs when asked; point the cluster at the new layout.

## 8. Rules that still hold (short; full list in CLAUDE.md / HANDOFF §6)
- **The cluster:**
  - Print the config and get a clear yes before any launch or stop (one yes = one launch).
  - Touch only our own jobs and only `workdir/member_b`.
  - `-P PROJECT`, `standard` queue.
  - No compute on login nodes.
  - Don't read the shared `workdir/CLAUDE.md` / `AGENTS.md`.
- **Machines:** the laptop reaches the cluster directly; the team server does not (relay commands through the user).
- **Secrets:** never read, print or commit them (SSH keys, `.env`, `~/.aws`, tokens).
  - Rotate the team server's SSH key (it once leaked into a transcript).
  - Rotate the server's ttyd password (it is visible in `ps`).
- **Git:** commit/push only when asked; branch + PR, never `main`.
- **Content:** always cover hi-en AND ta-en (incl. Tanglish); no "Maya" in code.
- **Style:** concise answers; tables with every metric defined.
