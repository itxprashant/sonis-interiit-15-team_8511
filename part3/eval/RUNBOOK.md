# Holy bench runbook (GPU cluster)

Read `docs/cluster/cluster.md` "Working rules" first.

## Run it

```bash
eval/jobs/run.sh smoke            # rsync to $W/rime, debug queue, 1 reply per pair x slice, STRICT
TAG=v2 eval/jobs/run.sh full      # rsync, standard queue, 1 A100
VARS="STAGES=tts+asr:core+score" TAG=v2 eval/jobs/run.sh full      # only some stages
```

- **Voice.** The `tts` stage speaks through Part 2's submitted inference by default (`TTS_VOICE=part2_frozen`, the voice of the end-term outputs: `part2/scripts/run_inference.sh --batch ... --system final` via `eval/runner/part2_frozen.py`; `P2_REPO`, default `part2/` beside this repository, and `P2_ENV_SETUP`; our bridge off). Speakers: with `P2C` set, Part 2's dev enrollees rotated per reply (how the reported heard numbers were measured); without it, the shipped reference voices `eval/runner/ref_voices/ref_hi.wav` / `ref_ta.wav` (two FLEURS clips, CC-BY-4.0), one voice per language, so heard numbers differ from the reported ones. `TTS_VOICE=part2` speaks through Part 2's development folder instead (`P2C`, `P2_PY`, `P2_W`; not shipped). The base-OmniVoice path with `frontend.bridge.speak` is `TTS_VOICE=omnivoice` (`RIME_BRIDGE` on by default there, `RIME_BRIDGE=0` = one plain `generate` per clip): see `eval/runner/README.md` "Voice bridge on and off". One `OUT_DIR` (`TAG`) per voice, bridge setting and `TTS_SEED`.
- `W` is your sandbox, set in `cluster.env` (`cluster.env.example`). Code goes to `$W/rime`; outputs to `$W/holy_out/<TAG>/`
  (smoke: `<TAG>_smoke`); job log to `$W/logs/holy.out` (`.err`).
- Commit before you sync: `.synced_sha` records the commit, and the job log prints it.
- **PS measures:** the default `STAGES` end with `asr:whisper_v3+sv` (models `$M/whisper-large-v3`, `$M/wavlm-base-plus-sv`). When `tts` is in `STAGES` the job's preflight checks the voice: under `part2_frozen` the shipped Part 2 (`$P2_REPO/scripts/run_inference.sh`, its own checks on an empty batch; `P2C` is optional, and must be a folder when set); under `TTS_VOICE=part2` the imports of Part 2's development folder (`P2C`, `P2_PY`, `P2_W` from `cluster.env`). `VARS="TTS_VOICE=omnivoice,VOICE_DIR=<folder>"` gives the base-OmniVoice path (and `VOICE_ENROLL=<folder>` for real recordings); a run keeps one voice. See `eval/runner/README.md` "PS automatic measures".
- `STAGES`: bench stages joined by `+`, arguments by `:` (batch splits `-v` on commas). Default: `items`, `tag`, `xlit` (decode, e2e), `run` of `spans` (decode, e2e), `tag rules`, `xlit e2e rules`, `run` of `rules`, `baseline` and `baseline_clean`, `tts`, `asr` core / flex / whisper_v3, `sv`, `score`. `spans_noplan` and `judge` are not in it.
- Variables `holy.sh` reads (others go through `VARS`, see `eval/runner/README.md` "Environment"): `TAG` (default `v1`), `SMOKE=1`, `STAGES`, `RIME` (another synced copy), `LLM_CACHED=1` (every baseline completion is cached: no server), `OUT_DIR`, `SET`, `SPLIT`, `N_ITEMS`, `STRICT`, the model folders (`TAGGER_DIR`, `ENCODER`, `SENSE_LORA`, `SPELL_FREQ` (defaults: the shipped `weights/` folders), `MLM`, `FB_LLM`, `XLIT_DIR`, `REF_DIR`, `OMNIVOICE`, `INDIC_CORE`, `INDIC_FLEX`, `WHISPER`, `WHISPER_V3`, `WAVLM_SV`, `SARVAM`; `REF_DIR` defaults to `eval/runner/ref_voices`, the rest from `cluster.env`), `P2_REPO` (default `part2/` beside this repository), `SARVAM_REVISION`, and `VOICE_DIR`, `VOICE_ENROLL`, `CI_SEED`, `TTS_VOICE`, `P2_SYSTEM` when set. `RIME_FALLBACK=off` skips the `FB_LLM` check.
- Other jobs (`ablate.sh`, `latency.sh`, `generate.sh`, `hash_models.sh`) list their variables in their header comment.
- Check a job with a login shell: `ssh ... "bash -lc 'jobstatus -x <id>'"`. A plain ssh has no `jobstatus`.

**Timing.** `holy.sh` asks for 6 h on one A100 (billed for the requested walltime). The slow stages are the baseline server start (6 to 7 min), `tts`, `asr core` and `asr flex` (two modes). Read the stage times of your last run from `$W/logs/holy.out`.

**Fallback.** The parse-only fallback belongs to `spans` (`FB_LLM`, `RIME_FALLBACK`): see `frontend/fallback/README.md`.

**Reusing work.** TTS and ASR skip clips they already have, keyed by text. To start a new run from an old one, copy
`wav/`, `tts.json`, `asr_*.json` and `llm_cache_baseline.jsonl` into the new folder before submitting.

**LLM judge (`jobs/judge.sh`).** `eval/jobs/run.sh judge-smoke`, then `SRC=<tag> eval/jobs/run.sh judge`. It copies the texts of
`$W/holy_out/$SRC` (items, traces, metas, tagger labels, transcripts; no audio) into `$W/holy_out/${SRC}_judge/`, serves Gemma 4
31B (bf16, one A100, `--max-model-len 16384`, prefix caching) with the xgrammar backend (the flag is read from the installed
vLLM: `--structured-outputs-config` or the older `--guided-decoding-backend`), runs `jobs/check_schema.py` (a schema whose only
valid answer is a nonsense string: a server that ignores schemas stops the job), then `judge` and `score`. About 4.1k calls
for 511 replies x 8 texts (the five traced systems, `oracle`, `raw` and `cut`). Log: `$W/logs/judge.out`. The judge stage stops if more than 2 % of its answers are malformed.
Ablation arms: `SRC=<arm>+<arm>+...` judges several runs of one SET/SPLIT with one server, and `SEED=<headline>_judge_v2` starts
each new folder's cache from the headline's (calls are keyed by request, so only the texts an arm changed are new calls). `SEQS` (default 128) is the server's `--max-num-seqs`, `JUDGE_WORKERS` (default 96) the client's parallel requests, `SPLIT` and `SET` as in the bench, `SMOKE=1` the debug-queue smoke.

## Dependencies (all read-only on the cluster; paths are the `cluster.env` variables `TORCH_PY`, `VLLM_ENV`, `M`, `MURIL_DIR`, `XLIT_MODEL_DIR`)

| used by | where | versions |
|---|---|---|
| tag, xlit, baseline client, tts, asr, score, `generate` | `TORCH_PY` | Python 3.13.15, torch 2.11.0+cu128, torchaudio 2.11.0, transformers 5.16.1, numpy 2.4.6, pandas 3.0.5, soundfile 0.14.0, rapidfuzz 3.14.6, indic_transliteration 2.3.82, omnivoice 0.2.1, sentencepiece 0.2.2, pydub 0.25.1, peft 0.20.0, xgrammar 0.2.3, librosa 0.11.0 (frozen in `requirements/part3-eval.txt`) |
| baseline server | `VLLM_ENV` through `shared/jobs/serve_vllm.py` | Python 3.10.20, vllm 0.23.0, torch 2.11.0, transformers 5.12.0, flash_attn 2.7.4.post1 (broken, hidden by the launcher); `requirements/part3-vllm.txt` |
| CUDA | `module load cuda/12.6` | |

The preflight in `holy.sh` imports `torch transformers pandas soundfile rapidfuzz omnivoice peft xgrammar`: `xgrammar` (the fallback's grammar) and `peft` are required by the preflight, and `librosa` by `asr whisper_v3` and `sv` (`eval/scoring/ps_tools.py`). Local CPU checks: Python 3.12 venv with `numpy rapidfuzz indic_transliteration pandas pytest soundfile` (`FAKE=1` needs no models).

| model | path | size |
|---|---|---|
| tagger (final_v7: a LoRA adapter on the shared MuRIL-large `weights/muril-large-cased`) | `weights/tagger_lora_large/tagger_lora_large.pt`, the shipped export (`TAGGER_DIR`, the jobs' default; `ENCODER` = `weights/muril-large-cased`, the shared MuRIL-large with its model.safetensors; trained as run `tagger_lora_large_r64`). Earlier, shipped, not used for the outputs: the full fine-tunes `weights/tagger_v7_C8L/tagger_v7_C8L.pt` (MuRIL-large) and `weights/tagger_v7_C3/tagger_v7_C3.pt` (by path in `TAGGER_DIR`). Research options, weights not shipped: an `m_ind` run folder (`meta.json` variant `v6_*`) or an ensemble `.json` | V2_s1234 and the fallback adapter out4_1b_r4 must not ship (PS §9) |
| MuRIL base (the rerank MLM; C3's encoder) | `MURIL_DIR` (`MLM`) | 913 MB |
| short-form scorers (one MuRIL-large + 2 LoRA adapters, one span + one pair, `RIME_SENSE=lora`, the default since 2 Dec; the 12-adapter L12 loads the same way) | `weights/sense_lora_large_2/`, the shipped copy (`SENSE_LORA`, the jobs' default; its manifest base = `../muril-large-cased`, the shared encoder; trained as `models/sense_lora_large_2`; one adapter folder per part, `frontend/planner/sense_pair.py`). Earlier, shipped, not used for the outputs: the 12-adapter L12 `weights/sense_lora_large/`; the MuRIL-base L12 (1 Dec) `weights/sense_lora/` | adapters ~0.1 GB + the shared base |
| short-form scorers (6 fine-tuned MuRIL, `RIME_SENSE=pair`; a research option, weights not shipped) | `SENSE_PAIR`: set it yourself; not shipped (`manifest.json` + one folder per part, `frontend/planner/sense_pair.py`) | 5.7 GB |
| spelling ranker (`RIME_XLIT=freq`, the jobs' default: LoRA r16 + a frequency MLP on the shared MuRIL-large) | `weights/spell_freq/` (`SPELL_FREQ`, the jobs' default); the spelling adapter of `RIME_XLIT=head` (a research option, weights not shipped): `SPELL_HEAD`, set it yourself | 6.3 MB + the shared base |
| IndicXlit v1.0 | `XLIT_MODEL_DIR` (`XLIT_DIR`) | 253 MB |
| sarvam-m 24B | `$M/sarvam-m` (`SARVAM`), bf16 on one 80 GB A100 | 55 GB |
| OmniVoice | `$M/omnivoice` (`OMNIVOICE`) | 3.1 GB |
| reference voices (FLEURS, CC-BY-4.0) | `eval/runner/ref_voices/ref_{hi,ta}.{wav,txt}` in the repo, synced with the code (`REF_DIR`); see its README | 0.4 MB |
| indic-transcribe core / flex | `$M/indic-transcribe-{core,flex}` (`INDIC_CORE`, `INDIC_FLEX`) | 4.6 GB each |

## Known failures

| symptom | cause | fix |
|---|---|---|
| `Not Running: Insufficient amount of resource: ngpus` on debug, job stays `Q` | debug GPUs taken (30 min limit, no reservation) | wait, or smoke on standard with `-l walltime=00:40:00` (about 3 credits) |
| `!!!! preflight: ... cannot import` | an env changed | fix the env first: preflight runs before any GPU hour |
| `flash_attn_2_cuda ... undefined symbol` during vLLM start | teammate env's flash_attn does not match torch | always start vLLM through `shared/jobs/serve_vllm.py` (hides flash_attn); offline `vllm.LLM(...)` in a python script does not get this |
| vLLM: `ninja` not found | torch inductor shells out to ninja | `PATH="$VLLM_ENV/bin:$PATH"` (in `holy.sh`) |
| `!!!! vLLM did not start` | see `$OUT_DIR/vllm_baseline.log`; start takes 6-7 min, the script waits 15 | GPU memory held by a previous stage: the server is killed after `run baseline`; do not reorder stages |
| baseline output is `ĠHereĠis...`, and Tamil / Hindi words and all spaces are missing from what the model answers | sarvam-m's `tokenizer_config.json` names `LlamaTokenizerFast`; as `LlamaTokenizer` it has no byte-level step, so `Honda ஜப்பானுக்கு 2024 सीट hello world` encodes as `Honda2024helloworld`. Runs v1 to v5 served it this way: their baseline numbers are not valid | `serve_baseline` serves a copy of the tokenizer with the class changed, and `jobs/check_tokenizer.py` stops the job if the live server does not round-trip Tamil and Hindi. `frontends.detokenize` stays for old traces; a cache from an old run must not be reused |
| baseline reply ends in `Note: ...` / `This version: 1. ...` / `Key adjustments made:` (about 1 in 3), or starts `Here’s the rewritten reply` | sarvam-m ignores "output only the rewritten reply"; TTS read the notes and the scorer saw them (runs up to `hist_current`) | Appendix C passes the completion to the voice unchanged, so `baseline@e2e` keeps them (since 29 Nov); `baseline_clean@e2e` reads the same completions with `frontends.clean_reply` cutting them (the cut text in its trace's `dropped`, the count in `meta_baseline_clean@e2e.json` `notes_dropped`) |
| baseline: every reply `cache miss and no LLM_URL` | `LLM_CACHED=1` with an incomplete cache, or a different `LLM_MODEL` (it is in the cache key) | drop `LLM_CACHED`, or set `LLM_MODEL=sarvam-m` |
| `audio is 45s; this wrapper decodes whole files` | indic-transcribe refuses long clips | `audio.stage_asr` uses the model's `long_form.transcribe_long` over 40 s |
| `whisper` stage fails | `faster-whisper` is not in the eval env | default `STAGES` leave it out; the model is at `$M/faster-whisper-large-v3` |
| disk quota errors, vLLM or triton | caches default to `$HOME` | `holy.sh` points every cache at `$W/cache` |
| `CUDA_VISIBLE_DEVICES=GPU-...` errors | batch gives UUIDs, vLLM wants indices | converted in `holy.sh` |
| `missing .../xlit_e2e.json` etc. | a stage ran before the one that feeds it | keep the `STAGES` order, or include the earlier stage |
| a rerun of `score` shows old numbers | `items.json` not rebuilt after the eval set changed | run `items` first; old traces then no longer line up, so rerun everything in a new `TAG` |
| `asr` "failed" counts stay after a retry worked | old runs only; failures are now cleared on success | |
| `Couldn't find ffmpeg or avconv` warning | pydub import in omnivoice | harmless |
| `incorrect regex pattern` tokenizer warning (MuRIL, sarvam-m) | transformers check | harmless for MuRIL; for sarvam-m see the `Ġ` row |

## After a run

1. `grep -E '^====|!!!!|failed stages' $W/logs/holy.out`: expect `failed stages: none`.
2. Read `REPORT.md`. The `oracle` row of a text table must be near 100 (section 1 facts on the audio row is the ceiling).
   `errors` should be 0, and `baseline@e2e` must not be near 0 (that means output decoding broke again).
3. Copy results locally (no audio): `rsync -a --exclude wav --exclude 'llm_cache*' <remote>:$W/holy_out/<TAG>/ outputs/holy/<TAG>/`.
4. Log the run in `docs/LOGBOOK.md`.

## Known limits of the numbers

- **Strict text scoring undercounts ta-en.** Correct Tamil spellings the gold does not list fail (`இருபத்துநான்கு` vs
  `இருபத்தி நான்கு`). The `value` column in `rows/spans.csv` shows the lenient view.
- **Rare classes are noisy:** ORDINAL, PLAIN, RANGE and EMAIL have few spans in `test`; FRACTION has none in the set.
- `tagger` on ABBREVIATION is low by convention: the tagger was trained on v3e labels, which leave many abbreviations PLAIN.

`eval/jobs/check_baseline.py` runs after `run:baseline` and stops the job before TTS if Tamil replies lost their Tamil, or replies came back empty or without spaces.
