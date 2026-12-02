# The cluster audit (read-only, 2026-11-27)

I = `/path/to/workdir`, P = `$I/member_a/member_c_part3_prosody`. Nothing was written on the cluster; no job, no compute.

## A. Part 2 serving

### A1. OmniVoice checkpoint
- Path: `$I/models/omnivoice` (`/path/to/workdir/models/omnivoice`), all dated Oct 23-24.
- Files: `model.safetensors` 2,450,344,112 B; `config.json` 2,238; `tokenizer.json` 11,423,986; `tokenizer_config.json` 533; `chat_template.jinja` 4,168; `README.md` 9,424; `audio_tokenizer/{model.safetensors, config.json, preprocessor_config.json, README.md, LICENSE}`.
- config.json: `"architectures": ["OmniVoice"]`, `"dtype": "float32"`, llm_config Qwen3ForCausalLM, hidden 1024, `audio_codebook_weights` [8,8,6,6,4,4,2,2], `audio_mask_id` 1024. No version field. Package version is in the env: omnivoice **0.2.1**.
- Checksums ALREADY RECORDED in `$P/runs/prosody_ta_served_01/out/bind.json` (sha256, computed inside the job; I did not re-hash, file is 2.4 GB > 50 MB):
  - `models.tts.model.safetensors` = `730839316de585f4c8298ec0e1712efc10fb19c6fa4e36eb741cb8d51ebcf6aa`
  - `models.tts.audio_tokenizer/model.safetensors` = `fe7c5e8785e0a05833e1bfc3e002ec7f55af21e306b2e7154a448c1f54ccfb0d`
  - `models.tts.config.json` = `5e359117e13b420c5e0c925d4aba650d624767131f1d1746928f8b850d5dc372`; tokenizer.json `408f669b7e2b045fdf54201d815bd364e6667dbd845115da81239c40bc6dcfd1`
  - `omnivoice_code` = `140211d35f1a3f34900cf40be3d58a2a4ce97adf111caefb5ca6d481add307c3`, same in `part2_omni_env` and `part3_eval_env`; `omnivoice_code_same: true`.
  - versions: omnivoice 0.2.1, torch 2.11.0+cu128, transformers 5.16.1, librosa 0.11.0, numpy 2.4.6.
- How the study loaded it (`$P/runs/prosody_ta_served_01/manifest.json`): `models.tts = $I/models/omnivoice`; python `$I/member_b/envs/eval/bin/python`; job.sh `module load cuda/12.6`; GPU A100-SXM4-80GB; `-m eval.experiments.prosody_research.job --design served_ta_v1`. Part 2's own env: `$I/t1_omnivoice_lora/.venv-omni/lib/python3.13/site-packages/omnivoice` (identical code hash).
- To compare against the weights actually served by Part 2 you only need to check that Part 2 loads `$I/models/omnivoice`; the Part 2 serving script itself was NOT found (see A2).

### A2. LoRA / adapter on top
- **No evidence of any adapter in the served system.** `$I/part2_cascade_architecture.md` §1/§3.2: "As run, nothing is trained"; stage 1 OmniVoice and stage 2 Seed-VC "both are pretrained checkpoints used as released". The prompt-side cascade (pvc_mix) in the midterm (`docs/archive/midterm/sections/p2-cloning.tex` l.27): "Both models are used as released". The cross-lingual LoRA (arm C3) was rejected (ECAPA to speaker 0.391; `part2_cascade_architecture.md` §2). Planned rung 5 (OmniVoice fine-tune on converted prompts) is a plan, not served.
- `$I/CLAUDE.md` l.94: "Per-speaker adaptation (e.g. LoRA) is allowed if frozen and automatic" (a rule, not a deployed adapter).
- Dirs: `$I/part2_cascade` holds only `tmp/torchinductor_*` caches (no code); `$I/serve` holds `asr_core gemma31 qwen38` (LLM/ASR servers, no TTS); `$I/t1_speed` is a speed bench (`speed_bench.py`, `speed_kit.tar.gz`); `$I/t1_omnivoice_lora` is the LoRA training project (RESULTS.md, EXPLAINER.md, `.venv-omni`), not a serving script.
- Part 2 serving code lives on the team VM (`tools/part2_cascade/gen_native.py`, `vc_seedvc.py`, `<VM home>/...`, per architecture §8): **not found on the cluster, not found in any local branch**. Local branches: none match `part2` (`git branch -a | grep -i part2` is empty); `git ls-tree` on origin/research/part3-audio-prosody has no part2/serve code other than vLLM launchers.

### A3. Generator call settings (as bound in bind.json and architecture doc)
| Setting | Value | Source |
|---|---|---|
| dtype | float16 | bind.json `generator.dtype` |
| num_step | 32 | bind.json; architecture §3.2 |
| guidance_scale | 2.0 | bind.json |
| denoise | true | bind.json; architecture §3.2 |
| postprocess_output | true (package default; this is the generator's own silence trimming, `remove_silence`) | bind.json |
| preprocess_prompt | true | bind.json |
| t_shift / position_temperature / class_temperature / layer_penalty | 0.1 / 5.0 / 0.0 / 5.0 | bind.json |
| audio_chunk_duration / threshold | 15.0 s / 30.0 s (chunking only past 30 s) | bind.json |
| fade / pad | 0.1 s / 0.1 s | bind.json |
| speed, duration | None (requests.jsonl `"speed": null`); not set by the study | requests.jsonl |
| language= | `"ta"` / `"hi"` per request | job.py `generate(..., language=r["language"])` |
| normalize_text | false | bind.json |
| seed | study: `torch.manual_seed(sha1("4|prosody|case|voice|rN"))`; Part 2: `sha1("42|key")` | README; architecture §3.2 |
These are the study's restatement of "the generator's own defaults"; Part 2's literal call code was not found, so "Part 2 passes exactly these" rests on `docs/research/prosody_handoff.md` l.135-137 and the architecture doc (num_step 32, denoise True, fp16, language = target).

Reseed chain (midterm `p2-cloning.tex` l.27, no code found): regenerate a failing output with a new seed, **at most twice**, then fall back to zero-shot (enrollment-only prompt, "the Part 2 fallback tier", `member_k_zeroshot`). Checks on the IndicConformer transcript t-hat of target t: length |t-hat| <= 1.08|t|; no new repeats; no words from the prompt; CER(t-hat,t) <= 5.4%; duration within 0.6-1.6x OmniVoice's estimate; MMS-LID and ECAPA-to-enrollment both >= 0.5. English gets audio checks only (IndicConformer has no English). Mean 1.18 generations per item (rerun). It keeps the frame count so cannot fix timing problems (`prosody_handoff.md` l.248).

### A4. Prompt construction and where the wavs live
- `pvc_mix` = real enrollment + 0.3 s silence + up to 10 s of Seed-VC-converted native IndicTTS clips last (architecture §7.1). Native donors: `$I/member_c/assets/native/{hi,ta}_{male,female}.wav`.
- Files, all in `$P/assets/voices/` (`/path/to/workdir/member_a/member_c_part3_prosody/assets/voices/`):
  - `member_k_enroll.wav` 717,792 B; `member_k_pvcmix_hi.wav` 1,066,004 B; `member_k_pvcmix_ta.wav` 1,221,396 B; `member_k_pvc_prompts.source.json` 1,970 B (hi donor `hi_male` clip `hi_male_hi_0000`; ta donor `ta_male` clips `ta_male_ta_0001`, `_0002`; mix_text = English enrollment transcript + native clip text; unconverted/converted sources `$I/member_c/outputs/member_k_pvc/pvc_prompts/{hi,ta}_{mix,mixnat}.wav`).
  - `v3_{bn_male_bn,gu_female_en,gu_female_gu,gu_male_en}_{hi,ta}_pvcmix.wav` (8 files, 1.15-1.47 MB each), `v3_pvc_prompts.source.json` 12,616 B.
- Prompt as bound: `member_k_pvcmix_ta` 22.4 s after trimming, 0.0604 s/weight; `member_k_pvcmix_hi` 21.3 s, 0.0627 (prosody_handoff.md l.141-146). SHA-256 of every voice is in `bind.json` `voices.*.sha256` and `eval/experiments/prosody_research/voices.json`. (Served `v3_gu_female_gu_ta_pvcmix.wav` sha `acefc34c...60f7`, 19.52 s.)
- Note: prosody_ta_served_* used the `v3_*` prompts (dev speaker `v3_gu_female_gu_ta`), not `member_k_*`.

## B. Unrated listening packs: NOT FOUND ANYWHERE REACHABLE
- Neither set exists on the cluster or on this machine. Searched: `$I/member_a/**` maxdepth 3 and `$I/member_c/**` maxdepth 3 for `*pack*`, `codes_0*`, `index.html` (nothing); local `/path/to/rime/outputs/` (has only bert_preds, frontend_pipeline, frontend_train_e2e, holy, old_layout, tagger, tagger_heads_ablation, wfst_*; no `prosody_research/` or `written_form/`), `.worktrees/{current,report,scorer_report}` (no outputs dir), `find /path/to/home -maxdepth 7 -type d -name packs|codes_0*|e1_hi-en` (empty). The packs were built on another machine into the git-ignored `outputs/prosody_research/packs/` and `outputs/written_form/packs/` and never synced here.
- Pack names recorded in logbook (zero ratings): `ta_01 hi_01 ta_02` (held-out; 19/18/18 items), `dev_ta_04 dev_hi_04 ta_03 hi_03 ta_04 hi_04`, `hi_11 dev_ta_08 dev_hi_05 dev_ta_09 dev_hi_06`, `hi_16` (30 trials), ... (42 total per task statement; the full list is not in one place), `codes_01` (66 clips, logbook l.356) and `codes_02`. Layout per pack.py: `<dest>/<name>/public/{index.html,audio/<code>.wav}` and `<dest>/<name>/private/key.json`.
- Written-form: `outputs/written_form/packs/{e1,c1}_{hi-en,ta-en}`, 25 replies each, team speaker, keys apart (branch origin/research/part3-voice-written-form `docs/LOGBOOK.md` l.36; `docs/research/voice_written_form.md` l.5-6, 87). Not present.
- Rebuildable: the source audio IS on the cluster, so packs can be rebuilt (pack.py `build <run out> --name ... --left A --right C --voice ... --rep 0`) after pulling run `out/` dirs (~1 GB each; e.g. `prosody_ta_served_01/out` 1.1 GB, 760 wavs). Written-form: `$I/member_a/member_c_part3_written_form/runs/wf_e1_a/out` (1,920 wavs, 947 MB; also wf_e1_b/c) and `wf_c1_a/out` (1,796 wavs, 1,022 MB; also wf_c1_b/c, wf_c1_spell); each has `requests.jsonl, tts.jsonl, wav/, whisper.jsonl, ecapa.jsonl, mms.jsonl, voices_used.json`. A pack's key is deterministic only if pack.py is seeded the same; the original blinded assignment (key.json) is lost, so old ratings could never be matched, but with zero ratings that does not matter.
- Open question for the orchestrator: ask Member A whether the packs exist on his laptop/other machine (git-ignored `outputs/`), before rebuilding.

## C. Prior study runs (`$P/runs`)
- Total runs under `$P/runs`: **188** (`ls | wc -l`). Written-form folder `$I/member_a/member_c_part3_written_form/runs`: ~50 runs.
- The twelfth line, all six: finished, exit 0, `out/report.json` present with `"complete": true`, `"human_review": "pending"`, `"quality": "not automatically scored"`. Walltime = `execution.json` elapsed_seconds (job.out last line = f0 stage). Queue standard, 1 GPU (ncpus 16).

| Run | Job id | Design | Elapsed (s) | Started (UTC) | Snapshot | Clips (f0) |
|---|---|---|---|---|---|---|
| prosody_ta_served_01 | 197015 | served_ta_v1 | 4204.7 | 2026-11-23 10:03 | 13f2fca | 138 |
| prosody_hi_served_01 | 197017 | served_hi_v1 | 4225.2 | 2026-11-23 10:05 | 13f2fca | 258 |
| prosody_ta_served_confirm_01 | 198335 | served_confirm_ta_v1 | 7431.8 | 2026-11-23 20:08 | 863c970 | 360 |
| prosody_hi_served_confirm_01 | 198336 | served_confirm_hi_v1 | 6046.7 | 2026-11-23 20:08 | 863c970 | 351 |
| prosody_ta_served_replicate_01 | 199472 | served_replicate_ta_v1 | 7405.1 | 2026-11-24 12:28 | 33a6488 | 351 |
| prosody_hi_served_replicate_01 | 199475 | served_replicate_hi_v1 | 6040.9 | 2026-11-24 12:29 | 33a6488 | 351 |

Each run folder holds `cache code code.tar execution.json job.err job.out job.sh manifest.json out/{align,asr,f0,requests,tts}.jsonl, bind.json, cases.json, design.json, report.json, own_pause.json, prompts, raw, tok, wav}`. Sum of elapsed for the six runs: 35,153 s = 9.8 GPU-hours.

## Blockers / notes
1. Weights hash: already in bind.json (above); a fresh hash of `$I/models/omnivoice/model.safetensors` (2,450,344,112 B) would have to be done inside a debug job (over 50 MB); `sha256sum` of that file is the only check that the checkpoint is unchanged since 2026-11-23 (mtime is Oct 24, i.e. unchanged since before the run).
2. Part 2 serving code (gen_native.py, reseed chain implementation) not available here; reseed thresholds come from the midterm text only.
3. Both pack sets missing (section B).
