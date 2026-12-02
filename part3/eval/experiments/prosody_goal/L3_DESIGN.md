# L3 pause tokens: design

Rules: `README.md` "L3 pause tokens" (+ L3-1, L3-2). Code: `l3_data.py` (labels -> tagged text -> shards), `l3_train.py`
(adapter, training), `l3_eval.py` (removal, pilot gate, evaluation audio, rule 4), `cluster_l3.sh`, `test_l3.py`.
Written 27 Nov 2026 before any L3 audio. *est.* = not measured. Read on the cluster (no compute): `models/omnivoice`, `t1_omnivoice_lora/`, `omnivoice` 0.2.1.

## What the checkpoint is
- `OmniVoice` = a Qwen3 backbone (`model.llm`, 28 layers, hidden 1024) + `audio_embeddings` + `audio_heads`. Text goes
  through `model.llm.get_input_embeddings()`, a table of its own with 151,676 rows (Qwen3's vocabulary + 7 tokens
  upstream added: `<|denoise|>`, `<|text_start|>` ...). The LLM is called with `inputs_embeds`; there is no text output
  head, so the tied-embedding flag in the config has nothing to tie.
- Tokenizer: `Qwen2Tokenizer` (`tokenizer.json`), 151,676 ids. Training tokenises `<|text_start|>{text}<|text_end|>`;
  `generate()` tokenises `ref_text + " " + text` the same way. Checked on the real tokenizer file and the real class
  with random weights (`test_l3.py`): both paths give the same ids for a tagged text.

## The five tokens
- `<|bnd_0|>` .. `<|bnd_4|>` = Track P's bins (none, <= 0.05, <= 0.18, <= 0.4, > 0.4 s). Added to a **copy** of the
  tokenizer as special tokens with `lstrip=True`; they take ids 151,676..151,680. Written `word <|bnd_k|> word` (after
  the left word's own marks). `lstrip` makes the token swallow the space before it, so a tagged text is exactly its
  untagged ids with one id put in per tag, and an untagged text has the base ids (`check_tokenizer`, run in every job).
- **The base table is never resized.** `PauseEmbedding` wraps it: ids below 151,676 are read from the base table (an
  input with no tag takes the base path alone, bit for bit), the five new ids from a separate 5 x 1024 parameter.
  The base table has no gradient and is in no optimizer group, so weight decay cannot move it; its digest is checked at
  every checkpoint. Unloading puts the same table object back (`detach`), which is why the restored table is exact.
- Start values: `bnd_3` = the row of `,`, `bnd_4` = the row of `.` (the base already pauses there), the others the
  table's mean (`--init mean` for all five). The rows train at 10 x LoRA's rate with no weight decay (`--emb-lr-mult`):
  at 5e-5 Adam can move a coordinate by at most about 0.012 in the pilot's 500 steps. **My proposal, not in the README.**

## LoRA
- peft on `model.llm`, r = 32, alpha = 32, dropout 0.05, on `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj` of
  all 28 blocks (the scaffold's targets). `audio_embeddings`, `audio_heads` and the codec are untouched.
- Saved per checkpoint: `adapter/` (LoRA weights only), `bnd_embeddings.safetensors` (5 x 1024), `l3_manifest.json`
  (token ids, base path and the sha256 of `model.safetensors`, the base table's digest, step, settings, file digests,
  `merged: false`). `load` refuses another base, changed files, another vocabulary size. Nothing calls a merge;
  removal is `peft unload()` + the table swap. Part 2 serves no adapter (`audit_cluster.md` A2), so nothing to stack on.

## Data (`l3_data.py`)
- Source: `p_align` labels (`<set>/shard_*.{utterances,boundaries}.jsonl`) + the manifest shard of the same name for the
  audio; Track P's `train` split only (its dev / test speakers stay unseen by the voice too); `reserved["all"]` dropped
  again here; the filled `reserved_speakers.json` of `MODE=manifest` is required (the committed one has pools pending).
- Quality: 2-20 s, >= 5 words, detector usable, SNR >= 20 dB, `mms_cer` <= 0.30, no noise / unintelligible / event tag.
- Hours (full; pilot = x 5/60, same rule): `rasa_hi` 13, `indicvoices_r_hi` 5, `rasa_ta` 13, `indicvoices_r_ta` 5,
  `mucs_hi` 8, `indicvoices_hi` 4, `indicvoices_ta` 4 (utterances with a script change first), `libritts_r_en` 8 = 60.
  Per speaker at most 300 s outside the studio corpora. A set short of its hours is reported (`summary.json`), never
  topped up from another.
- **Unlabelled boundaries (README: "labels only where two aligners agree" and "every boundary tagged" cannot both hold:
  in the alignment smoke 6 of 96 utterances had every boundary agreed).** Proposal, default `--policy fill`:
  1. agreed label -> its tag;
  2. no label, but A is confident, B exists and **both say the same about "a pause >= 150 ms"** (P2-1's binary
     target) -> A's bin (the admitted aligner). On the smoke the disagreements are mostly A 0 against B 2 (a 50-180 ms
     silence B gives to this boundary): the tag may be off by a bin under the pause line, never across it;
  3. anything else (B missing, A unsure, the aligners on different sides of 150 ms): the utterance is **dropped**
     (`--max-hard-share 0`), so every boundary of a tagged utterance carries a tag.
  Smoke replay: 51 of 96 Rasa and 20 of 96 MUCS utterances survive (3) (*est.* of yield, before the quality gates).
  Alternatives kept as flags: `--policy agreed` + `--max-hard-share` (unknown boundaries left untagged), `--policy a_bin`.
- 15% of utterances untagged (`rng_for("pgoal_l3", "untagged", id)`); text rebuilt from the words and the kept marks
  (`. , ; : ! ? । …`), so corpus tags and brackets never reach the model.
- Layout (README L3-2 d): half the samples in upstream's explicit-prompt layout, the one `generate()` builds
  (`clean_start_token_idx` at a word boundary 10-30% in, from A's times; `<|denoise|>` in the style), half in the plain
  layout (the processor takes the first 0-30% of the frames as the prompt). In both the text is the whole utterance,
  so **the prompt's transcript is tagged because the utterance is**. `instruct_ratio` is 0 (no sample has an
  instruction; at upstream's 1.0 half would lose their prompt).
- Tokens: the scaffold's target recipe (mono, 24 kHz, peak 0.9, feature extractor, `HiggsAudioV2TokenizerModel.encode`),
  int16 [8, T]; shards `shard_NNN.tar` + `labels_NNN.jsonl` + `data.lst` + `data_config.json`, keys = sha1 of the id.

## Inference
- A tagged call is given the frames the generator would give its **untagged** text under the untagged prompt
  (`duration=`): the tags' characters would otherwise inflate the character rule. No pause budget is added (L1's job).
- The prompt transcript is tagged from the prompt's own audio after the package's level rule and silence trimming
  (pauses over 200 ms are already cut there), aligner A only (its bin even where it is unsure); a prompt that does
  not align word for word stays untagged; the tagged share is in `prompt_tags.json` and per clip in `tts.jsonl`.
- No arm is chunked (L3-2 e); a tagged reply needing over 60 s in its one call is refused (`--max-seconds`, my figure).
- Tags are kept per boundary index in each request (`l3.tags`); a boundary written with no space can take none and
  is listed (`untaggable`), never skipped silently. `l3_eval rule` applies rule 4 with L3-2 and prints verdict lines. The package also trims output silences over 500 ms, so `bnd_4` cannot
  be heard longer than that in `wav/` (`raw/` keeps it).
- `tags_for(case, handoff)` is the hook for Track P: `--tags file.jsonl` (`{"id", "tags": [bin | null per boundary]}`).

## Jobs, environments, time (all *est.*)
| MODE | env | what | GPU time |
|---|---|---|---|
| `removal` | study's (`member_b/envs/eval`) | rule 1, 64 clips | 10-15 min, debug |
| `pilot_data` / `data` | t1's (`main` + `.venv-omni`) | build + pack 5 h / 60 h | 10 min / 30-60 min (decode-bound) |
| `pilot` / `train` | t1's | 500 / 5,000 steps at 8,192 tokens | 10 min / 50 min (scaffold: 2.0 steps/s, 25 GB) |
| `pilot_eval` | study's | rule 2 + L3-2 (c), Part 2 speaker, 120 clips, tts + align | 20 min |
| `eval` | study's | A / U / T, one seed, 360 clips per language, all stages | about 2 h per language at the study's 17-21 s per clip |
Training uses t1's env because it has `webdataset` and is where the scaffold ran; generation uses the study's so the
clips come from the environment every stored clip came from. Both sit on the same `main` (torch 2.11, transformers
5.16.1, peft 0.20) and import the same `omnivoice` code (digest in `audit_cluster.md`).

## Risks and open points
1. **The voice drifts (F3).** The team's 5k-step LoRA lost ECAPA in 8 of 9 pairs (0.76 -> 0.61 hi->en); half of our
   hours are two studio women (Rasa F). Guards: 15% untagged, lr 5e-5, arm U against arm A. No guard is proven.
2. **Prior evidence is English-only** (`omnivoice-word-control`, not used). Indic transfer is the pilot's question.
3. One seed per (reply, voice, arm) (L3-1 v): the intervals are over 30 replies, so the slow-voice ratio may be wide.
4. **No English**: `p_align` has no LibriTTS-R set, so `libritts_r_en` yields 0 h until one is added to `p_manifest`.
   Code-mixed hours will be short (MUCS survives at about 1 in 5; IndicVoices marks no English).
5. The pilot is gated on arm `S` (L3-1 ii, L3-2 c), a form the adapter never trains on (four tags, the rest bare);
   arm `F` is reported beside it. Order enforced (L3-2 f): one `removal/<run>_<checkpoint>_<digest>/` per adapter.
6. Not run on the real weights: peft on the fp16 model, flex-attention with the wrapper, `tag_prompts`. The removal
   smoke exercises the first; the pilot smokes the rest.
