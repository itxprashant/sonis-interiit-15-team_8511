# Part 3 model weights

Every model of the Part 3 system, its baseline and its automatic measures, and the earlier models kept downloadable. The SHA-256
values of the models the outputs use equal the ones in `freeze.txt`; the earlier models are not hashed there.
A folder's SHA-256 is the digest of its sorted `relpath<TAB>sha256` lines (`python -m eval.release.hash_models`); the per-file
list is `eval/release/hashes/model_hashes.tsv` (with `model_digests.tsv`, `model_revisions.tsv`). The trained tagger's download: a
versioned, publicly readable S3 object, restored with its SHA-256 checked by `python fetch_large_files.py` at the root of code.zip
(the rows of `large_files.tsv` there) into `part3/weights/tagger_lora_large/`, the shared encoder's weights into `part3/weights/muril-large-cased/` and
the short-form reader's large files into `part3/weights/sense_lora_large_2/` (the earlier taggers C8L and C3, the twelve-adapter L12 on MuRIL-large `sense_lora_large/` and the MuRIL-base L12 likewise).
The public models below are downloaded at their revisions and checked file by file against `model_hashes.tsv` by
`python -m eval.release.download_models` (run in `part3/`; `--with-baseline` adds Sarvam-M, `--with-measures` the PS measures,
`--env-out cluster.env` writes the jobs' `M`, `MURIL_DIR`, `XLIT_MODEL_DIR`, `FB_LLM` lines, `--check` only verifies).

| name | role | ours? | source @ revision | SHA-256 | size | licence |
|---|---|---|---|---|---|---|
| `tagger_lora_large.pt` (+ `meta.json` with its LoRA settings, the run's tokenizer files) | tagger, the shipped tagger since 2 Dec evening: a LoRA adapter (rank 64, alpha 128, on query / key / value / dense; LayerNorms and biases trained) on the frozen shared MuRIL-large, 30k steps (lr 2e-4, seed 4) on the C8 data, the step picked on dev (22k); CRF, leaf and subhead heads | yes, trained by us on MuRIL-large | this download: `weights/tagger_lora_large/` (meta.json, the run's tokenizer files and SHA256SUMS in code.zip; the .pt a versioned public S3 object restored by `fetch_large_files.py`), made by `tagger/export_weights.py --encoder-id google/muril-large-cased` from the cluster's `runs/tagger_lora_large_r64/ckpt_adapter.pt` (itself `tagger/export_adapter.py` of `runs/LLs_r64n_lr2e-4_best/ckpt_best.pt`): the same 574 tensors | `19673c46afc2bd91704e081c8282a98b079a54689f157857111dc19a55bfb4aa` (the .pt; meta.json `b070cbeb…`; folder digest `d0a17680…`; training checkpoint `aa58d101…`) | 0.15 GB (150,509,483 bytes) | ours, for non-commercial research use with attribution (training text includes CC-BY-NC-SA-4.0 and CC-BY-SA rows: `NOTICE` section 1); MuRIL-large is Apache-2.0 |
| `tagger_v7_C8L.pt` (+ `meta.json`, the run's tokenizer files) | tagger, final_v7 C8L (the shipped tagger 2 Dec afternoon; not used for the outputs since the adapter): MuRIL-large trained from scratch 30k steps on the C3 mix, then 8,000 steps (seed 5) on the C8 data; CRF, leaf and subhead heads | yes, trained by us from MuRIL-large | this download: `weights/tagger_v7_C8L/` (meta.json, the run's tokenizer files and SHA256SUMS in code.zip; the .pt a versioned public S3 object restored by `fetch_large_files.py`), made by `tagger/export_weights.py --encoder-id google/muril-large-cased` from the cluster's `runs/C8L/ckpt_8000.pt` (same tensors; job 242774: the same labels, attributes and confidences as the checkpoint on all 3,110 eval replies) | not in the freeze record (not used for the outputs); the download's sha256 is in `../large_files.tsv` | 2.06 GB | ours, for non-commercial research use with attribution (training text includes CC-BY-NC-SA-4.0 and CC-BY-SA rows: `NOTICE` section 1); MuRIL-large is Apache-2.0 |
| MuRIL large cased | the shared frozen encoder: the tagger adapter and L12 sit on it (`shared/encoder_base.py` loads it once); C8L's config and tokenizer | no | `google/muril-large-cased` @ `ace319f0d17524297957e249aff028b0b7357ab5`, shipped as `weights/muril-large-cased/`: vocab.txt, tokenizer_config.json, special_tokens_map.json byte for byte from that revision; config.json and model.safetensors as the training runs' copy saved them (the same weights stored in float16, config `dtype` float16: modified files, `NOTICE` section 2); + REVISION. model.safetensors is a versioned public S3 object (`fetch_large_files.py`), the rest in code.zip | `ceb720e4e6b6fe40ef90bf3bff53278e9e5df6bada72b02f2b12f74c1e57f18f` (folder digest; model.safetensors `65362493…`, the cluster copy's file, folder `34f90020…`) | 1.01 GB | Apache-2.0 (HF card) |
| `tagger_v7_C3.pt` (+ `meta.json`) | the tagger until 2 Dec (not used for the outputs; kept because the 2 Dec morning frozen-system numbers used it), final_v7 C3: variant B seed 4 (`B_s4`, step 30000) warm-started 8,000 steps on the C2f data + C3 cells; MuRIL encoder, CRF, leaf and subhead heads | yes, trained by us from MuRIL | this download (made by `tagger/export_weights.py`; the `<name>.pt` is the weights-only export of C3's `ckpt_8000.pt`) | not in the freeze record (not used for the outputs); the download's sha256 is in `../large_files.tsv` | 0.98 GB (975,571,053 bytes) | ours, for non-commercial research use with attribution (the same training sources as C8L: `NOTICE` section 1); MuRIL is Apache-2.0 |
| `spell_freq/` (adapter/ + head.pt) | the spelling ranker (`RIME_XLIT=freq`, shipped since 2 Dec evening; `frontend/common/spell_freq.py`): IndicXlit's top 16 -> the 6 most frequent -> a LoRA r16 (query, value) on the shared MuRIL-large + an 8-feature frequency MLP; unsure words go to the E4B word fallback | yes, trained by us on MuRIL-large (run final_lora16_large, best step 17,500 of 20,000) | `weights/spell_freq/`: head.pt and adapter_config.json in code.zip (the config with the public MuRIL-large id as its base); adapter_model.safetensors a versioned public S3 object; the frequency table `spelling_ranker/freq_large/data/freq_table.json.gz` (`7af244e7…`) in code.zip | `b42571c52a16df7fda9f13bcb9a332c5b01439bae1b0efb654fe8b6e84fa7f65` (folder digest; the run folder `65515ce6…`) | 6.3 MB + the shared MuRIL-large | ours, for non-commercial research use with attribution (training text includes CC-BY-NC-4.0 Samanantar and rows of unstated licence: `NOTICE` section 1; data: the spelling-ranker dataset) |
| `sense_lora_large_2/` (manifest.json + span_r1, pair_r6) | short-form meanings, the default since 2 Dec evening (`frontend/planner/sense_pair.py`, `RIME_SENSE=lora`): two of L12-large's LoRA adapters (span run 1, pair run 6), the mean of the two, margin 2.413 | yes, adapters trained by us | `weights/sense_lora_large_2/`: 11 small files in code.zip; its 6 files over 1 MB are versioned public S3 objects (`large_files.tsv`). Its manifest's base is `../muril-large-cased`. The trained folder `models/sense_lora_large_2` holds the same two parts as `models/sense_lora_large_a` byte for byte; the shipped copy is `sense_lora_large`'s two parts (public id, no model cards) + its manifest (the same mixed scores on every probe form, job 244730) | `7b414f2f91c1f1fedbfa303c862a52343987715760fe111181c53f186f53bbb9` (folder digest; the trained folder `124375708e…`, its base link not counted) | 76 MB, 17 files + the shared MuRIL-large | adapters and heads ours, for non-commercial research use with attribution (training text includes CC-BY-SA-4.0 rows: `NOTICE` section 1); the base is MuRIL-large, Apache-2.0 |
| `sense_lora_large/` (manifest.json + span_r1-6, pair_r1-6) | short-form meanings L12 on MuRIL-large (the default 2 Dec afternoon; not used for the outputs since the two-adapter reader): twelve LoRA adapters (r16) trained by us on the frozen shared MuRIL-large, seed 4 (the `frontend/experiments/short_sense_pair/` recipe, system L12; span lr 2.5e-4, pair lr 1e-4, 3 epochs; margin 1.680) | yes, adapters trained by us | `weights/sense_lora_large/`: 61 small files in code.zip; the 36 over 1 MB (twelve `adapter_model.safetensors`, tokenizers) are versioned public S3 objects (`large_files.tsv`). Its manifest's base is `../muril-large-cased` (the shared encoder above). Made from the cluster's `models/sense_lora_large_a` by `eval/release/ship_sense_lora.py --public google/muril-large-cased --base ../muril-large-cased --verify` (the public id in place of the training path; peft's model cards left out; every tensor equal; the same mixed scores on every probe form) | not in the freeze record (not used for the outputs); the download's sha256 is in `../large_files.tsv` | 0.46 GB, 97 files + the shared MuRIL-large | adapters and heads ours, for non-commercial research use with attribution (training text includes CC-BY-SA-4.0 rows: `NOTICE` section 1); the base is MuRIL-large, Apache-2.0 |
| `sense_lora/` (manifest.json + base/ + span_r1-6, pair_r1-6) | short-form meanings L12 on MuRIL-base (the default 1-2 Dec; not used for the outputs since L12 on MuRIL-large; `frontend/planner/sense_pair.py`, `RIME_SENSE=lora`): twelve LoRA adapters (r16) trained by us on a frozen MuRIL base, seed 4 (`frontend/experiments/short_sense_pair/`) | yes, adapters trained by us; `base/` is MuRIL base cased unchanged (its `pytorch_model.bin` is the file at `afd9f36c`) | `weights/sense_lora/`: 65 small files in code.zip; the 38 over 1 MB (MuRIL's `pytorch_model.bin`, the twelve `adapter_model.safetensors`, tokenizers) are versioned public S3 objects restored by `python fetch_large_files.py` at code.zip's root (`large_files.tsv`). Made from the trained folder (the study's `p5b_span_5e-4_e3_r{1..6}/best_proto`, `p5b_pair_2e-4_e6_r{1..6}/best_cls`) by `eval/release/ship_sense_lora.py` (the public MuRIL id in place of the training machine's path) | not in the freeze record (not used for the outputs); the download's sha256 is in `../large_files.tsv` | 1.20 GB, 103 files (MuRIL 953 MB + twelve 10.6 MB adapters) | adapters and heads ours, for non-commercial research use with attribution (training text includes CC-BY-SA-4.0 rows: `NOTICE` section 1); `base/` is MuRIL, Apache-2.0 |
| `sense_pair/` (manifest.json + span_r1-3, pair_r1-3) | short-form meanings B, opt-in (`RIME_SENSE=pair`), not used for the outputs: six MuRIL runs fine-tuned by us, seed 4 (`frontend/experiments/short_sense_pair/`) | yes, trained by us from MuRIL | not shipped (the cluster's `$W/short_sense_pair/weights`; the study's `p3_ctxEMArHG_w_r{1,2,3}/best_proto`, `p3_pairM_w_r{1,2,3}/best_cls`) | not in the freeze record (opt-in, not shipped) | 5.75 GB, 49 files | ours, for non-commercial research use with attribution (the contraction set's CC-BY-SA-4.0 rows: `NOTICE` section 1); MuRIL is Apache-2.0 |
| MuRIL base cased | masked-LM for the spelling rerank; L12's base/ (and C3's encoder) | no | `google/muril-base-cased` @ `afd9f36c7923d54e97903922ff1b260d091d202f` (PyTorch files; the TF / Flax weights are left out; a local `REVISION` note names the revision) | `c36f9191a2fa945b9d33e070e5386e2b86f6a9c1276c4d929973dc26d98d9de4` (folder digest) | 0.96 GB, 6 files | Apache-2.0 (HF card, checked 30 Nov) |
| IndicXlit v1.0 | romanised word to native-script candidates | no | `ai4bharat/IndicXlit` v1.0 (the AI4Bharat release, https://github.com/AI4Bharat/IndicXlit/releases/download/v1.0/indicxlit-en-indic-v1.0.zip; not on Hugging Face, so no revision id: the digest identifies it) | `de1588c16641b2383ddd72aae86f1bc061ef8606e606b1ca4483d1853d6d819e` (folder digest) | 0.27 GB, 26 files | MIT (repo LICENSE and the `ai4bharat-transliteration` package, checked 30 Nov) |
| Gemma 4 E4B it | parse-only fallback reader, prompted, no adapter | no | `google/gemma-4-E4B-it` @ `3555bddc93a623db8887dd2e52123facc45ade77` | `f5ad18ac65be9f25017829e37e25222a99defb97fd026b01b1c10cd443290b43` (folder digest) | 16.02 GB, 7 files | Apache-2.0 on the card (the cluster copy's README), which links the Gemma 4 terms (checked 30 Nov) |
| OmniVoice (Part 2's final system) | Part 2 voice: speaks our text and the baseline's | no (Part 2's) | base `k2-fsa/OmniVoice` @ `c5fdb5cc` (with its `audio_tokenizer/`) + Part 2's LoRA adapter (blend-back 0.75) and language prompts, `part2/` large files | adapter `e8ab681ea43b7fbe0326b1aaab3515ecb4d37e2de4dbc2f9752a35721dc5f943` (`adapter_model.safetensors`), prompts `6950233264401d4c681714521ff692cc4cd8cfa774fd8069f3e90e59a3eef861` (`prompts.pt`); every file in `part2/large_files.tsv` | adapter 80.8 MB, prompts 14.7 MB | non-commercial: the base model card says CC-BY-NC; the audio tokenizer folder carries the Boson Higgs Audio 2 Community License |
| Seed-VC (Part 2's final system) | Part 2 voice conversion (donor clips into the enrollee's voice) | no (Part 2's) | Part 2's trained `seedvc/ema-8000.pth` + `config.yml` (base Plachta/Seed-VC @ `257283f9`) | `76f1600788052e8cec4b902c3c895074ad121f2833ca186e9668975ee09c380c` (`ema-8000.pth`), config `70a4260dbaaebe71bc142eabb02d230e808ae9f860febdfe58f026e385f706da` | 412.3 MB | GPL-3.0 (Seed-VC, per Part 2's README) |
| sarvam-m | baseline LLM (Appendix C prompt) | no | `sarvamai/sarvam-m` @ `01534a53c46f2788e392dbb3d994e0fa8f04d3fd` (shards, tokenizer files, chat template) | `557d0efae2cd9bf9be3d5b5995848d7572ecd6ee1ba4328754999692d9e69f48` (folder digest) | 47.16 GB, 16 files | Apache-2.0 (card and `LICENSE.txt` in the cluster copy, checked 30 Nov) |
| Whisper large v3 | automatic measure (ASR) | no | `openai/whisper-large-v3` @ `06f233fe06e710322aca913c1bc4249a0d71fce1` (the safetensors weights; the .bin files are left out) | `f5bd5dffd4015e746f36b27037f9dfb8d2e9d2046c989875bfab23517e4752c6` (folder digest) | 3.09 GB, 13 files | Apache-2.0 (HF card, checked 30 Nov) |
| WavLM base plus sv | automatic measure (speaker similarity) | no | `microsoft/wavlm-base-plus-sv` @ `feb593a6c23c1cc3d9510425c29b0a14d2b07b1e` | `e67f7f50a9acb1763a463d5fad7e87cd07a6038104217e09ee7af9fb36e1d4e1` (folder digest) | 0.40 GB, 3 files | CC BY-SA 3.0: the card has no licence field and points to the UniSpeech repo LICENSE (checked 30 Nov) |

Weights of other teams or of the organizers are not part of this table.

Hashed 1 Dec 2026 (job 225900, `eval/jobs/hash_models.sh`). Every model with a revision id was checked file by file against
that revision's file table in `eval/release/revisions/` (all files of the copy equal the revision's). The tagger row is C3's
(job 234738, 1 Dec). The voice rows are Part 2's own files and hashes (`part2/large_files.tsv`; Part 2's freeze section is the record).

`sarvam-m` is checked file by file against the PS revision: `eval/release/revisions/sarvam-m_01534a53.tsv` holds the sha256 of
every file of `01534a53c46f2788e392dbb3d994e0fa8f04d3fd` (from the Hugging Face API, or hashed from a download at the revision), and
`eval/jobs/hash_models.sh` fails unless every hashed file equals its file in that table (`python -m eval.release.hash_models check`).

Licences: `NOTICE` (at this folder's root) gives the terms of our weights and tables, the Apache-2.0 text for the MuRIL files we
redistribute (`LICENSES/Apache-2.0.txt`), the MIT and CC attributions of the third-party text in the eval sets, and the Higgs
Audio 2 names of the two research duration models. The Indic Open Model License does not reach any Part 3 weight: indic-transcribe
is only the bench's ASR measure (downloaded, not shipped), and no Part 3 weight, table or research model was trained on its output
(the training text is listed in `docs/release/data_manifest_part3.csv`).

## Not shipped

These exist in our experiments and are not in the scored system and not in the download:

- `m_ind`, the earlier tagger (`tagger/mind.py`): a reference only.
- `V2_s1234`, the V1/V2 tagger: its training text included model-written text the rules forbid.
- `out4_1b_r4`, the fallback adapter: same reason. The fallback ships without an adapter.
- the research spelling-ranker adapter of `spelling_ranker/` (`head.py`, `HeadRanker`): not imported by the frontend (the shipped spelling ranker is `spell_freq/` above).

## Layout

```
weights/tagger_lora_large/   (the shipped tagger)
  tagger_lora_large.pt   the adapter: LoRA matrices, LayerNorms / biases, heads; tensors only (150,509,483 bytes; the download above)
  meta.json              variant, encoder id (google/muril-large-cased), label set, the LoRA settings (in git)
  tokenizer.json, tokenizer_config.json, special_tokens_map.json, vocab.txt   the run's tokenizer (in git)
  SHA256SUMS             sha256sum of the six files above (in git)
weights/muril-large-cased/   the shared encoder: config.json, vocab.txt, tokenizer_config.json, special_tokens_map.json, REVISION (in
                         git); model.safetensors (1,011,859,088 bytes, fp16; the download above)
weights/spell_freq/          (the shipped spelling ranker)
  adapter/adapter_config.json, head.pt (in git); adapter/adapter_model.safetensors (6,304,672 bytes; the download above)
weights/sense_lora_large_2/  (the shipped short-form reader: two of L12-large's parts)
  manifest.json          parts span_r1 and pair_r6, the mean, margin 2.413; base = ../muril-large-cased (in git)
  span_r1/, pair_r6/     as in sense_lora_large below
weights/sense_lora_large/    (L12 on MuRIL-large, 2 Dec afternoon)
  manifest.json          L12's parts, heads and margin (1.680); base = ../muril-large-cased (in git)
  span_r1..6/, pair_r1..6/  each: adapter_model.safetensors, tokenizer.json, vocab.txt (download); adapter_config.json, heads.pt,
                         scorer.json, tokenizer_config.json, special_tokens_map.json (in git)
weights/tagger_v7_C8L/   (the tagger 2 Dec afternoon)
  tagger_v7_C8L.pt       state dict only, no optimiser (2,057,446,435 bytes; not in git: the download above)
  meta.json              variant, encoder id (google/muril-large-cased), label set (in git)
  tokenizer.json, tokenizer_config.json, special_tokens_map.json, vocab.txt
                         the tokenizer the run trained with, as the run saved it (in git; V7Tagger reads it from here, see below)
  SHA256SUMS             sha256sum of the six files above (in git)
weights/tagger_v7_C3/   (the tagger until 2 Dec)
  tagger_v7_C3.pt        state dict only, no optimiser (975,571,053 bytes; not in git: the download above)
  meta.json              variant, encoder id, label set; tagger/v7.py reads it beside the .pt (in git)
  SHA256SUMS             sha256sum of the two files above (in git)
weights/sense_lora/      (L12 on MuRIL-base, 1-2 Dec)
  manifest.json          L12's parts, heads and margin (1.361); frontend/planner/sense_pair.py reads it (in git)
  base/                  MuRIL base cased: pytorch_model.bin + vocab.txt from the download, config and tokenizer files in git
  span_r1..6/, pair_r1..6/  each: adapter_model.safetensors, tokenizer.json, vocab.txt (download); adapter_config.json, heads.pt,
                         scorer.json, tokenizer_config.json, special_tokens_map.json (in git)
```

Load the shipped tagger with `tagger.v7.V7Tagger("weights/tagger_lora_large/tagger_lora_large.pt", encoder="weights/muril-large-cased")`
(an adapter: `V7Tagger` wraps a view of the shared base, `shared/encoder_base.py`, with the LoRA settings of meta.json); the jobs do that
by default (`TAGGER_DIR`, `ENCODER`), and the short-form reader from `weights/sense_lora_large_2/` (`SENSE_LORA`) reads the same base, loaded once. Parity:
the export with these files and the training checkpoint with the cluster copy of MuRIL-large give the same labels, attributes and
confidences on all 3,110 eval replies (job 244319); the shipped L12 and the trained folder give the same mixed scores on every
probe form (job 244209). C8L loads as `V7Tagger("weights/tagger_v7_C8L/tagger_v7_C8L.pt", encoder="weights/muril-large-cased")`.
The tokenizer comes from the export folder, not the encoder: C8L trained under
transformers 4.57, which keeps all 197,285 MuRIL ids, while transformers 5 (the eval environment) building the tokenizer from
`vocab.txt` folds the 27 entries that end in a no-break space into their plain twins (`हो` reads as id 120368, `हो\u202f`, not
1162). Loaded from the encoder's `vocab.txt`, the export gave the same labels and attributes on all 3,110 eval replies and other
confidences on 3 of them (confidence feeds no decision); with the run's files it equals the checkpoint exactly (job 242774).
C3 loads the same way with a MuRIL-base folder as its encoder (its export has no tokenizer files; its measurements used the encoder's). The MuRIL-base L12 loads with `SENSE_LORA=weights/sense_lora`. The other models are the public
checkpoints named above, downloaded at the given revision by `python -m eval.release.download_models` (Gemma is gated on the Hub:
accept its licence and `hf auth login` first); `eval/release/hashes/model_hashes.tsv` lists the file hashes it checks them against.
