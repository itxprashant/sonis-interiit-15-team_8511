# 31 — Emotion mode on the shipped generator: an emotion LoRA with the Joint B1 conditioner and planner (EA4B, EA4H)

**In the final pipeline: no.** This is the optional emotion direction of Part 2. No submitted output uses it, and
`scripts/run_inference.sh` does not call it. Its weights are in S3 (section "Weights") so that it can be loaded and
the numbers below re-measured.

## What it is
One OmniVoice generator that reads a sentence in the enrolled voice with a requested emotion tag: `neutral`, `happy`,
`angry` or `sad`. It has four parts.
1. **The generator.** OmniVoice plus a LoRA merged into it, plus per-language soft prompts. The E-runs used Part 2's
   **shipped generator**: the final adapter (`large/weights/omnivoice_lora`, a_gop checkpoint 30000) merged at
   blend-back 0.75, with its per-language soft prompts (scaled by 0.75 on the deep layers by the loader,
   `code/e_runs/dx_e_load.py`). The adapter and prompts are the submitted system's own files.
2. **The Joint B1 conditioner** (`code/joint/control3c.py`). Each emotion has a vector added at the language-end token
   and a second vector added at every target audio frame. It also adds a pitch / loudness plan, when one is given, at
   every target frame. It hooks into OmniVoice's LLM.
3. **The prosody planner** (`code/planner/prosody_planner.py`). From the text (features of a frozen gemma-3-270m-it),
   the tag and the enrollment's pitch / loudness / tilt statistics, it predicts a 64-point plan of pitch, loudness, tilt
   and tempo. It is used only in **predicted** mode; **tag** mode conditions on the tag alone.
4. **An emotion LoRA** (r 16, alpha 32, on q / k / v / o; this folder's training). It is merged into the generator at
   scale 1.0, as trained.

The conditioner and the planner start from the team's Joint B1 emotion TTS (folder 26), stage-2 export
(`weights/joint_b1_stage2.pt`). The E-runs retrain them together with the LoRA; their trained weights are in each delta
file.

| id | delta (weights) | mode | what differs |
|---|---|---|---|
| **EA4BP_100** | `weights/ea4b_delta.pt` | predicted (tag + planned prosody) | E4 recipe with target 0.4, then 2,000 more updates with the word cross-entropy x2.5 |
| **EA4H_100** | `weights/ea4h_delta.pt` | tag | E4 recipe with the higher emotion target 0.5 |

Name: `E` = the E runs, `A` = on a_gop (the shipped generator), `4` = the E4 recipe, `B` / `H` = the variant above,
`P` = predicted mode, `_100` = LoRA merged at 100 %.

## How it was trained (records: `results/records/`)
1. **Joint B1 stage 2** (`code/joint/`). The team's emotion TTS was trained jointly with its planner for 2 epochs
   (21,232 updates) on 42,462 rows from 291 speakers:

   | corpus | language | neutral | happy | angry | sad |
   |---|---|---|---|---|---|
   | ESD | en | 1,917 | 1,922 | 1,920 | 1,926 |
   | CREMA-D | en | 593 | 708 | 415 | 707 |
   | LibriTTS-R | en | 3,990 | | | |
   | Rasa | hi | 7,756 | 1,315 | 640 | 1,202 |
   | Rasa | ta | 8,894 | 3,574 | 2,079 | 2,904 |

   The export (`joint_b1_stage2.pt`, sha256 `df8f7d55…`) is the one named in the E-runs' `init_sha`.
2. **E1 stage** (`ea1`, `code/e_runs/dx_nb_chain.sh` stage 1). The LoRA, conditioner and planner were trained on top of
   the FROZEN shipped generator, starting from the Joint's conditioner and planner. Each epoch covered the whole data:
   - every emotional row of the Joint data once per epoch (Hindi twice), plus the paired neutral rows, capped;
   - all many-voice neutral rows of `data2`: 14,158 rows, of which the Bhojpuri rows were left out (`no_bho`), so 8,945
     were used. They are IndicVoices, IndicVoices-R, Kathbath and Vaani for Hindi and Tamil, and Svarah and
     IndicTTS-English for English (`results/records/data2_COUNTS.md`);
   - the neutral rows are pinned to the frozen generator by a KL term (weight 1.0), so that the default reading cannot
     drift;
   - emotion cross-entropy weight 2.5, tag-only share 0.7, no speaker loss;
   - a 2-epoch cosine schedule, of which only the epoch-1 delta is used.
3. **E4 stage** (`code/e_runs/dx_e_train.py` with `dx_e4_critic.py` and `dx_speaker_loss.py`). 2,000 updates of 16 rows
   on 4 GPUs, seed 20261130:
   - each batch holds 8 acted emotional rows, 4 neutral anchor rows (neutral tag, no plan) and 4 "voice-only" rows;
   - a voice-only row is a neutral recording of a many-voice speaker with a random emotion requested. Its rendered audio
     is scored for voice similarity (speaker loss: ECAPA 2.0 + WavLM-SV 2.0) and by the emotion critic for the requested
     emotion (emotion loss 2.0, margin 0.05, contrast 0.5, critic target 0.4 or 0.5);
   - plan weight 0.25 and tag-only share 0.5;
   - learning rates: LoRA 1e-4, conditioner 3e-5, planner 3e-5;
   - the rows of the read-panel speakers are dropped from the voice-only rows.

   The two variants:
   - EA4H: E1 epoch 1 -> E4 with target 0.5 and word cross-entropy 0.2.
   - EA4B: E1 epoch 1 -> E4 with target 0.4 (`ea4`) -> 2,000 more updates with word cross-entropy 0.5.
4. **Emotion guidance** (`code/e_runs/dx_emoguide.py`, optional, inference only). This pushes the decoding
   log-probabilities away from the neutral-tag pass by g. The systems here use g = 0; g = 1 and g = 2 are in the table.

## Results (automatic; no listening test; full tables in `RESULTS.md`)
The panel has 72 pairs: 36 sentences in en / hi / ta, each read by 2 of 24 enrollees, mostly cross-lingual. 54 pairs
request happy, angry or sad and 18 request neutral. Two emotion measures are reported. The **judge** is the team's
emotion judge, which the E4 stage trains against. **emotion2vec+** is emotion2vec+ large's own head, an independent check
that was not trained on our data and not used in training.

The deltas on the shipped generator (`a_gop`), on the 54 emotional pairs:

| system | WavLM-SV | ECAPA | CER | judge (requested) | emotion2vec+ p(requested) | emotion2vec+ top = requested |
|---|---|---|---|---|---|---|
| zero-shot OmniVoice (panel reference) | 0.969 | 0.750 | 0.040 | 0.121 | 0.169 | 16.7 % |
| **EA4BP_100** (predicted mode) | 0.956 | 0.707 | 0.033 | 0.412 | 0.511 | 50.0 % |
| **EA4H_100** (tag mode) | 0.966 | 0.749 | 0.030 | 0.252 | 0.284 | 27.8 % |

Paired against zero-shot on the same 54 pairs, mean [95 % CI]:

| system | emotion2vec+ top = requested | judge | ECAPA | WavLM-SV | CER |
|---|---|---|---|---|---|
| EA4BP_100 | +33 pts [+20, +46] | +0.291 [+0.238, +0.350] | -0.042 [-0.076, -0.008] | -0.013 [-0.022, -0.005] | -0.007 [-0.017, +0.002] |
| EA4H_100 | +11 pts [0, +22] | +0.132 [+0.107, +0.156] | -0.000 [-0.020, +0.021] | -0.003 [-0.007, +0.001] | -0.009 [-0.023, +0.002] |

- **The emotion is heard by an independent recogniser, not only by the training judge.** With EA4BP, emotion2vec+ names
  the requested emotion in half of the pairs (zero-shot: one in six). The rates by language are en 61 %, hi 44 %,
  ta 44 %; zero-shot gets 28 %, 17 % and 6 %. EA4H is milder.
- **Words.** CER is not worse than zero-shot for either system.
- **Voice.** EA4BP costs some voice similarity (ECAPA -0.04). EA4H keeps the voice at the zero-shot level.
- **Neutral tag (18 pairs).** Both systems read with a higher ECAPA than zero-shot: +0.047 [+0.026, +0.070] and
  +0.041 [+0.021, +0.063]. EA4BP's neutral CER is higher: +0.030 [+0.007, +0.058].
- **Guidance** (measured on c3 only). Emotion guidance g = 1 or 2 raises the emotion2vec+ hit rate to 78 % or 85 %
  (EA4BP), but costs much more voice: ECAPA -0.12 or -0.16.
- **The benchmark as run (c3).** On c3 the deltas give the numbers first reported: EA4BP 0.717 / 0.403 / 2.6 % and
  EA4H 0.747 / 0.251 / 3.1 % (ECAPA / judge / CER). On the shipped generator, the voice, CER and judge differences
  on the emotional rows are all within ±0.01. EA4BP is slightly lower in ECAPA (-0.009 [-0.019, -0.000]) and higher in
  CER (+0.007 [+0.001, +0.014]). The emotion2vec+ hit rates differ by -4 and -2 points, which is not significant.

## Caveats
- **The first benchmark ran these deltas on the wrong generator.** The benchmark jobs loaded each delta with an older
  loader (`load_c3_joint` before 2 Dec), which always used the round-3 c3 generator (OmniVoice + the c3 50k adapter)
  and ignored the base recorded in the delta. Re-running that code reproduced its audio bit for bit (3 of 3 clips). The
  deltas were trained on the shipped generator (a_gop), so this folder re-measured them there; all 72 renders differ
  from the benchmark's. The loader in `code/e_runs/dx_e_load.py` is the corrected one: it reads the base from the delta.
- **The judge is not independent.** The E4 stage optimises the judge's score of the requested emotion, so the judge
  column overstates what a listener hears. That is why emotion2vec+ was added. It is a different model, but still an
  automatic one.
- **No listening test of these systems.** The team's earlier emotion attempt (folder 26) was rejected after listening.
- **Small panel.** 54 emotional and 18 neutral pairs from 24 enrollees. The neutral-tag rows in particular are few.
- **The reference is zero-shot OmniVoice, not the shipped generator alone.** The shipped generator without the emotion
  parts was not rendered on this panel, so the voice cost against the submitted system is not measured here.
- **Panel speakers in training.** `data2` excludes the panel's sentences, clip ids and speakers
  (`results/records/data2_COUNTS.md`, "Excluded as benchmark material"). The team's overlap check (not re-run here)
  found that the E1 stage saw 38 training speakers of a different panel, the Hindi / Tamil read panel. The E4 stage
  drops them.
- **Languages.** Trained and measured on Hindi, Tamil and English only. Bhojpuri should be read without the emotion
  mode.
- **Loudness.** OmniVoice normalises the prompt and output loudness, so emotion is carried by pitch, timing and timbre,
  not by level.

## Weights (S3, listed in the root `large_files.tsv`)
Fetch them with `python fetch_large_files.py --only part2/experiments/31_emotion_lora_ea4/`, run from the repository
root. `setup_all.sh` does not fetch them.

| file | bytes | what |
|---|---|---|
| `weights/ea4b_delta.pt` | 45,580,265 | EA4B: the emotion LoRA (224 tensors) and the trained conditioner and planner (120 tensors), 11.4 M parameters |
| `weights/ea4h_delta.pt` | 45,580,201 | EA4H: the same layout |
| `weights/joint_b1_stage2.pt` | 2,477,536,687 | the Joint B1 stage-2 export (generator, conditioner, planner, enrollment norm), sha256 `df8f7d55…` = the `init_sha` in both deltas |

Notes on the files:
- The two deltas are the benchmarked `delta_ep1.pt` files, saved again with the three paths in their `signature`
  replaced:
  - `e.base` -> `part2/large/weights/omnivoice_lora`;
  - the delta each run started from -> its run name;
  - the overlap list -> its file name.

  Every tensor is identical to the cluster file (checked tensor by tensor).
- At load time the generator weights in the Joint export are replaced by the shipped generator's. Its conditioner and
  planner are replaced by the delta's.
- **Also needed:**
  - Part 2's own weights (`cd part2 && python fetch_large_files.py`): `large/weights/omnivoice_lora`, the generator;
  - OmniVoice (`scripts/download.sh`);
  - `google/gemma-3-270m-it` at revision `ac82b4e8`, a gated download under the Gemma Terms of Use;
  - the RMVPE pitch model `rmvpe.pt` (sha256 `6d62215f…`).
- **Only for the panel:** whisper-large-v3, wavlm-base-plus-sv and spkrec-ecapa-voxceleb, plus wavlm-large with the
  judge heads. The judge heads (`delivery_heads.npz`) are not shipped.

## How to load and generate
`code/` is the original code, copied with paths and names replaced, not rewritten. `<ROOT>` = the project folder on the
cluster and `P2_TRAIN` = the Part 2 training code (`code/part2_codebook_train/`). The code does not run from this
repository as is. To run it:
- Set `PYTHONPATH` in the order of `code/analysis/job_panel.sh`: `code/eval`, `code/e_runs`, `code/joint`,
  `code/planner`, then `code/part2_codebook_train`.
- Point `<ROOT>` at a folder that holds `models/` (omnivoice, gemma-3-270m-it, ...) and the RMVPE file.
- Point `J / "stage2/model.pt"` in `dx_e_load.py` at `weights/joint_b1_stage2.pt`.

```python
import os
os.environ.update(PLANNER_EMOTIONS="neutral,happy,angry,sad", PLANNER_GRID="64", PLANNER_ENCODER="gemma-3-270m-it",
                  FRAME_TAG_NORM="1.0", B1_JOINT_REF_CACHE="<a writable folder>")
os.environ.pop("NO_FRAME_TAG", None); os.environ.pop("B1_SPLIT_MLP", None)
import torch
from dx_e_load import load_e
model = load_e("part2/experiments/31_emotion_lora_ea4/weights/ea4b_delta.pt", 1.0)   # EA4H: ea4h_delta.pt
# the generator folder comes from the delta's signature (part2/large/weights/omnivoice_lora, from the repository root)
y = model.generate_from_text(text, lang, emotion, enroll_wav, enroll_text, seed, mode="predicted")   # EA4H: mode="tag"
# y: 24 kHz waveform. The panel skips a render shorter than 4,800 samples or not finite (none occurred here).
```

`generate_from_text` prepares the inputs the same way as the panel loop (`code/eval/dx_neutral_panel.py`). The panel
generates from the denoised enrollment, with its Whisper transcript as `enroll_text`, and scores similarity against the
raw enrollment. Emotion guidance: `from dx_emoguide import attach; attach(model, g)` after loading (not used by the two
systems).

To reproduce the tables:
1. Run `code/analysis/job_panel.sh` (one GPU, about 20 min per system) with:
   - `DX_SCRIPT=dx_neutral_panel.py`, `DX_EMO=1`, `DX_WORLD=1`;
   - `DX_MODE=predicted` (EA4BP) or `tag` (EA4H);
   - `DX_SYSTEMS=EA4BP_100=ec3:<delta>:1.0`, and the same for EA4H.
2. Score the audio with `code/analysis/e2v_score.py`.
3. Build the table with `code/analysis/build_per_clip.py`, then print it with `summarise.py`.

## Licences
- **What the weights are released under.**
  - All three files derive from the OmniVoice weights, so they are released under CC-BY-NC: non-commercial use only.
  - The deltas modify the shipped generator, which is a Derivative under the Indic Open Model License v1.0 (see
    `../../NOTICE` §1), so they are also made available under that licence.
  - Under the Boson Higgs Audio 2 Community License (§1.b.i) their names start with "Higgs Audio 2":
    - "Higgs Audio 2 Emotion LoRA EA4B" (`ea4b_delta.pt`);
    - "Higgs Audio 2 Emotion LoRA EA4H" (`ea4h_delta.pt`);
    - "Higgs Audio 2 Joint B1 Emotion Model" (`joint_b1_stage2.pt`).
- **Training data.**
  - ESD: research use only, per the dataset's README; cite Zhou et al., ICASSP 2021 and Speech Communication 2022.
  - CREMA-D: ODbL-1.0 for the database, DbCL-1.0 for the contents.
  - Rasa, LibriTTS-R, IndicVoices, IndicVoices-R, Kathbath, Vaani and Svarah: CC-BY-4.0.
  - IndicTTS-English: the Indic TTS licence, whose notice is in `../../NOTICE` §4.

  All are listed in `../../data_manifest.csv`.
- **Models used but not shipped.**
  - gemma-3-270m-it: the planner's frozen text encoder, under the Gemma Terms of Use.
  - emotion2vec+: scoring only, under FunASR's model licence.

`../../NOTICE` §6 repeats these notices.

## Files
- `code/e_runs/`: the E-run training and loading code.
  - `dx_e_train.py` is the trainer; `dx_e4_critic.py` and `dx_speaker_loss.py` are the E4 losses; `dx_emoguide.py` is
    the emotion guidance; `dx_e_load.py` is the loader; `b1_joint_model.py` holds the Joint model as used by the E runs.
  - The launch scripts are `dx_nb_chain.sh` (E1 -> E4 on one base), `dx_nb_variant.sh` (EA4H) and `dx_e4b_submit.sh`
    (the EA4B continuation), plus their job script `job_dx_e.sh`.
  - `dx_e_train.py` can import `dx_seedvc_diff` for an option these runs did not use (`svc` off); that file is not
    included.
- `code/joint/`: Joint B1 stage-2 training (data, trainer, evaluation, conditioner `control3c.py`).
- `code/planner/`: the prosody planner and the pitch / plan helpers it imports.
- `code/eval/`: the panel (`dx_neutral_panel.py`, the benchmark's copy, which reads `DX_MODE`), the emotion judge, and
  the modules they import.
- `code/part2_codebook_train/`: the Part 2 training modules the loader imports (soft prompts, adapter blend-back).
- `code/analysis/`: this folder's re-run, emotion2vec+ scoring and table scripts.
- `results/per_clip.csv`: one row per system and pair (720 rows: 648 distinct; the 72 zero-shot `plain_omnivoice` rows appear twice, identical, and `summarise.py` drops the duplicates): measures, the audio's sha256, and both emotion
  measures.
- `results/records/`: the run records.
  - `done.json` of ea4, ea4b and ea4h. ea1 has none: its job was stopped once its epoch-1 delta existed.
  - `curves.json` of ea1, ea4, ea4b and ea4h, and of the Joint stage 2.
  - `data2_COUNTS.md`, `data2_done.json` and `joint_data.json`.
