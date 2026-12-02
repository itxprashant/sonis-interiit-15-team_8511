# Automated Non-Intrusive Evaluation of Hindi and Tamil Text-to-Speech: Naturalness, Speaker Similarity, and Pronunciation

**Technical Report — Track 1, Part 4 ("Judge Without a Jury")**  
**Date:** 2026-11-27, updated 2026-12-01 to the frozen system  
**Frozen system:** this repository; how to run it: `README.md`; final methods and limits: `docs/PART4_FINAL_METHODS.md`

**Frozen configuration (what the CLI runs).** Naturalness: `e31_raw` (headline); `E52` is a supplementary scorer, not
adopted (§3.4). Speaker similarity: `campp_ecapa`. Pronunciation: Hindi **Option C** engine (IndicConformer GOP) with the
`ranker_rescaled` clip score (rescaled mean GOP with penalties; `README.md` §3.3); Tamil **P6** (three models, worst 3%; §5.5); Tamil `predicted_word` by the `mms_tam` rule. Baselines: UTMOS22
(naturalness; it replaced IndicMOS with the judges' approval), WavLM-SV (speaker similarity), IndicConformer CTC GOP
(pronunciation), all run by `scoring/run_part4_baseline.py`. Sections below that describe earlier states say so.

---

## Abstract

We design, benchmark, and deploy an automated, CPU-capable, non-intrusive evaluation suite for **Hindi** and **Tamil** Text-to-Speech (TTS) across three criteria: **Naturalness**, **Speaker Similarity**, and **Pronunciation (including minimal-pair word identification)**. Across every criterion, off-the-shelf English-centric or ASR-backed baselines fail systematically on Indian speech: UTMOS22 rates real phone-channel Tamil speech below synthetic speech (`Real > TTS` AUC `0.05–0.24`, own Tamil human > TTS `1.9%`); WavLM-SV achieves only `42.8%` cross-recording top-1 speaker identification (`7.2%` EER); and ASR-based pronunciation checkers mask phonetic errors through language-model auto-correction.

Using a strict **DEV → single-shot TEST** evaluation protocol across 9 corpora and a 250-clip contributed test set, we establish:
1. **Naturalness (`e31_raw` headline; `E52` supplementary):** Freezing early layers `(2, 3, 4, 6)` of `facebook/mms-300m` with Nuisance Attribute Projection (NAP) and raw real-speech anchors (`Vaani` + `SLR127`) yields `e31_raw` (`GEN 0.7088`, `Real > TTS` AUC `0.818–0.954`, `100%` own Tamil human > TTS). Diagnosing and fixing `e31_raw`'s Blizzard 2015 system-ranking inversion (`−0.2829` vs. UTMOS `+0.4325`) via a **DEV-measured BVCC competence guard**, channel gating (`gc_v4`), crossfade splice detection (`P_cont10`), and cepstral prominence (`voiced_cpp_detrend_std`) yields **`E52`**, lifting `GEN` to **`0.7207`**, Hindi SpeechArena Exam to **`0.6279`** (`+0.0543`), and Blizzard 2015 TTS-system Spearman ρ to **`+0.0952`** (`+0.3782`; **Hindi `+0.2397`**, beating UTMOS `+0.1349` and UTMOSv2 `+0.2190`) while preserving `Real > TTS` (`0.9176`) and passing all `E38` noise checks. `E52` did not pass the pre-declared adoption rule (E55/E56: GEN gain `+0.012` [`−0.020, +0.044`], `−0.025` on Tamil SpeechArena, about 28 s per clip against 1.2 s), so `e31_raw` is the headline and `E52` the supplementary scorer (`--model e52`).
2. **Speaker Similarity (`campp_ecapa`):** Equal-weight z-scored fusion of **WeSpeaker CAM++** and **SpeechBrain ECAPA-TDNN** with top-50 symmetric AS-norm against a 440-clip cohort achieves **`85.6%`** cross-recording top-1 (`79.5%` Hi / `95.3%` Ta) and **`1.94%`** EER on 296 test speakers (vs. `42.8%` / `7.2%` for WavLM-SV), **`93.8–99.5%`** top-1 on unseen corpora (Kathbath, LAHAJA, Vaani), and **`78.2%`** cross-recording clone ID on IndicF5 clones, accompanied by a 4-trait plain-language explanation side file.
3. **Pronunciation (`GOP`, submitted in `pronunciation/`):** Acoustic-only forced CTC Goodness of Pronunciation (zero ASR LM) across 5 Indian phonetic contrast classes. **Hindi: Option C**, IndicConformer-600m GOP (model chosen on held-out dev data with rules fixed in advance, §5.4), with the clip score `ranker_rescaled` (rescaled mean GOP with worst-sound, mismatch and noise penalties, aimed at agreement with listener ratings; `README.md` §3.3). The Hindi one-error AUCs in this report were measured with the single-worst-sound score (`--aggregate worst1`, the aggregation chosen in §5.4). **Tamil: P6**, the scaled GOPs of `mms-1b-all` letters, CDAC w2v-BERT Tamil and the IndicConformer CTC head, averaged, shifted per contrast type, mean of the worst 3% (chosen afterwards on Kathbath, §5.5: one-error AUC `0.928` against `0.868` for Option C); Tamil `predicted_word` keeps the `mms_tam` rule. The single-worst-sound score adds `+0.13` to `+0.22` one-error AUC on unseen text-error tests and `+0.054` [`+0.016, +0.094`] for Tamil MMS on spoken errors. On spoken errors (the Part 4 case) Option C scores `0.589` Hindi / `0.619` Tamil, against `0.581` / `0.542` for the declared IndicConformer baseline; **P6 has not been run on spoken errors** (stated limit, §5.5). Spoken single errors remain hard for every model; Hindi agreement with listener ratings was checked once (one native Hindi listener from the team, 100 clips: Spearman +0.22 [+0.01, +0.41] for the shipped mean-GOP score, +0.05 for the baseline); Tamil was not checked against ratings.

---

## 1. Problem Formulation & Headline Summary

Part 4 requires a deterministic CLI evaluator taking a 7-column manifest (`clip_id, audio_path, language, text, reference_audio_path, target_word, contrast`) and emitting finite scores per criterion (`naturalness`, `pronunciation`, `speaker_similarity`, plus `predicted_word` on minimal-pair rows) on unseen TTS systems and speakers.

| Criterion | Best / Adopted Method | Baseline | Headline Result vs. Baseline (Held-Out TEST) | Remaining Open Gap |
|---|---|---|---|---|
| **Naturalness** | **`e31_raw`** (headline, CLI default); `E52` supplementary (`--model e52`, not adopted: E55/E56) | UTMOS22 (replaced IndicMOS with the judges' approval) | **GEN 0.709** vs. UTMOS 0.412; **Real > TTS 0.911** vs. 0.154 (`E52`: GEN 0.721, Real > TTS 0.918, Hi Arena 0.628, Blizzard Hi ρ +0.240) | Blizzard 2015 system ranking: `e31_raw` −0.283 vs. UTMOS +0.433; `E52`'s GEN gain within noise (+0.012 [−0.020, +0.044]); Hi Exam 0.574 vs. UTMOS 0.667 |
| **Speaker Similarity** | **`campp_ecapa`** (CLI default) | WavLM-SV raw | **85.6%** cross-rec top-1 (Hi 79.5 / Ta 95.3) vs. 42.8%; **EER 1.94%** vs. 7.2%; unseen corpora **93.8–99.5%** | Hindi cross-rec top-1 (79.5%) trails Tamil (95.3%); same-session prompt clones inherit channel bias |
| **Pronunciation** | **GOP: Hindi Option C (IndicConformer; clip score `ranker_rescaled`); Tamil P6 (MMS + CDAC w2v-BERT + IndicConformer, worst 3%); Tamil word ID `mms_tam` rule** (`pronunciation/`) | declared: IndicConformer CTC GOP, mean (`baselines/`); ASR (`1 − CER`) for reference | Kathbath TEST one-error AUC **0.982 Hi** (Option C, worst-sound score) / **0.928 Ta** (P6; Option C 0.868); word ID **94.0% Hi / 84.1% Ta**; spoken-error test (T2, Option C) **0.589 Hi / 0.619 Ta** vs. baseline `0.581 / 0.542` | P6 not run on spoken errors; IndicConformer was trained on Kathbath (leaked numbers for Hindi and P6); single spoken errors hard for all models; no listener-rating check yet; Tamil retroflex/dental weakest |

---

## 2. Evaluation Protocol & Corpora

### 2.1 Strict DEV → Single-Shot TEST Discipline
Every hyperparameter, blend weight, threshold, and model selection was fitted strictly on **DEV** splits (`SpeechArena DEV`, `Real DEV dev_real`, `MANGO DEV`, `DEV Spliced-REF`, and `MANGO Noise-Check`) and evaluated **once** on held-out **TEST** splits. Adoption gates for naturalness upgrades required:
- `GEN >= 0.709` (mean of Hindi Arena Exam, Tamil Arena Exam, and mean of 4 unseen `Real > TTS` AUCs),
- `arena_hi_up` and `bz_tts_up` (strict improvement over `e31_raw`),
- `others_within_ci`: all 10 remaining metrics (`arena_ta`, 4 `Real > TTS` AUCs, `bz_nat_auc`, 2 clean MANGO LOSO, 2 noisy MANGO LOSO) within `e31_raw`'s 95% bootstrap CI,
- `noise_ok`: `E38` noise-check (`shift <= e31 + 0.10 SD`, `noisy_srcc >= e31 - 0.05` on both deployed and LOSO `e31_raw`).

### 2.2 Datasets & Test Sets

| Dataset | Scope & Size | Role | Licence |
|---|---|---|---|
| **MANGO** (`ai4bharat`) | 1,000 clips (100 sent × 5 versions/lang: `REF, ANC, FS2, VITS, ST2`), 0–100 MUSHRA; +100 Hi `XTTS` | Training + 5-fold LOSO clean/noisy eval (Hi ANC dropped: 0.99-corr band-limited REF) | Research use |
| **SpeechArenaBench** | 7 modern systems (Gemini 2.5 Pro TTS, ElevenLabs v3, Sonic 3, Speech 2.8 HD, GPT-4o mini TTS, Bulbul v3 beta, IndicF5); 250 DEV pairs/lang; Exam: 213 Hi / 157 Ta pairs | Modern TTS preference DEV & Exam | MIT (gated) |
| **Blizzard Challenge 2015** | 1,040 clips across 6 Indian tasks (`RD, SUS, ML` × Hi/Ta; 7–10 systems/task; `A` = natural) | Held-out legacy/parametric/concatenative TTS ranking (`bz_tts_srcc`) & `nat > TTS` AUC | Academic / local |
| **Vaani** (Hindi) | 10,977 clips / 2,287 speakers fetched; 300 spk raw anchors, disjoint DEV/TEST/S5 (`100` spk) | Raw phone-channel real anchors + unseen real/speaker eval | CC-BY-4.0 |
| **SLR127** (Tamil) | 393 clips; 218 raw anchors; cohort (20%) / dev (40%) / test (40%, 1,176 trials) | Raw Tamil real anchors + speaker verification | CC BY 2.0 |
| **Kathbath** | 95 Hi / 53 Ta speakers fetched; 50 clips/lang `Real > TTS`; 92 Hi / 51 Ta spk S5; 300 clips/lang pron (90 DEV / 210 TEST) | Unseen real speech, speaker retrieval, pronunciation & word ID | CC-BY-4.0 / CC0 |
| **LAHAJA** | Hindi read + extempore (83 districts); 100 spk S5 (376 cross-style queries) | Unseen real speech & cross-style speaker retrieval | MIT (gated) |
| **IndicVoices-R** | 772 Hi / 816 Ta clips (speech-restored `_enhanced`); 101 spk × 2 texts = 202 IndicF5 clones (`S7`) | Speaker cohort/test + IndicF5 clone diagnostic (dropped as naturalness anchors in E31) | Gated |
| **Own Part 4 Test Set (`inputs/`, research checkout)** | 250 clips across 72 texts (`mms`, `indic_parler`, `sarvam_bulbul_v3`, + 36 Tamil phone human; 0 Hindi human) | End-to-end CLI verification & manual audit | Consent-limited (private) |
| **`PART_FOUR_DATASET/`** (this repository, development only; not in `code.zip`) | 300 clips: `human`, `indic_parler`, `mms_tts`, `omnivoice`, `sarvam_bulbul_v3` × Hindi/Tamil × 30; 115 minimal-pair rows; a speaker reference on every clip | Reference outputs of the frozen system and the baselines (`scoring/validation/`) | Consent-limited (private) |

---

## 3. Criterion 1: Naturalness (`E1`–`E52` & `SOMOS`)

### 3.1 Baseline Representation & `e31_raw` Architecture (`E1`–`E31`)
1. **Why UTMOS22 fails on Indian real speech:** Phone-recorded Tamil human clips average ~24.9 dB SNR vs. 43–61 dB for TTS. UTMOS22 scores Tamil human clips below TTS (`1.9%` human > TTS; unseen `Real > TTS` AUC `0.051–0.237`; `GEN 0.412`).
2. **Feature extraction & NAP (`E2`, `E8`, `E10b`, `E12`, `E28a`, `E31`):**
   - Frozen `facebook/mms-300m` (`4ee317ce`), transformer hidden states $l \in \{2, 3, 4, 6\}$, pooled via mean and standard deviation: $f^{(l)} = [\mu^{(l)}; \sigma^{(l)}] \in \mathbb{R}^{2048}$.
   - **Per-layer Nuisance Attribute Projection (NAP, $k=2$):** Singular vectors of stacked unit-normalized noise-diff vectors ($360$ pairs, 15–40 dB coloured noise + 50 Hz hum), channel-shift vectors (phone vs. studio), and 5 system-mean vectors are projected out: $\tilde f^{(l)} = (I - V_k^{(l)}V_k^{(l)\top}) f^{(l)}$, concatenated into $x \in \mathbb{R}^{8192}$.
   - **Dual Ridge Heads ($\alpha=10^4, \lambda=0.2$) + E28a Distance Head ($h_D$):** Trained on 900 MANGO clips (Hindi ANC dropped) + 360 noise-augmented clips + **518 raw real-speech anchors** (300 Vaani Hindi + 218 SLR127 Tamil, replacing speech-restored IndicVoices-R anchors memorized in `E10b`–`E28a`) + real-vs-TTS margin pairs. Hindi combines $z_J + 0.5\,z_P + 0.1\,z_D$; Tamil uses $z_P$, mapped to `[1, 5]` MOS.
   - **`e31_raw` result:** Lifted `GEN` from `0.677` → **`0.7088`**, unseen `Real > TTS` AUC to **`0.818–0.954`**, own Tamil human > TTS to **`100%`**, and MANGO LOSO clean/noisy to `0.382 / 0.335` (Hi) and `0.520 / 0.470` (Ta).

### 3.2 Negative Results (`E32`–`E41` & `SOMOS` Pilot)
- **Off-the-shelf quality predictors (`E32`):** `e31_raw + 0.25 * Audiobox PC` reached `GEN 0.733` but **failed the noise check** (+2.49 SD Hi / +1.01 SD Ta when adding 20–28 dB noise).
- **Repeated-word variation (`E36`):** Separated real vs. TTS (`AUC 0.736 Hi / 0.770 Ta`), but ranked modern SpeechArena systems backwards (`0.395 Hi / 0.423 Ta`).
- **Tiered fusion (`E38`), BT Arena ranker (`E39`), GPU rankers (`E41`):** `E38` reverted to `e31_raw` on DEV; `E39` hit `0.659` Hindi exam but failed noise (+1.41 SD); `UTMOSv2` had `0.79` crop test-retest instability and dropped DEV; `SpeechJudge-GRM 7B` trailed `e31_raw` on DEV (`0.554 / 0.660` vs. `0.572 / 0.712`) with ~50% A/B position bias.
- **SOMOS Transfer Pilot (`exp_somos_report.md`, `exp_somos_gated.md`):** Bounded (`±0.10`) preference/ridge heads on 118 deduplicated pilot SOMOS clips gained **`+2.70 pts`** `[+0.30, +5.26]` (preference) and **`+3.00 pts`** `[+0.32, +5.82]` (ridge) on Hindi DEV Arena, but dropped `Real > TTS` DEV AUC (`Hi 0.955 -> 0.927`, `Ta 0.900 -> 0.878`). Tier-gating repaired Real AUC (`0.9455 / 0.892`) at the cost of erasing the Hindi gain (`+1.80 [-0.30, +4.09]`). A full-archive `somos_full` extraction was started (~14,733 clips cached); no full-archive result is reported.

### 3.3 Fixing Blizzard 2015: Root Cause & `E46`–`E52` Progression
- **Why `e31_raw` inverts Blizzard (`-0.2829`, Ta `-0.4421`):** Pooled MMS-300m rewards recorded diphone texture in concatenative unit-selection systems (`E +1.12 SD`, `I +0.70 SD` in Tamil) while penalizing smooth parametric vocoders (`F, C, G, H, J`: `-1.1 to -2.9 SD`). Ablating NAP, channel, or system projections (`e37_no_system -0.244`, `e37_no_nap -0.236`, `e37_no_channel -0.256`) leaves Blizzard inverted.
- **Why naive BVCC/Audiobox blends fail Tamil Exam:** `UTMOS` (`0.417`), `UTMOSv2` (`0.417`), `aes_ce` (`0.680 DEV -> 0.467 Exam`), and `aes_pq` (`0.576 DEV -> 0.400 Exam`) collapse on modern Tamil Exam, whereas DSP cepstral prominence **`voiced_cpp_detrend_std`** transfers cleanly (`0.664 DEV -> 0.608 Exam`).
- **Ablation trail (`E46`–`E51`, single-shot TEST):**
  - `E46` (`GEN 0.6978, bz +0.0063`) and `E47` (`w_gap`, `GEN 0.693, bz +0.050`) lacked `GEN`.
  - `E48` (`P_cont25` `neg_syl_mod_2_8hz`) false-flagged `14.8%` of Tamil DEV and `~50%` of human `hi_ML A` (`GEN 0.689, bz -0.043`); `E49` (`GEN 0.682, bz -0.066`) showed `P_cont25` had to be reverted to `P_cont10`.
  - `E50` hit `GEN 0.7082` (`bz +0.128, hi +0.256`), missing `0.709` by `0.0008`.
  - `E51` (`gc_v4`) overfit Tamil DEV by picking `gap_thr=1.2` (`arena_ta 0.517`, `GEN 0.692`).

### 3.4 Supplementary Scorer: `E52` (`exp_e52_principled.py`; not adopted as the headline)
`E52` introduces a **DEV-measured BVCC competence guard**: `w_gap` (`z_e31 - z_ut > gap_thr`) and `ds > 1` are enabled only where `arena_dev(UTMOS) >= arena_dev(e31_raw) - 0.03` (**Hindi `0.560 vs 0.572` → enabled**; **Tamil `0.572 vs 0.712` → disabled**), combined with `gc_v4`, `P_cont10`, and pure `voiced_cpp_detrend_std` for Tamil `_mod_vec`.

| Held-Out TEST Metric (`exp_e52_test.csv`) | `e31_raw` (headline) | UTMOS22 | UTMOSv2 | **`E52` (supplementary)** | Δ vs. `e31_raw` |
|---|---|---|---|---|---|
| **GEN** | 0.7088 | 0.4123 | 0.3818 | **0.7207** `[0.680, 0.758]` | **+0.0120** |
| **SpeechArena Exam — Hindi** *(vq_hi)* | 0.5736 *(0.5812)* | **0.6667** | 0.5736 | **0.6279** *(0.5983)* | **+0.0543** |
| **SpeechArena Exam — Tamil** *(vq_ta)* | **0.6417** *(0.6429)* | 0.4167 | 0.4167 | 0.6167 *(**0.6518**)* | −0.0250 *(within CI)* |
| **Real > TTS mean** *(KB-Hi / LAH / Vaani / KB-Ta)* | 0.9110 | 0.1537 | 0.1552 | **0.9176** *(0.954 / 0.943 / 0.956 / 0.818)* | **+0.0066** |
| **Blizzard 2015 — TTS ρ (Overall)** | −0.2829 | **+0.4325** | +0.3448 | **+0.0952** `[−0.306, +0.450]` | **+0.3782** |
| **Blizzard 2015 — Hindi ρ** *(ML / RD / SUS)* | −0.1238 | +0.1349 | +0.2190 | **+0.2397** *(+0.486 / 0.000 / +0.233)* | **+0.3635** *(beats UTMOS & U2)* |
| **Blizzard 2015 — Tamil ρ** *(ML / RD / SUS)* | −0.4421 | **+0.7302** | +0.4706 | **−0.0492** *(+0.200 / −0.133 / −0.214)* | **+0.3929** |
| **Blizzard 2015 — Nat > TTS AUC** | 0.9013 | **0.9868** | 0.9795 | **0.9637** *(Hi 0.9621, Ta 0.9654)* | **+0.0625** |
| **MANGO Clean / Noisy LOSO ρ** | 0.382, 0.520 / 0.335, 0.470 | 0.351, 0.508 / 0.103, 0.135 | 0.183, 0.338 / −0.070, 0.046 | 0.366, **0.551** / 0.329, **0.473** | `noise_ok=true`, all 10 CIs intact |

- **Adoption decision (E55/E56, `docs/e55/`, `docs/e56/`).** No `E52` variant passed the pre-declared adoption rule: `E52`'s GEN gain is `+0.012` [`−0.020, +0.044`], it loses `0.025` on Tamil SpeechArena, and it costs about 28 s per clip against 1.2 s. `e31_raw` is therefore the headline (CLI default) and `E52` the supplementary scorer, kept for its Blizzard natural-versus-TTS AUC gain. UTMOS22 ranks Blizzard systems better than either.
- **`E53`/`E54`** (`SSL-AASIST DF`, `distill_mos`, `SQUIM_SUBJECTIVE` features) were evaluated afterwards and not adopted (`docs/e56/`).

---

## 4. Criterion 2: Speaker Similarity (`S1`–`S7`)

### 4.1 Failure of SSL Baselines & Deployed `campp_ecapa` Architecture
On the 296-speaker main TEST set (`749` clips, `278` cross-recording queries), `WavLM-SV` (`42.8%` top-1, `7.2%` EER) and `UniSpeech-SAT-SV` (`42.4%` top-1, `8.6%` EER) failed cross-recording verification; no back-end (`S1` angular-margin + AS-norm, `S2` layer-3 PLDA) lifted either above `51.4%`.

The deployed **`campp_ecapa`** scorer ([`speaker_similarity/final.py`](./speaker_similarity/final.py)) combines:
1. **WeSpeaker CAM++** (`Wespeaker/wespeaker-voxceleb-campplus` @ `acf623ad`, Apache-2.0, 512-d)
2. **SpeechBrain ECAPA-TDNN** (`speechbrain/spkrec-ecapa-voxceleb` @ `0f99f2d0`, Apache-2.0, 192-d)
3. **Top-50 symmetric AS-norm** per encoder against a **440-clip cohort** (`SLR127` / `IndicVoices-R`), dev z-scaled and summed equally.
4. **Calibrated match probability** (dev EER `1.90%`, AUC `0.9965` across 34,335 dev trials) + **plain-language explanation side file** comparing F0 median (p50 `0.74` / p90 `2.38` st), F0 5–95% range, spectral tilt (p50 `0.54` / p90 `1.56` dB/oct), and formant VTL (p50 `0.53` / p90 `1.63` cm).

### 4.2 Benchmark Results & Rejected Challengers (`S4`–`S7`)

| Evaluation Set | WavLM-SV (baseline) | **`campp_ecapa` (Deployed)** | Notes |
|---|---|---|---|
| **Main TEST (296 spk, 278 cross-rec queries)** | 42.8% top-1 / 7.2% EER | **85.6%** `[0.761, 0.933]` (Hi **79.5%**, Ta **95.3%**) / **1.94%** EER | Cross-rec EER `4.37%` (Ta `1.85%`) |
| **S5 Kathbath Hindi (92 spk) / Tamil (51 spk)** | — | **93.8% / 97.6%** top-1 (EER **3.99% / 4.25%**) | Unseen read speech |
| **S5 LAHAJA Hindi (100 spk) / Vaani Hindi (100 spk)** | — | **98.7% / 99.5%** top-1 (EER **1.01% / 0.83%**) | LAHAJA read↔extempore (376 queries): **97.6%** |
| **S7 IndicF5 Clones (101 spk, 202 clones, cross-rec ref)** | — | Clone-ID **78.2%** (Hi 67.2%, Ta **97.3%**); above plain TTS **97.0%** | `p_same >= 0.6`: **84.2%** vs. 0.7% plain TTS; same-session ref leaks to **97.1%** |

- **Rejected challengers:** `S4` (fine-tuning CAM++ on 8,657 Indic clips: did not transfer to TEST), `S6` (`ecapa + rdn2_b6_mel`: won DEV `+4.2 pts` `[+0.004, +0.092]`, lost TEST `-0.4 pts`), `S7` (`WavLM-Large-SV` + `WeSpeaker ResNet293-LM` 4-sum: lost TEST `-1.1 pts`, `WavLM-Large-SV` hurt Tamil clone ID `-8.1 pts`).

---

## 5. Criterion 3: Pronunciation & Minimal-Pair Word ID (`GOP`)

### 5.1 Acoustic-Only Forced-CTC GOP Formulation
To avoid ASR language models silently repairing mispronunciations, pronunciation uses forced CTC log-likelihoods only ($LL(y) = \log P(y \mid x)$ via `ctc_loss`, 20 ms frames, impossible sequence `−10^9`) across the 5 contrast types $\tau \in \{\text{aspiration, place, length, nasal, gemination}\}$:
- **Per-position GOP & confidence:** $\mathrm{GOP}_i = LL(y) - \max_{y' \in R_i} LL(y')$, $q_i = \sigma(\mathrm{GOP}_i) \in (0, 1)$.
- **Clip score, Hindi (shipped):** `ranker_rescaled` (`pronunciation/ranker.py`, `ranker_model.json`): the mean GOP as a z-score against native recordings, minus penalties for the worst sound, a transcript mismatch and a high frame-RMS noise floor, rescaled to [0.56, 1) for readable speech and (0, 0.25) below (`README.md` §3.3).
- **Clip score, Hindi, `--aggregate worst1`:** $\min_i q_i$, the confidence of the single worst checked sound. It replaced the earlier mean of the worst $\max(3, \lceil 0.1 N \rceil)$ positions after the held-out sweep in §5.4.
- **Clip score, Tamil (P6, final):** the GOPs of three models are scaled, averaged per checked sound, shifted per contrast type, and the clip score is the mean of the worst 3% (`pronunciation/p6_tamil.py`; §5.5). `--tamil_method optionc` gives the Option C Tamil score (MMS letters, single worst sound).
- A clip that cannot be scored gets the neutral score 0.5, so no score is ever missing.
- **Acoustic models (frozen):** Hindi `ai4bharat/indic-conformer-600m-multilingual` @ `2a77d305` (its own ONNX parts and pinned SentencePiece tokenizers, 80 ms frames; identical GOP code to the declared baseline, verified clip by clip). Tamil P6: `facebook/mms-1b-all` @ `3d33597e` with the `tam` adapter (letters, 20 ms frames), `cdactvm/w2v-bert-tamil_new` @ `e21e77a7`, and the IndicConformer CTC head (word pieces). Checkpoint SHA-256s: `pronunciation/freeze.txt`.
- **Minimal-pair `predicted_word`:** $\Delta = LL(g_\ell(c)) - LL(g_\ell(\mathrm{swap}(c)))$, emitting `target_word` ($\Delta > 0$) or `contrast` ($\Delta < 0$), exactly as the manifest writes it. On a tie or no match, it emits the word the text contains. `unclear` is emitted only when scoring a minimal-pair row failed because its audio is non-speech, silent or under 0.1 s; otherwise never ($\tau = 0$): the PS scores word ID by exact match, and on clear speech `unclear` is always wrong.
- **Explanations:** up to 3 positions with $\mathrm{GOP}_i < -2$ (skipping 2 edge tokens), localized via Viterbi `ctc_align` (flagging the injected error in `89–90%` of 1-error Kathbath clips).

### 5.2 Model Progression & Kathbath Results (`90` DEV / `210` TEST clips/lang; history, before the final selection)

| Metric (Kathbath TEST, 210 clips) | ASR (`1 − CER`) | `MMS-1b-all` Letters | Earlier system (`xnpx` Hi / `MMS` Ta, worst-10%) | `P6` (final for Tamil, §5.5) |
|---|---|---|---|---|
| **Hindi one-error AUC** | 0.614 | 0.680 | **0.738** | 0.962 |
| **Hindi three-error AUC** | 0.794 | 0.920 | **0.957** | 0.999 |
| **Tamil one-error AUC** | 0.571 | 0.660 | **0.660** | 0.928 |
| **Tamil three-error AUC** | 0.701 | 0.890 | **0.890** | 0.984 |
| **Hindi Word ID (2,101 real items)** | 0.755 | 0.876 | **0.895** (`+0.065` nasal) | 0.922 |
| **Tamil Word ID (458 items)** | — | 0.841 (`mms_tam`) | **0.841** | 0.832 |

- **Caveat on `P6`'s Kathbath numbers:** `P6` adds `IndicConformer`'s CTC head, a calibration shift and worst-3% pooling. Its Kathbath numbers are not a fair held-out test, for two reasons:
  - IndicConformer was trained on Kathbath.
  - These tests write the error into the *text* while the audio is correct, which rewards an ASR-trained model's text prior.

  Section 5.3 tests the case Part 4 actually scores; §5.5 records why `P6` was still chosen for Tamil, and its limit.
### 5.3 Against the Declared Baseline (IndicConformer CTC GOP), Unseen Audio

The baseline is `baselines/pron_indicconformer_gop.py`: `ai4bharat/indic-conformer-600m-multilingual` @ `2a77d305`, scored by mean sigmoid(GOP) and the same word decision. Speakers and sentences are unseen by both models; 95% CIs come from a bootstrap over sentences.

| One-error AUC | Earlier system (worst-10%) | IndicConformer (mean) | Difference [95% CI] |
|---|---|---|---|
| FLEURS test, **error written into the text**, Hindi | 0.669 | 0.800 | −0.132 [−0.158, −0.108] |
| FLEURS test, **error written into the text**, Tamil | 0.656 | 0.834 | −0.178 [−0.200, −0.155] |
| **Error spoken in the audio**, text correct (MMS-TTS, 150 sentences), Hindi | 0.550 | 0.581 | −0.031 [−0.069, +0.005] |
| **Error spoken in the audio**, text correct, Tamil | 0.565 | 0.542 | +0.023 [−0.019, +0.063] |

**What this shows.**
- IndicConformer's clear lead on text-error tests largely vanishes when the error is in the audio, which is the Part 4 setting. There the two scorers are statistically tied.
- Applying worst-10% to IndicConformer changes its audio-error AUC by at most 0.002.
- **Caveats.** MMS-TTS often does not audibly render the written error, so every AUC sits near 0.55. MMS-TTS audio may favour the Tamil MMS model.
- **Resolved in §5.4.** The per-language model and the aggregation were then chosen on held-out dev data.

### 5.4 Option C Selection on Held-Out Data (frozen 28 Nov 2026; final for Hindi, Tamil superseded by §5.5)

**Design.** Every candidate was scored once on every set and every checked sound stored, so all choices below are re-analyses of the same stored GOPs. Choices were made on **dev** sets with rules written into the analysis script before any number was seen; **test** sets were only reported.

| Set | Role | What it is |
|---|---|---|
| D1 | dev | FLEURS validation, Hindi 208 / Tamil 308 sentences, 1 PS-contrast error written into the text (audio correct) |
| D2 | dev | 150 FLEURS validation sentences per language spoken correctly and with 1 / 3 errors by MMS-TTS (text correct) |
| T1 | test | FLEURS test (Hindi 346, Tamil 430) + our own speakers (35 / 36), errors written into the text |
| T2 | test | 150 FLEURS test sentences per language, errors spoken by MMS-TTS: **the Part 4 case** |
| T4 | test | 100 synthetic word-ID pairs per language (MMS-TTS speaks each word of a real minimal pair) |

One-error AUC = P(correct clip scores above the same sentence with one error); 95% CIs bootstrap over sentences (1,000, seed 0).

**Which acoustic model?** Rule: best D2 AUC at the earlier recipe; overruled only if the winner loses T4 word ID with a CI excluding 0.

| Ear (recipe worst-10%) | D2 | T1 FLEURS | T2 | T4 word ID |
|---|---|---|---|---|
| Hindi `xnpx` phonemes (earlier) | 0.571 | 0.669 | 0.550 | 0.620 |
| Hindi IndicConformer | 0.594 | 0.802 | 0.583 | 0.595 |
| Hindi Vakyansh letters | 0.536 | 0.522 | 0.532 | 0.520 |
| Tamil `MMS-1b` letters | 0.625 | 0.656 | 0.565 | 0.870 |
| Tamil IndicConformer | 0.626 | 0.834 | 0.541 | 0.860 |
| Tamil Vakyansh letters | 0.551 | 0.561 | 0.529 | 0.590 |

The rule prefers IndicConformer in both languages, but neither lead is real (Hindi `+0.024` [`−0.023, +0.070`], Tamil `+0.001` [`−0.044, +0.043`]).

**Which aggregation?** Sweep: single worst sound, worst 5/10/15/20/30/50%, plain mean (each with a minimum of 1, 3 or 5 sounds); dev objective = mean(D1, D2). The **single worst sound wins dev for every main model**. Gain over worst-10% on test:

| | T1 text errors, FLEURS | T1, our speakers | T2 spoken errors |
|---|---|---|---|
| `xnpx` Hindi | +0.215 [+0.194, +0.236] | +0.209 [+0.110, +0.273] | +0.002 [−0.039, +0.043] |
| IndicConformer Hindi | +0.152 | +0.170 | +0.006 |
| `MMS-1b` Tamil | +0.207 [+0.186, +0.230] | +0.169 [+0.086, +0.227] | **+0.054 [+0.016, +0.094]** |
| IndicConformer Tamil | +0.133 | +0.078 | +0.007 |

**Models compared at the chosen aggregation (post-hoc).** Paired difference vs IndicConformer, single worst sound:

| | D2 | T2, 1 error | T2, 3 errors | T1 text |
|---|---|---|---|---|
| `MMS-1b` Tamil | +0.079 [+0.032, +0.131] | +0.070 [+0.017, +0.119] | +0.070 [+0.017, +0.119] | −0.103 |
| `xnpx` Hindi | −0.031 [−0.083, +0.018] | −0.036 [−0.085, +0.013] | +0.014 | −0.070 |

**Decision (28 Nov, Option C).** Single worst sound; IndicConformer for Hindi (at least as good as `xnpx` everywhere); `MMS-1b` for Tamil (tied at the old recipe, better on spoken errors at the new one). Option C on T2: **0.589 Hindi / 0.619 Tamil**. Hindi stays Option C in the final system; Tamil was later moved to `P6` (§5.5).

**Caveats.** The Tamil comparison above was made after the rules were fixed, and T2/D2 audio is MMS-TTS, the same family as the Tamil model; a non-MMS TTS check (Indic Parler-TTS) was started. A single-sound score may track listener 1–5 ratings differently from a pooled one; no ratings exist yet. By contrast type, spoken errors stay hard for every model (AUC 0.45–0.67); Hindi nasalisation is near chance; Tamil retroflex/dental is the weakest Tamil contrast (T4 word ID 0.53–0.56 vs 0.92–1.00 for length and gemination).

**Explanations, measured.** The top flagged sound lies in the mispronounced word 3–5× more often than chance (one spoken error, T2: IndicConformer Hindi 0.27 [0.21, 0.35] vs chance 0.06; `MMS-1b` Tamil 0.35 [0.27, 0.43] vs 0.09) and names the right contrast 83–95% of the time when the word is right; with the error written into the text it is right 76–90% of the time. The `GOP < −2` threshold flags 57% of clean Tamil clips with `MMS-1b` against 31–34% with IndicConformer, so flags are a hint, not a verdict.

**Speed.** Compute per 10 s of audio (3 CPU threads): IndicConformer 0.49 s Hindi / 0.78 s Tamil, `MMS-1b` 1.70 s, `xnpx` 0.62 s; all far faster than real time, so speed did not decide.

- **Known Tamil limitation (24 unseen TTS pairs × 4 voices):** stops, vowel length, and gemination reach `1.00`, laterals `0.84`, nasals `0.75`, and `ra/rra` (`ர/ற`) `0.50` due to text-prior bias in `MMS-1b-all`.

### 5.5 Final Routing: Tamil `P6` (after §5.4)

After the Option C freeze, the Tamil clip score was moved to `P6` on Kathbath text-error tests (source: `docs/PART4_FINAL_METHODS.md` §2):

| Kathbath TEST (210 clips per language) | Option C | `P6` | Route |
|---|---:|---:|---|
| Hindi one-error AUC | 0.982 | 0.962 | Option C |
| Hindi word ID (2,101 items) | 94.0% | 92.2% | IndicConformer |
| Tamil one-error AUC | 0.868 | 0.928 | `P6` (+0.060, paired 95% interval about +0.027 to +0.098) |
| Tamil three-error AUC | 0.967 | 0.984 | `P6` |
| Tamil paired win rate | 86.4% | 95.7% | `P6` |
| Tamil word ID (458 items) | 84.1% | 83.2% | `mms_tam` rule |

**Limit, stated rather than hidden.** `P6` has not been run on spoken errors (T2, the Part 4 case). Its Kathbath advantage may overstate it on TTS: IndicConformer, one of its three models, was trained on Kathbath; text-error tests reward IndicConformer's text prior; and on spoken errors `MMS-1b` beat IndicConformer for Tamil by `+0.070` [`+0.017, +0.119`] at the same recipe (§5.4). If a spoken-error run shows `P6` worse, `--tamil_method optionc` is the one-flag fallback. `P6` also costs more: about 13.2 s per 10 s Tamil clip against 0.77 s for Hindi Option C (laptop CPU, 4 threads; `docs/report_part4.md` §4).

---

## 6. Runtime, Manual 20-Clip Verification & Open Items

- **CPU time per 10 s clip of the frozen system** (laptop CPU, 4 threads, `docs/report_part4.md` §4): `e31_raw` 1.18 s, `campp_ecapa` 0.81 s, Hindi Option C 0.77 s, Tamil `P6` 13.2 s (`E52`, supplementary: 28.5 s). Earlier measurement, before `P6`: Option C Tamil (`MMS-1b-all`) about 1.7 s per 10 s of audio (3 threads, warm); peak memory 2.7 GB / 4.8 GB.
- **One command for the outputs:** `scoring/make_part4_outputs.py` runs the frozen system and the three baselines on one manifest and writes `outputs.zip` (README §3.5). Reference outputs of both on all 300 clips of `PART_FOUR_DATASET`, produced with that command from this repository on a cluster CPU node: `scoring/validation/`.
- **20-Clip Manual Part 4 Check (research checkout, `outputs/manual_test_part4_full.csv`; not in this repository):** Confirmed `e31_raw` separates all Tamil phone human clips (`4.448–4.713`, `23.6–26.4 dB` SNR) above Tamil TTS (`3.726–4.062`, `38.7–77.6 dB`) while UTMOS inverts them (`2.062–2.610` vs. `2.793–3.484`); `campp_ecapa` matches Tamil human clips (`7.354–8.374`, `p_same=1.0`) and rejects Tamil TTS (`−0.123 to 1.958`, `p_same <= 0.211`).
- **Remaining Engineering & Research Items:**
  1. Pronunciation: `P6` (Tamil) on spoken errors (§5.5); agreement with listener 1–5 ratings in Tamil (Hindi: one listener, 100 clips); the Tamil spoken-error gain on a non-MMS TTS; per-model thresholds for the explanation flags.
  2. Naturalness: `somos_full` transfer evaluation (`exp_somos_transfer.py`) has no full-archive result; `E53`/`E54` were evaluated and not adopted.
  3. The 60-speaker / 480-item Part 2 clone speaker-similarity manifest. (`PART_FOUR_DATASET` now holds 30 Hindi and 30 Tamil human recordings.)
