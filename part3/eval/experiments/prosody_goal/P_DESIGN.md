# Track P data pipeline: design

Labels for the pause predictor (plan section 6, P2/P3). Code: `p_text.py` (transcript -> words, marks, tags),
`p_manifest.py` (what is aligned, splits, reserved speakers), `p_align.py` (two aligners -> boundary rows),
`cluster_p_align.sh` (the job), `test_p_align.py`. Written 27 Nov 2026 before any label existed; *est.* = not measured.

## Corpora (read on the cluster, `workdir/data/`, 27 Nov; columns checked, audio never decoded on a login node)

| Corpus | Format | Speakers, hours | Transcript, marks | Speaker id | Licence | Use |
|---|---|---|---|---|---|---|
| Vaani hi / ta (`vaani/audio/{Hindi,Tamil}`) | parquet, wav | 644k / 917k rows; only about 3% transcribed: *est.* 22k rows, 50 h (hi); 20k rows, 24 h (ta) | `transcript`; danda or full stop at the end only; `<pause>`, `<noise>..</noise>` and dozens of other span names, `[breathing]` `[unintelligible]`, `{..}`, `--` | `speakerID`, "NA" on 42% (hi) and 67% (ta) of transcribed rows | CC-BY-4.0 | pretrain; fine-tune only after a human check |
| IndicVoices hi / ta | parquet, flac | 2,356 / 2,414 speakers, 828 / 812 h | `unsanitized_verbatim` (with `[inhaling]`..), `verbatim`, `text`; no punctuation | `speaker_id` | not stated on the cluster (upstream CC-BY-4.0, unverified) | pretrain |
| IndicVoices-R hi / ta | parquet, wav | 384 / 1,068 speakers, 73 / 98 h | `verbatim`; no punctuation; columns `snr`, `c50`, `cer`, `speaking_rate` | `speaker_id` (same ids as IndicVoices) | not stated (upstream CC-BY-4.0, unverified) | pretrain; reserved pools |
| MUCS 2021 hi-en (`mucs2021/slr104/*.tar.gz`) | Kaldi: wav + `segments` + `text` + `utt2spk` | test 30 speakers, 5.2 h; train about 90 h *est.* | mixed script (Devanagari + Latin), no punctuation, digits | `utt2spk` (one per tutorial) | OpenSLR 104, not stated on the cluster | pretrain (train archive); bench (test archive) |
| Rasa hi / ta | parquet, wav | 2 speakers each (F, M), 50.8 / 56.1 h, 16 styles | `text`, fully punctuated | none: `gender` | no README on the cluster (upstream CC-BY-4.0, unverified) | pretrain + fine-tune |
| IndicTTS hi / ta | parquet, wav | 2 speakers each, 11.8k / 9.4k rows, no duration column | `text`, punctuated | none: `gender` (0 F, 1 M) | "License For Use of Indic TTS" (IIT Madras); Tamil card says CC-BY-4.0 | pretrain + fine-tune |
| SpeechArenaBench hi / ta, MANGO | parquet / csv | rated TTS clips | | | MIT / CC-BY-4.0 | filter check only, not aligned here |

`R/data/vaani` (`docs/cluster/cluster_reference.md`) is not there for this login; Vaani is `workdir/data/vaani/audio/`. Unused: LibriTTS-R, Kathbath (m4a), Svarah.

Three facts that changed the plan's assumptions:
1. **Vaani's `{..}` is a spelling in Hindi and usually a translation in Tamil** (`இடம்{place}`, `எல்லா{all}`). A word is
   English only when the Latin text sounds like it (`p_text.brace_match`, consonant skeleton, floor 0.7, score on the
   row). Tamil-English switch labels are few and noisy; MUCS (Hindi) is the clean switch source.
2. **Rasa and IndicTTS have four studio speakers per language in all**, and they are the only punctuated speech.
3. IndicVoices(-R) mark no code-mixing (English words are in the native script): `switch` is false there unless the
   script changes. `switch_evidence` says what the flag rests on (`brace` / `script` / `none`).

## Aligners and the agreement rule

- **A (admitted, unchanged):** MMS-1b-all, language adapter + English adapter for Latin letters (`job.align_clip`,
  variant `dual/edges/sum` of Amendment 1); rows from `natural.boundary_rows`. New: the forward pass is batched (fp32).
- **B (new): Whisper large-v3, teacher-forced, words placed by cross-attention.** The only second model offline that
  covers hi, ta, en and Latin words inside an Indic sentence, and it shares nothing with A (attention decoder against
  CTC, web audio against read scripture, subwords against letters). Rejected: IndicConformer (ONNX, no onnxruntime in
  the env, 80 ms frames, no Latin in its hi/ta vocabularies), `xlsr-ipa-phonemes` (Hindi only, needs a G2P),
  `wav2vec2-base` (English only), another MMS adapter (not independent). Recipe: OpenAI's `find_alignment` (alignment
  heads, z-score, 7-frame median, mean) with the study's Viterbi (`acoustics.forced_align`, no blank) for DTW.
- **Known weaknesses of B.** (1) Attention words touch, so a pause lies inside a word: each word is cut back to its
  speech with the silence detector (`trim_to_speech`) before the gap rule; a pause put on the wrong side becomes a
  disagreement, not a label. (2) Romanised English under `<|hi|>` / `<|ta|>`: Whisper writes Hindi in Devanagari, so
  Latin tokens are improbable; attention usually still finds them and `conf_b` drops. Unmeasured: read `agree_share`
  of `mucs_hi` (smoke with `SETS=rasa_hi,mucs_hi`). (3) Timing smeared by tens of ms: bin 1 will agree least.
  (4) 448-token decoder: over 440 text tokens, no B alignment. (5) Never admitted on known-boundary clips.
- **Shared part:** both aligners read the same silence detector. Agreement catches a misplaced word, not a room
  louder than the detector's floor (speech level - 35 dB): there no silence is heard, both say "none" and agree on a
  wrong label. Guard: `detector_ok` (the clip's 2nd-percentile frame is at least 38 dB under its speech level) on
  every row; **a label counts only with `detector_ok`**.
- **Label:** bins 0 none (< 30 ms, the detector's minimum), 1 <= 0.05 s, 2 <= 0.18 s, 3 <= 0.4 s, 4 > 0.4 s; kept
  where bin A = bin B and A's confidence >= 0.05 on both words (Amendment 1, item 4); length = A's gap. Both bins and
  gaps are written for every boundary. An utterance with digits, with a word neither MMS vocabulary can spell, or
  outside 0.5-20 s gives an error row and no boundary.

## Rows

`<set>/shard_NNNN.boundaries.jsonl`, in utterance order then `index` (group by `utt`, sort by `index`; `n_boundaries`
closes the sequence). Text side: left / right word and language, `switch`, `switch_evidence`, `left_match`,
`right_match`, `mark` (none / comma / stop / other), `strength` (the study's none / minor / major), `words_since`,
`syllables_since`, `words_until`, `position`, `in_group` (one run of digits / number words, or of spelled letters),
`left_protected`, `right_protected`, `pause_tag` (Vaani `<pause>` here), `events`. Audio side: `gap_a`, `gap_b`,
`bin_a`, `bin_b`, `pause_a`, `pause_b` (>= 150 ms, the logistic baseline's target), `agree`, `label`, `gap`, `conf_a`,
`conf_b`, `sure`, `detector_ok`. From the study: `split_marks`, `script_of`, `MAJOR`, `backend.syllables`
(`sidecar.build` does not fit: it needs tagger labels).

`<set>/shard_NNNN.utterances.jsonl`, the filter's features (signal and disfluency only; no E2 column): `snr_db`
(speech against detector-silent frames; None when there are none), `quiet_rel_db`, `detector_ok`, `flags` (noise tag
names, fillers, repetitions, false starts, unintelligible, pause tags, events), `articulation_rate`, `pitch_span_st`
(p95 - p5, the study's tracker), `voiced_share`, `mms_cer` (A's greedy reading against the transcript: a recogniser
CER at no cost; inflated by Latin words), `whisper_logp` (the transcript's mean log-probability under B),
`agree_share`, `onset_diff_median`, both aligners' word times, the corpus's own `snr` / `cer` / `style` / `scenario`.
**Not available:** DNSMOS (no model, no onnxruntime offline); a free-decoding CER (would double the job).

## Splits and reserved speakers

- Speaker key: `vaani:<speakerID>` (rows with no id: grouped by state, district, pincode, gender and stay, coarser
  than a speaker, so never split across sets); `iv:<id>` for IndicVoices and IndicVoices-R together; `mucs:<id>`;
  `rasa:<lang>:<F|M>`; `indictts:<lang>:<F|M>`. Hashed corpora: `rng_for("pgoal_p", "split", key).random()` ->
  train < 0.8 <= dev < 0.9 <= test (seed 4).
- Studio speakers are pinned: Rasa F and IndicTTS M train, IndicTTS F dev, Rasa M test. So P5's marked boundaries are
  scored on a studio speaker never trained on, and the fine-tune pool is Rasa F + IndicTTS M (up to 28 h aligned per
  language, of which the README's "up to 20 h of the highest filter score among passing" is taken).
- **Reserved (`reserved_speakers.json`, three disjoint pools per language, in no P split):** `router` 6, `bench` 6,
  `pack` 4 IndicVoices-R speakers, plus every speaker of the MUCS test archive in `bench` (hi). Rule: a candidate has
  >= 20 s of read speech (utterances 3-15 s, SNR column >= 30 dB); candidates ordered by
  `rng_for("pgoal_p", "reserved", lang, speaker).random()`; pools filled in the order router, bench, pack, read
  speech first, half women and half men while both are left; if fewer than 16 read candidates, speakers with >= 40 s
  of any clean speech fill up (`scenario: any`). Their IndicVoices rows are dropped too. The L3 pool and the
  natural-frames fit must drop `reserved["all"]` by the same keys.
- **Conflict with the request "router and bench from Rasa / IndicTTS":** there are 4 such speakers per language and P
  needs all 4. `--pin rasa:hi:M=router` moves one out of P into a pool; each one moved costs P a held-out studio
  speaker or half the fine-tune pool. Decision for the orchestrator. No Tamil-English corpus exists for bench switches.

## Caps and throughput

| Set | Cap (h) | Per speaker | | Set | Cap (h) | Per speaker |
|---|---|---|---|---|---|---|
| vaani_hi / vaani_ta | 24 / 20 | 300 s | | rasa_hi / rasa_ta | 20 train + 4 test each | one speaker per split |
| indicvoices_hi / _ta | 12 / 12 | 150 s, every 4th file | | indictts_hi / _ta | 8 train + 3 dev each (*est.* durations) | one speaker per split |
| indicvoices_r_hi / _ta | 6 / 6 | 120 s | | mucs_hi | 14 | 240 s |

About 164 h, several hundred to about 1,000 speakers per language (*est.*; counts in `summary.json`; Vaani Tamil may
fall short of its cap). Eligible: 2-20 s, >= 5 words, no digits, no `[unintelligible]`.
Throughput is an **estimate, not a measurement**: MMS-1b fp32 about 250x realtime per pass, two passes; Whisper
large-v3 fp16 about 35 clips/s; the rest on 12 CPU workers: 55-70x realtime end to end, 2.4-3.0 GPU-h for 164 h,
within a factor of 2. Each shard's `.done.json` records its realtime factor and seconds per stage (the smoke prints
them). Under 55x: rebuild with `SCALE` = measured / 55. The job stops cleanly at `STOP_AFTER` and resumes.

## Open risks

1. B is unadmitted, and its code ran only on tiny random models (transformers 5.20, CPU); the cluster has 4.57.6. The
   calls that can differ: `attn_implementation="eager"`, `generation_config.alignment_heads` (the job fails loudly
   on both) and `extractor(device=)` (falls back).
2. Agreement may be low on Vaani and MUCS (noise; MUCS segments are cut on whole seconds and may clip words), and
   field recordings often fail `detector_ok`. WordVoice kept 8% of utterances; `agree_share` and `labels_usable` per
   set say whether a set is worth its hours. Lowering the 35 dB floor per clip would be a new, unadmitted measure.
3. Marked boundaries come from 4 speakers per language; marks at switches and in spontaneous speech: none. Number
   words (`एक` is also "a") and fillers come from short lists; spelled letters: single Latin letters or `L_E_D` only.
4. Reading Vaani costs about 240 GB of parquet for 44 h of audio (3% of rows): watch `stage_seconds.audio`.
5. On the login node I read whole text columns (speaker and duration counts), more than "metadata and first rows".

## Changes after the critic's review (27 Nov 2026)

- Utterance ids are `<set>/<stem>:<rg>:<row>` everywhere (manifest, rows, features, the filter's `--utts` list).
- Vaani splits by `group` = `vaani:<state>:<district>` (the row's `speaker` stays the id for caps and bootstraps). MUCS rows carry
  `speaker_unverifiable`; `p_model evaluate` prints it beside MUCS numbers.
- Reserved pools are always computed from IndicVoices-R for the languages built, whatever `--sets` says; an empty pool stops the build.
  `cluster_p_align.sh`: only `MODE=manifest` builds; `full` / `PART` jobs stop if `manifest/summary.json` is missing; no shard starts after
  job start + requested walltime - 15 min. A parquet row group is decoded once per shard (the group is the task).
- `p_align summary` reports the label rate on `detector_ok` boundaries per set and corpus.
- Binary target: only boundaries where `pause_a == pause_b` (and `detector_ok`) train and score the pause head, baselines and P5; bins still need the label.
- `p_filter.py` (`select`, `check`): Amendment P3-1 exactly. Filter check set: `speecharena_hi` / `speecharena_ta` (`p_manifest`, check-only, one row
  per rated clip, rating = mean of the six detailed ratings, transcript = `sentence`; schema read from the dataset README, not run on the audio).
  MANGO has CSV ratings of wav files with no transcript on the cluster: not usable by this pipeline.
