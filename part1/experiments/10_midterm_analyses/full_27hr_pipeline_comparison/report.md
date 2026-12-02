# Full 27-hour baseline versus the SNR/LID/10-beam pipeline

This comparison uses the local [`ASR_CORE_27HRS_BHOJPURI_per_clip_wer_cer.csv`](../../../dataset/ASR_CORE_27HRS_BHOJPURI_per_clip_wer_cer.csv), taking its **14,249 `status=scored` rows**. The CSV also has 1,119 rows without a usable reference and eight aggregate-summary rows; those are excluded. The new run's [selected ASR CSV](../../runs/beam10_snr_lid_full_20261031/asr/selected_max_log_probability.csv) contains 5,586 clips. Every new ASR `(split, idx)` matches a scored baseline row, and all matched references agree after light normalization.

Both ASR outputs were rescored against the **same baseline reference** with [`score_asr.py`](../../score_asr.py)'s corpus-level `light` WER/CER. This avoids comparing precomputed scores made with different normalization or different clip populations.

| Stage / population | Clips | Light WER | Light CER |
|---|---:|---:|---:|
| Original ASR on every scored baseline clip | 14,249 | **33.47%** | **12.47%** |
| Original ASR, after applying the duration gate | 13,139 | 33.33% | 12.37% |
| Original ASR, after duration + 20 dB SNR gates | 6,058 | 33.79% | 12.34% |
| Original ASR, after duration + SNR + LID gates | 5,586 | **33.38%** | **12.11%** |
| New preprocessing + 10-beam/raw-probability ASR on those **same 5,586** clips | 5,586 | **32.94%** | **12.00%** |

## What each stage contributed

- **Duration gate:** removed 1,110 short/low-activity clips. Their original-ASR WER was 38.45%, so excluding them slightly lowered baseline WER by 0.14 percentage points.
- **SNR gate:** removed 7,081 clips. Their original-ASR WER was **32.95%**, lower than the **33.79%** WER of the clips that passed SNR. This gate increased cohort WER by **0.45 points** while reducing coverage sharply. It did slightly lower CER (12.37% to 12.34%).
- **LID gate:** removed 472 clips predicted as Hindi. Their original-ASR WER was **39.32%** and CER was **15.45%**. Excluding them lowered the remaining cohort's WER by **0.41 points** and CER by **0.23 points**. The model's whole-clip labels have not been audio-audited here.
- **New ASR pipeline on the identical 5,586 IDs:** lowered WER from **33.38% to 32.94%** (**0.44 points**) and CER from **12.11% to 12.00%** (**0.11 points**). It made 427 fewer net word errors: 1,177 clips improved, 941 worsened, and 3,468 tied on word-error count. Only 2,381/5,586 selected transcripts were identical after light normalization.

The whole change from **33.47%** on the original 14,249 clips to **32.94%** on the final 5,586 is about **0.53 WER points**, but those numbers cover different populations. Using the original ASR outputs to hold the recognizer fixed shows the three filters together lowered WER by only **0.09 points** while excluding **8,663/14,249 usable clips (60.8%)**. The remaining **0.44-point** change is measured on the exact same retained clips, so it comes from the new audio/decoding pipeline as a bundle. This comparison cannot isolate denoising from beam search or other ASR settings without separate ablation runs.

**Conclusion:** the 20 dB SNR gate did not help light WER on this dataset and discarded nearly half the usable clips by itself. LID removed a higher-error cohort, but the total selection benefit was small because the SNR gate offset it. The new ASR pipeline produced a modest improvement on retained clips. If retaining Bhojpuri coverage matters, the 20 dB SNR threshold should be reconsidered before treating the final 32.94% WER as evidence of a successful quality gate.

Reproduce with [`analyze.py`](analyze.py). Derived artifacts: [`summary.json`](summary.json) and [`per_clip.csv`](per_clip.csv).
