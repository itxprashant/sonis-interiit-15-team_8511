# Experiments: how the final pipeline was reached

`code/` holds the scripts exactly as they were run in the working folder (`amp_study/`). They read sibling folders of that working
folder (`dn_src/`, `dn_loudnessexa_v3/`, `dn_spike_v3/`, `dn_final_v4/`, ...), so they are provenance, not runnable from here without that layout.
The cleaned, consolidated version of the final stages is the final pipeline's loudness stage (`src/`), which reproduces the outputs of these scripts bit for bit.
"Files" are enrollments.

| # | Script (`code/`) | Question | What was learned / decided |
|---|---|---|---|
| E1 | `measure_levels.py` | How much does loudness vary across the dev enrollments, and does the output follow it? | All files are peak-normalised, yet their integrated loudness differs widely, because peak is one sample. Output loudness tracks the enrollment's (correlation 0.94 across enrollees). Observational (different speakers), not a controlled test. |
| E2 | `segment_levels.py` | How much does loudness vary **inside** an enrollment? | Phrase levels vary noticeably inside several files. Short phrases (< 0.6 s) read low, so they must not enter a reference median. |
| E3 | `loud_events.py` | Are there sudden loud events? | A few files have windows well above their median; ordinary speech onsets also rise fast, so "sudden" alone cannot be the trigger. |
| E4 | `phrase_limiter.py` (v1) | A phrase-level limiter against the median of long phrases. | Reference = median of phrases of 1 s or more (needs 3, so files without enough long phrases were skipped). Small thresholds (T = 3 dB, 3:1) were barely audible. With 10 ms look-ahead only 27 % of the planned reduction was reached at the onset; with 75 ms look-ahead and the gain starting at its first target, 97 % -> 75 ms. |
| E5 | (denoising on the cluster) | Add DeepFilterNet 3 denoising first. | Format and length unchanged; integrated loudness drops in some files; with cleaner pauses the phrase detector finds more phrases. |
| E6 | `event_limiter.py` (v1) | A 50 ms event stage using local context. | Event = window at least S dB above the 90th percentile of the preceding 2 s **and** S2 dB above the file's 90th percentile (S = S2 = 6, and a strict S = S2 = 4). It catches short events inside phrases that the phrase stage leaves almost unchanged (its blind spot). |
| E7 | `phrase_limiter_v2.py`, `event_limiter_v2.py` | Change requested by the team: compare with the median of the **entire audio**. | Phrase stage (T = 2): no file skipped. Event stage (H = 10 dB, cap 7 dB; about the 99th percentile of 50 ms windows): no window remains 10 dB above the median. |
| E8 | `phrase_limiter_v2.py --T 0` | Larger phrase reductions. | T = 0 (cap at the median) applies to every file; the event stage runs on top. **This is the final phrase setting.** |
| E9 | `makeup.py` | The processed audio must not be quieter overall. | Constant gain + limiter (ceiling 0.9) brings every file back to the original's loudness. Part of the final pipeline (`the final pipeline's loudness stage`). |
| E10 | `wavlm_sim.py` | Does the loudness processing change speaker similarity (WavLM-SV)? | The cosine of the processed enrollment to the original stays close to 1. Controls: a pure gain gives 1.00000 with the project's (peak-normalised) loading. |

## Not part of the final pipeline
- Listening pages (HTML) built during the work and the labelled comparison folders.
- The planned GPU job for the WavLM analysis: the CPU run took about 7 minutes, so it was not submitted.
- Tamil enrollments: processed in E4-E8 (36-file runs) but left out of the final analysis at the team's request.
