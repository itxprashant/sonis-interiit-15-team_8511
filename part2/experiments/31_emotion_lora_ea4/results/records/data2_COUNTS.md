# data2: neutral training rows for run E (Bhojpuri first, then Hindi, Tamil, English)

Built on 1 December 2026 by a data-preparation script that is not part of this repository. Every row is one target recording plus another recording of the same
speaker (a different sentence) as the voice sample, neutral tag. The Bhojpuri rows are run B's rows, unchanged and first. Hours are hours of TARGET audio.

## Rows, speakers and hours

| Language | Split | Rows | Distinct speakers | Hours | Source mix (rows) | Speaker gender (rows) |
|---|---|---|---|---|---|---|
| Bhojpuri | train | 5213 | 1414 | 9.46 | vaani_bho 5213 | female 2695, male 2518 |
| Bhojpuri | val | 107 | 60 | 0.21 | vaani_bho 107 | female 50, male 57 |
| Hindi | train | 4148 | 2150 | 8.39 | indicvoices_hi 2301, indicvoices_r_hi 516, kathbath_hi 191, vaani_hi 1140 | female 2263, male 1885 |
| Hindi | val | 93 | 50 | 0.20 | indicvoices_hi 54, indicvoices_r_hi 12, kathbath_hi 4, vaani_hi 23 | female 46, male 47 |
| Tamil | train | 4196 | 2149 | 7.97 | indicvoices_r_ta 1059, indicvoices_ta 2308, kathbath_ta 268, vaani_ta 561 | female 2371, male 1823, prefer not to say 2 |
| Tamil | val | 96 | 50 | 0.19 | indicvoices_r_ta 24, indicvoices_ta 54, kathbath_ta 6, vaani_ta 12 | female 49, male 47 |
| English | train | 601 | 108 | 0.97 | indictts_english_en 72, svarah_en 529 | None 72, female 292, male 237 |
| English | val | 94 | 20 | 0.15 | indictts_english_en 10, svarah_en 84 | None 10, female 42, male 42 |

Speakers in both train and validation, by qualified id: 0. By person (raw id) this is NOT zero: 9 Hindi and 9 Tamil validation people also speak in the training rows, because IndicVoices-R is the restored version of the same IndicVoices speakers (every indicvoices_r id is also an indicvoices id) and a person can sit under one corpus in train and the other in validation. The same twin effect means 134 Hindi and 262 Tamil people appear twice, so the distinct-people counts are lower than the speaker counts in the table (Hindi 2,066 and Tamil 1,937 including validation). (The person list behind these counts is not shipped.) Rows per speaker: at most 2 for Hindi and Tamil, at most 6 (train) / 5 (validation) for English, because English has only about 129 real voices.

## How many candidates each filter dropped (round-1 pool of c3, 2-15 s clips)

Each clip is counted once, at the FIRST filter it fails; the filters run in the order listed for each language.

**Hindi**: 201666 usable clips from 5205 speakers; eligible speakers (a 3-10 s voice sample plus another clip with a different sentence): indicvoices 2319, indicvoices_r 361, vaani 1854, kathbath 98.

| Filter | Clips dropped |
|---|---|
| duration outside 3-12 s | 57800 |
| noise / markup tag in transcript | 6062 |
| fewer than 4 or more than 40 words | 3737 |
| not Hindi/Tamil/English or an excluded corpus (RASA) | 278 |
| benchmark / panel sentence | 6 |

**Tamil**: 200577 usable clips from 4112 speakers; eligible speakers (a 3-10 s voice sample plus another clip with a different sentence): indicvoices 2369, kathbath 137, indicvoices_r 995, vaani 429.

| Filter | Clips dropped |
|---|---|
| duration outside 3-12 s | 52354 |
| noise / markup tag in transcript | 3252 |
| fewer than 4 or more than 40 words | 790 |
| not Hindi/Tamil/English or an excluded corpus (RASA) | 289 |
| benchmark / panel sentence | 12 |

**English**: 7726 usable clips from 129 speakers; eligible speakers (a 3-10 s voice sample plus another clip with a different sentence): indictts_english 14, svarah 114.

| Filter | Clips dropped |
|---|---|
| duration outside 3-12 s | 1525 |
| digits in transcript | 549 |
| fewer than 4 or more than 40 words | 28 |
| benchmark / panel sentence | 28 |
| noise / markup tag in transcript | 18 |

Excluded as benchmark material: 538 sentences, 80 clip ids, 144 speakers (the 72-pair emotion set and its listening page, the 24-case Bhojpuri set, the two frozen panels of GPT, the 178-case panel), plus the 150 held-out dev speakers.

## Lost after selection

- Clips that could not be exported or had unusable speech (RMVPE / codec trim): 1; rows dropped for that: 2.
- Rows rejected at assembly (fewer than eight voiced frames in target or voice sample): 0.

  - clip failures: tracks: ValueError('Unusable speech in <ROOT>/... x 1

## Notes

- Audio is RAW decoded clips from the dataset files (what c3 was trained on), not the team's round-4 cleaned audio (only partly finished).
- No per-clip style label exists in c3's pool for short clips, so conversational vs read speech could not be selected by style; the source mix above is the control.
- English: the team's census gives Svarah 2,938 'speakers' but these are RECORDING ids (first token of the file name). A person's demographic fields are constant and there are 115 distinct combinations (Svarah publishes 117 speakers), so a Svarah voice here = one demographic combination (`svarah:svarah_vNNN`, table in select_report.json under banned.svarah_voices); two people with identical demographics would be merged. The 14 IndicTTS-English artists are real distinct voices. English train and validation voices are disjoint by this id.
- Row format and feature recipe are run B's (dx_bho_rows.py / dx_teacher_data.py); `spk` is `<corpus>:<speaker>`.
