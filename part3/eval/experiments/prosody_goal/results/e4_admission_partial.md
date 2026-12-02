| metric | family | lang | stratum | n | AUC lo/mid/hi | drop lo/mid/hi | hi-lo lower | null AUC range | control AUC | status | failing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llm_pairwise_qwen | D1 | hi | native | 1 | 0.500/0.500/0.500 | 0/0/0 | 0.000 | 0.50-0.50 | 0.500 | too few | rule1: AUC at mid dose 0.500 < 0.75; rule2: AUC < 0.75 at some dose (0.500, 0.500, 0.500) |
| llm_pairwise_qwen | D1 | hi | tts | 110 | 0.500/0.500/0.500 | 0/0/0 | 0.000 | 0.50-0.50 | 0.500 | not admitted | rule1: AUC at mid dose 0.500 < 0.75; rule2: AUC < 0.75 at some dose (0.500, 0.500, 0.500) |
| llm_pairwise_qwen | D1 | ta | tts | 110 | 0.505/0.486/0.495 | 0.004545/-0.01364/-0.004545 | -0.023 | 0.49-0.50 | 0.496 | not admitted | rule1: AUC at mid dose 0.486 < 0.75; rule2: AUC < 0.75 at some dose (0.505, 0.486, 0.495) |
| llm_pairwise_qwen | D2 | hi | native | 0 | -/-/- | nan/nan/nan | - | 0.50-0.50 | 0.500 | too few | rule1: AUC at mid dose nan < 0.75; rule2: AUC < 0.75 at some dose (nan, nan, nan) |
| llm_pairwise_qwen | D2 | hi | tts | 110 | 0.500/0.500/0.500 | 0/0/0 | 0.000 | 0.50-0.50 | 0.500 | not admitted | rule1: AUC at mid dose 0.500 < 0.75; rule2: AUC < 0.75 at some dose (0.500, 0.500, 0.500) |
| llm_pairwise_qwen | D2 | ta | tts | 103 | 0.495/0.485/0.500 | -0.004854/-0.01456/0 | -0.010 | 0.49-0.50 | 0.496 | not admitted | rule1: AUC at mid dose 0.485 < 0.75; rule2: AUC < 0.75 at some dose (0.495, 0.485, 0.500) |
| llm_pairwise_qwen | D3 | hi | tts | 0 | -/-/- | nan/nan/nan | - | 0.50-0.50 | n/a | too few | rule1: AUC at mid dose nan < 0.75; rule2: AUC < 0.75 at some dose (nan, nan, nan) |
| llm_pairwise_qwen | D3 | ta | tts | 0 | -/-/- | nan/nan/nan | - | 0.49-0.50 | n/a | too few | rule1: AUC at mid dose nan < 0.75; rule2: AUC < 0.75 at some dose (nan, nan, nan) |
| llm_pairwise_qwen | D4 | hi | native | 0 | -/-/- | nan/nan/nan | - | 0.50-0.50 | n/a | too few | rule1: AUC at mid dose nan < 0.75; rule2: AUC < 0.75 at some dose (nan, nan, nan) |
| llm_pairwise_qwen | D4 | hi | tts | 0 | -/-/- | nan/nan/nan | - | 0.50-0.50 | n/a | too few | rule1: AUC at mid dose nan < 0.75; rule2: AUC < 0.75 at some dose (nan, nan, nan) |
| llm_pairwise_qwen | D4 | ta | native | 0 | -/-/- | nan/nan/nan | - | 0.50-0.50 | n/a | too few | rule1: AUC at mid dose nan < 0.75; rule2: AUC < 0.75 at some dose (nan, nan, nan) |
| llm_pairwise_qwen | D4 | ta | tts | 0 | -/-/- | nan/nan/nan | - | 0.49-0.50 | n/a | too few | rule1: AUC at mid dose nan < 0.75; rule2: AUC < 0.75 at some dose (nan, nan, nan) |
| ridge_head | D1 | hi | native | 1 | 1.000/1.000/1.000 | 0.01241/0.005744/0.03923 | 0.027 | 0.47-0.62 | 0.500 | too few | rule2: mean drop not non-decreasing (0.01241, 0.005744, 0.03923); rule3: null N_stretch3 AUC 0.618 |
| ridge_head | D1 | hi | tts | 110 | 0.900/0.964/0.982 | 0.05818/0.09354/0.1509 | 0.083 | 0.44-0.52 | 0.908 | admitted: pause amount | rule4: comma control AUC 0.908 |
| ridge_head | D1 | ta | tts | 0 | -/-/- | nan/nan/nan | - | - | - | too few | rule1: AUC at mid dose nan < 0.75; rule2: mean drop not non-decreasing (nan, nan, nan); rule2: high-low lower bound nan <= 0; rule3: null not built: N_opus32, N_gain_p1, N_gain_m1, N_stretch3, N_world |
| ridge_head | D2 | hi | native | 0 | -/-/- | nan/nan/nan | - | 0.47-0.62 | 0.500 | too few | rule1: AUC at mid dose nan < 0.75; rule2: mean drop not non-decreasing (nan, nan, nan); rule2: high-low lower bound nan <= 0; rule3: null N_stretch3 AUC 0.618 |
| ridge_head | D2 | hi | tts | 110 | 0.873/0.964/0.982 | 0.03512/0.06025/0.09971 | 0.056 | 0.44-0.52 | 0.908 | admitted: pause amount | rule4: comma control AUC 0.908 |
| ridge_head | D2 | ta | tts | 0 | -/-/- | nan/nan/nan | - | - | - | too few | rule1: AUC at mid dose nan < 0.75; rule2: mean drop not non-decreasing (nan, nan, nan); rule2: high-low lower bound nan <= 0; rule3: null not built: N_opus32, N_gain_p1, N_gain_m1, N_stretch3, N_world |
| ridge_head | D3 | hi | tts | 110 | 0.455/0.482/0.536 | -0.002831/9.992e-05/0.0028 | 0.001 | 0.44-0.52 | n/a | not admitted | rule1: AUC at mid dose 0.482 < 0.75 |
| ridge_head | D3 | ta | tts | 0 | -/-/- | nan/nan/nan | - | - | n/a | too few | rule1: AUC at mid dose nan < 0.75; rule2: mean drop not non-decreasing (nan, nan, nan); rule2: high-low lower bound nan <= 0; rule3: null not built: N_opus32, N_gain_p1, N_gain_m1, N_stretch3, N_world |
| ridge_head | D4 | hi | native | 110 | 0.709/0.773/0.845 | 0.03256/0.05858/0.1194 | 0.062 | 0.47-0.62 | n/a | not admitted | rule3: null N_stretch3 AUC 0.618 |
| ridge_head | D4 | hi | tts | 110 | 0.709/0.891/0.945 | 0.02157/0.05637/0.1123 | 0.080 | 0.44-0.52 | n/a | admitted |  |
| ridge_head | D4 | ta | native | 0 | -/-/- | nan/nan/nan | - | - | n/a | too few | rule1: AUC at mid dose nan < 0.75; rule2: mean drop not non-decreasing (nan, nan, nan); rule2: high-low lower bound nan <= 0; rule3: null not built: N_opus32, N_gain_p1, N_gain_m1, N_stretch3, N_world |
| ridge_head | D4 | ta | tts | 0 | -/-/- | nan/nan/nan | - | - | n/a | too few | rule1: AUC at mid dose nan < 0.75; rule2: mean drop not non-decreasing (nan, nan, nan); rule2: high-low lower bound nan <= 0; rule3: null not built: N_opus32, N_gain_p1, N_gain_m1, N_stretch3, N_world |
| utmosv2 | D1 | hi | native | 1 | 1.000/1.000/1.000 | 1.148/0.207/0.9141 | -0.234 | 0.48-0.59 | 0.000 | too few | rule2: mean drop not non-decreasing (1.148, 0.207, 0.9141); rule2: high-low lower bound -0.2344 <= 0 |
| utmosv2 | D1 | hi | tts | 110 | 0.541/0.491/0.555 | 0.02156/0.01538/0.06531 | -0.023 | 0.55-0.59 | 0.546 | not admitted | rule1: AUC at mid dose 0.491 < 0.75; rule2: mean drop not non-decreasing (0.02156, 0.01538, 0.06531); rule2: high-low lower bound -0.02259 <= 0 |
| utmosv2 | D1 | ta | tts | 110 | 0.500/0.564/0.545 | 0.03175/0.008842/0.037 | -0.083 | 0.53-0.59 | 0.496 | not admitted | rule1: AUC at mid dose 0.564 < 0.75; rule2: mean drop not non-decreasing (0.03175, 0.008842, 0.037); rule2: high-low lower bound -0.08336 <= 0 |
| utmosv2 | D2 | hi | native | 0 | -/-/- | nan/nan/nan | - | 0.48-0.59 | 0.000 | too few | rule1: AUC at mid dose nan < 0.75; rule2: mean drop not non-decreasing (nan, nan, nan); rule2: high-low lower bound nan <= 0 |
| utmosv2 | D2 | hi | tts | 110 | 0.582/0.623/0.645 | 0.06541/0.07637/0.09574 | -0.032 | 0.55-0.59 | 0.546 | not admitted | rule1: AUC at mid dose 0.623 < 0.75; rule2: high-low lower bound -0.03189 <= 0 |
| utmosv2 | D2 | ta | tts | 103 | 0.553/0.602/0.563 | 0.05636/0.06165/0.06665 | -0.076 | 0.53-0.59 | 0.496 | not admitted | rule1: AUC at mid dose 0.602 < 0.75; rule2: high-low lower bound -0.07599 <= 0 |
| utmosv2 | D3 | hi | tts | 110 | 0.509/0.509/0.509 | 0.008665/-0.0117/0.004599 | -0.078 | 0.55-0.59 | n/a | not admitted | rule1: AUC at mid dose 0.509 < 0.75; rule2: mean drop not non-decreasing (0.008665, -0.0117, 0.004599); rule2: high-low lower bound -0.07846 <= 0 |
| utmosv2 | D3 | ta | tts | 110 | 0.545/0.518/0.545 | 0.03015/0.06646/0.02362 | -0.069 | 0.53-0.59 | n/a | not admitted | rule1: AUC at mid dose 0.518 < 0.75; rule2: mean drop not non-decreasing (0.03015, 0.06646, 0.02362); rule2: high-low lower bound -0.06882 <= 0 |
| utmosv2 | D4 | hi | native | 110 | 0.536/0.555/0.541 | 0.03359/0.05038/0.05425 | -0.055 | 0.48-0.59 | n/a | not admitted | rule1: AUC at mid dose 0.555 < 0.75; rule2: high-low lower bound -0.05483 <= 0 |
| utmosv2 | D4 | hi | tts | 110 | 0.673/0.564/0.691 | 0.1093/0.09419/0.1339 | -0.056 | 0.55-0.59 | n/a | not admitted | rule1: AUC at mid dose 0.564 < 0.75; rule2: mean drop not non-decreasing (0.1093, 0.09419, 0.1339); rule2: high-low lower bound -0.05582 <= 0 |
| utmosv2 | D4 | ta | native | 71 | 0.577/0.648/0.662 | 0.07079/0.1072/0.1625 | 0.001 | 0.48-0.59 | n/a | too few | rule1: AUC at mid dose 0.648 < 0.75 |
| utmosv2 | D4 | ta | tts | 110 | 0.573/0.573/0.555 | 0.02871/0.05107/0.06321 | -0.041 | 0.53-0.59 | n/a | not admitted | rule1: AUC at mid dose 0.573 < 0.75; rule2: high-low lower bound -0.04086 <= 0 |
| wavlm_defect_head | D1 | hi | native | 1 | 1.000/1.000/1.000 | 3.576e-07/5.96e-07/5.96e-07 | 0.000 | 0.51-0.95 | 0.750 | too few | rule3: null N_stretch3 AUC 0.955 |
| wavlm_defect_head | D1 | hi | tts | 110 | 0.973/1.000/1.000 | 0.08619/0.2001/0.3463 | 0.209 | 0.39-0.93 | 1.000 | not admitted | rule3: null N_gain_m1 AUC 0.391, N_stretch3 AUC 0.927; rule4: comma control AUC 1.000 |
| wavlm_defect_head | D1 | ta | tts | 110 | 0.982/1.000/1.000 | 0.1499/0.2718/0.3538 | 0.160 | 0.49-0.95 | 0.992 | not admitted | rule3: null N_stretch3 AUC 0.955; rule4: comma control AUC 0.992 |
| wavlm_defect_head | D2 | hi | native | 0 | -/-/- | nan/nan/nan | - | 0.51-0.95 | 0.750 | too few | rule1: AUC at mid dose nan < 0.75; rule2: mean drop not non-decreasing (nan, nan, nan); rule2: high-low lower bound nan <= 0; rule3: null N_stretch3 AUC 0.955 |
| wavlm_defect_head | D2 | hi | tts | 110 | 0.955/0.991/1.000 | 0.0989/0.2224/0.3818 | 0.231 | 0.39-0.93 | 1.000 | not admitted | rule3: null N_gain_m1 AUC 0.391, N_stretch3 AUC 0.927; rule4: comma control AUC 1.000 |
| wavlm_defect_head | D2 | ta | tts | 103 | 0.971/1.000/1.000 | 0.1343/0.2385/0.3331 | 0.153 | 0.49-0.95 | 0.992 | not admitted | rule3: null N_stretch3 AUC 0.955; rule4: comma control AUC 0.992 |
| wavlm_defect_head | D3 | hi | tts | 110 | 0.882/0.850/0.882 | 0.005151/0.005022/0.00548 | 0.000 | 0.39-0.93 | n/a | not admitted | rule2: mean drop not non-decreasing (0.005151, 0.005022, 0.00548); rule3: null N_gain_m1 AUC 0.391, N_stretch3 AUC 0.927 |
| wavlm_defect_head | D3 | ta | tts | 110 | 0.982/0.945/0.955 | 0.02024/0.01625/0.01675 | -0.016 | 0.49-0.95 | n/a | not admitted | rule2: mean drop not non-decreasing (0.02024, 0.01625, 0.01675); rule2: high-low lower bound -0.01594 <= 0; rule3: null N_stretch3 AUC 0.955 |
| wavlm_defect_head | D4 | hi | native | 110 | 0.991/1.000/1.000 | 0.1807/0.3566/0.4686 | 0.240 | 0.51-0.95 | n/a | not admitted | rule3: null N_stretch3 AUC 0.955 |
| wavlm_defect_head | D4 | hi | tts | 110 | 0.991/1.000/1.000 | 0.03908/0.1703/0.433 | 0.343 | 0.39-0.93 | n/a | not admitted | rule3: null N_gain_m1 AUC 0.391, N_stretch3 AUC 0.927 |
| wavlm_defect_head | D4 | ta | native | 71 | 1.000/1.000/1.000 | 0.2501/0.4606/0.5813 | 0.275 | 0.53-0.96 | n/a | too few | rule3: null N_stretch3 AUC 0.958 |
| wavlm_defect_head | D4 | ta | tts | 110 | 0.982/1.000/1.000 | 0.1257/0.2872/0.5123 | 0.333 | 0.49-0.95 | n/a | not admitted | rule3: null N_stretch3 AUC 0.955 |

Nulls not built (rule 3 applied to the built ones only): N_opus32, N_gain_p1, N_gain_m1, N_stretch3, N_world; N_opus32, N_world

Gates run: 48 (declared single tests, no multiplicity correction).

**S1 gate closed: no pause column admitted; later stages use the study's measures only**
