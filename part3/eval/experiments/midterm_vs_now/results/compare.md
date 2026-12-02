# Mid-term (12 Nov) vs now: every existing set

Same scorer for every system (today's). Exposure of each set: README.md.

## clean_test

replies: {'hi-en': 269, 'ta-en': 250}

Text (strict Appendix B verdict), all / hi-en / ta-en:

| system | facts | names | others | reply score |
|---|---|---|---|---|
| mid-term, gold tags | 96.6 / 97.7 / 95.4 | 92.0 / 93.1 / 90.8 | 65.8 / 62.7 / 68.7 | 95.9 / 96.7 / 95.1 |
| now regex, gold tags | 96.0 / 97.2 / 94.4 | 92.0 / 93.1 / 90.8 | 87.9 / 89.0 / 86.9 | 95.4 / 96.5 / 94.2 |
| now planner, gold tags | 95.7 / 96.8 / 94.4 | 92.0 / 93.1 / 90.8 | 87.9 / 89.0 / 86.9 | 95.2 / 96.3 / 94.2 |
| mid-term (V2 + regex) | 94.9 / 96.4 / 93.1 | 91.6 / 92.4 / 90.8 | 64.0 / 61.4 / 66.4 | 94.0 / 95.6 / 92.4 |
| V2 + today's renderer | 94.2 / 96.0 / 92.1 | 91.6 / 92.4 / 90.8 | 83.2 / 84.7 / 81.8 | 93.5 / 95.3 / 91.4 |
| now (B0+attrs + regex) | 94.9 / 96.0 / 93.6 | 91.6 / 92.4 / 90.8 | 85.0 / 85.8 / 84.4 | 94.6 / 95.3 / 93.8 |
| now + planner P1 | 94.7 / 95.6 / 93.6 | 91.6 / 92.4 / 90.8 | 85.0 / 85.8 / 84.4 | 94.5 / 95.1 / 93.8 |
| sarvam-m baseline | 63.5 / 77.1 / 47.1 | 79.3 / 94.7 / 63.8 | 49.5 / 58.6 / 41.0 | 65.4 / 80.0 / 49.7 |

Heard (TTS -> ASR core_native); the mid-term headline 'facts and names' = heard reply score; all / hi-en / ta-en:

| system | facts heard | names heard | reply score heard |
|---|---|---|---|
| mid-term (V2 + regex) | 90.8 / 94.3 / 86.5 | 95.8 / 96.2 / 95.4 | 91.2 / 94.4 / 87.7 |
| now (B0+attrs + regex) | 90.8 / 93.6 / 87.3 | 95.8 / 95.4 / 96.2 | 91.7 / 94.2 / 89.0 |
| now + planner P1 | 90.5 / 93.2 / 87.3 | 95.8 / 95.4 / 96.2 | 91.5 / 94.0 / 89.0 |
| sarvam-m baseline | 62.2 / 77.3 / 44.0 | 95.0 / 98.5 / 91.5 | 67.6 / 80.4 / 53.8 |
| gold text (TTS/ASR ceiling) | 95.7 / 98.9 / 91.9 | 96.2 / 96.9 / 95.4 | 95.9 / 98.7 / 92.9 |

Paired difference vs the mid-term system (reply score, bootstrap 95% over replies):

- now regex, text: +0.6 [-0.9, +2.1]
- now + planner, text: +0.5 [-1.0, +2.0]
- now regex, heard: +0.5 [-1.4, +2.6]
- now + planner, heard: +0.4 [-1.5, +2.4]

## handwritten_all

replies: {'hi-en': 50, 'ta-en': 50}

Text (strict Appendix B verdict), all / hi-en / ta-en:

| system | facts | names | others | reply score |
|---|---|---|---|---|
| mid-term, gold tags | 88.0 / 88.3 / 87.8 | 84.2 / 96.0 / 75.0 | 79.8 / 76.4 / 83.2 | 87.6 / 87.9 / 87.2 |
| now regex, gold tags | 88.4 / 89.0 / 87.8 | 84.2 / 96.0 / 75.0 | 83.5 / 81.3 / 85.6 | 87.6 / 88.5 / 86.6 |
| now planner, gold tags | 88.4 / 89.0 / 87.8 | 84.2 / 96.0 / 75.0 | 83.9 / 82.1 / 85.6 | 87.6 / 88.5 / 86.6 |
| mid-term (V2 + regex) | 82.9 / 82.1 / 83.7 | 82.5 / 96.0 / 71.9 | 73.4 / 73.2 / 73.6 | 83.3 / 82.8 / 83.8 |
| V2 + today's renderer | 82.5 / 82.1 / 83.0 | 82.5 / 96.0 / 71.9 | 76.2 / 78.0 / 74.4 | 82.8 / 82.8 / 82.8 |
| now (B0+attrs + regex) | 85.3 / 86.9 / 83.7 | 84.2 / 96.0 / 75.0 | 77.0 / 78.0 / 76.0 | 85.6 / 87.3 / 83.9 |
| now + planner P1 | 85.3 / 86.9 / 83.7 | 84.2 / 96.0 / 75.0 | 77.4 / 78.9 / 76.0 | 85.6 / 87.3 / 83.9 |
| sarvam-m baseline | 55.1 / 63.4 / 46.9 | 77.2 / 100.0 / 59.4 | 59.7 / 65.9 / 53.6 | 58.7 / 69.9 / 47.4 |

Heard (TTS -> ASR core_native); the mid-term headline 'facts and names' = heard reply score; all / hi-en / ta-en:

| system | facts heard | names heard | reply score heard |
|---|---|---|---|
| mid-term (V2 + regex) | 79.1 / 81.4 / 76.9 | 98.2 / 100.0 / 96.9 | 82.6 / 82.8 / 82.4 |
| now (B0+attrs + regex) | 82.9 / 85.5 / 80.3 | 96.5 / 100.0 / 93.8 | 85.4 / 86.8 / 83.9 |
| now + planner P1 | 82.9 / 85.5 / 80.3 | 96.5 / 100.0 / 93.8 | 85.4 / 86.8 / 83.9 |
| sarvam-m baseline | 55.1 / 64.8 / 45.6 | 94.7 / 100.0 / 90.6 | 62.3 / 70.8 / 53.7 |
| gold text (TTS/ASR ceiling) | 89.4 / 90.3 / 88.4 | 100.0 / 100.0 / 100.0 | 92.0 / 92.2 / 91.8 |

Paired difference vs the mid-term system (reply score, bootstrap 95% over replies):

- now regex, text: +2.3 [-0.0, +4.8]
- now + planner, text: +2.3 [-0.0, +4.8]
- now regex, heard: +2.8 [+0.2, +5.4]
- now + planner, heard: +2.8 [+0.2, +5.4]

## devr_hold

replies: {'hi-en': 186, 'ta-en': 203}

Text (strict Appendix B verdict), all / hi-en / ta-en:

| system | facts | names | others | reply score |
|---|---|---|---|---|
| mid-term, gold tags | 89.6 / 93.9 / 85.6 | 97.2 / 98.9 / 95.2 | 51.6 / 54.4 / 49.3 | 91.0 / 94.8 / 87.7 |
| now regex, gold tags | 88.5 / 91.6 / 85.6 | 97.2 / 98.9 / 95.2 | 63.3 / 69.2 / 58.6 | 90.2 / 93.1 / 87.7 |
| now planner, gold tags | 88.0 / 91.3 / 85.0 | 97.2 / 98.9 / 95.2 | 81.2 / 88.8 / 75.3 | 89.8 / 92.5 / 87.3 |
| mid-term (V2 + regex) | 85.3 / 88.1 / 82.7 | 97.2 / 98.9 / 95.2 | 49.5 / 53.8 / 46.0 | 87.8 / 90.2 / 85.5 |
| V2 + today's renderer | 84.2 / 85.8 / 82.7 | 97.2 / 98.9 / 95.2 | 56.0 / 62.1 / 51.2 | 87.0 / 88.5 / 85.6 |
| now (B0+attrs + regex) | 85.7 / 88.1 / 83.6 | 97.2 / 98.9 / 95.2 | 64.1 / 69.8 / 59.5 | 88.5 / 90.4 / 86.8 |
| now + planner P1 | 85.9 / 88.1 / 83.9 | 97.2 / 98.9 / 95.2 | 78.9 / 87.0 / 72.6 | 88.6 / 90.4 / 87.0 |

Paired difference vs the mid-term system (reply score, bootstrap 95% over replies):

- now regex, text: +0.8 [-1.5, +3.0]
- now + planner, text: +0.9 [-1.3, +3.2]

dev-R meaning verdict (the planted item came out with the right meaning), all / hi-en / ta-en:

| system | meaning verdict |
|---|---|
| mid-term, gold tags | 71.8 / 70.2 / 73.3 |
| now regex, gold tags | 80.7 / 80.4 / 80.9 |
| now planner, gold tags | 96.2 / 96.7 / 95.7 |
| mid-term (V2 + regex) | 71.5 / 73.9 / 69.3 |
| V2 + today's renderer | 76.1 / 78.4 / 74.0 |
| now (B0+attrs + regex) | 80.8 / 82.0 / 79.8 |
| now + planner P1 | 94.1 / 95.1 / 93.1 |
| gold text (verdict control) | 98.9 / 99.6 / 98.2 |

## clean_validation

replies: {'hi-en': 614, 'ta-en': 573}

Text (strict Appendix B verdict), all / hi-en / ta-en:

| system | facts | names | others | reply score |
|---|---|---|---|---|
| mid-term, gold tags | 95.6 / 97.6 / 93.3 | 90.8 / 94.1 / 87.5 | 66.7 / 63.8 / 69.4 | 94.9 / 97.2 / 92.5 |
| now regex, gold tags | 96.2 / 97.7 / 94.5 | 90.8 / 94.1 / 87.5 | 90.5 / 91.3 / 89.8 | 95.2 / 97.3 / 93.0 |
| now planner, gold tags | 96.2 / 97.7 / 94.5 | 90.8 / 94.1 / 87.5 | 90.6 / 91.4 / 90.0 | 95.2 / 97.3 / 93.0 |
| mid-term (V2 + regex) | 93.9 / 96.5 / 90.8 | 90.6 / 93.8 / 87.5 | 66.5 / 63.5 / 69.2 | 92.7 / 95.6 / 89.7 |
| V2 + today's renderer | 94.5 / 96.6 / 92.0 | 90.6 / 93.8 / 87.5 | 86.6 / 87.3 / 86.0 | 93.0 / 95.7 / 90.1 |
| now (B0+attrs + regex) | 95.4 / 97.0 / 93.6 | 90.6 / 93.8 / 87.5 | 88.7 / 89.4 / 88.0 | 94.5 / 96.6 / 92.3 |
| now + planner P1 | 95.4 / 97.0 / 93.6 | 90.6 / 93.8 / 87.5 | 88.7 / 89.4 / 88.1 | 94.5 / 96.6 / 92.3 |

Paired difference vs the mid-term system (reply score, bootstrap 95% over replies):

- now regex, text: +1.8 [+0.9, +2.7]
- now + planner, text: +1.8 [+0.9, +2.7]

## devr_tune

replies: {'hi-en': 443, 'ta-en': 480}

Text (strict Appendix B verdict), all / hi-en / ta-en:

| system | facts | names | others | reply score |
|---|---|---|---|---|
| mid-term, gold tags | 87.0 / 94.1 / 80.6 | 96.2 / 97.6 / 94.9 | 49.2 / 49.9 / 48.7 | 88.7 / 95.0 / 82.9 |
| now regex, gold tags | 85.7 / 92.1 / 79.9 | 96.2 / 97.6 / 94.9 | 59.9 / 62.1 / 58.0 | 87.9 / 93.8 / 82.5 |
| now planner, gold tags | 85.6 / 91.8 / 79.9 | 96.2 / 97.6 / 94.9 | 80.5 / 85.7 / 76.1 | 87.8 / 93.6 / 82.5 |
| mid-term (V2 + regex) | 84.6 / 91.7 / 78.3 | 95.5 / 96.6 / 94.4 | 49.7 / 50.6 / 49.1 | 86.5 / 92.6 / 80.9 |
| V2 + today's renderer | 83.4 / 89.7 / 77.8 | 95.5 / 96.6 / 94.4 | 57.0 / 58.4 / 55.8 | 85.9 / 91.5 / 80.7 |
| now (B0+attrs + regex) | 83.3 / 89.2 / 78.0 | 95.5 / 96.6 / 94.4 | 61.1 / 59.7 / 62.3 | 86.0 / 90.8 / 81.6 |
| now + planner P1 | 83.3 / 89.2 / 78.0 | 95.5 / 96.6 / 94.4 | 80.2 / 82.4 / 78.4 | 86.0 / 90.8 / 81.6 |

Paired difference vs the mid-term system (reply score, bootstrap 95% over replies):

- now regex, text: -0.5 [-1.6, +0.5]
- now + planner, text: -0.5 [-1.6, +0.5]

dev-R meaning verdict (the planted item came out with the right meaning), all / hi-en / ta-en:

| system | meaning verdict |
|---|---|
| mid-term, gold tags | 70.8 / 68.0 / 73.3 |
| now regex, gold tags | 80.8 / 78.8 / 82.6 |
| now planner, gold tags | 98.3 / 98.8 / 97.9 |
| mid-term (V2 + regex) | 71.5 / 70.3 / 72.6 |
| V2 + today's renderer | 77.0 / 76.8 / 77.3 |
| now (B0+attrs + regex) | 77.1 / 73.7 / 80.2 |
| now + planner P1 | 93.3 / 91.6 / 94.7 |
| gold text (verdict control) | 98.3 / 98.6 / 98.0 |

