# 06 — Zero-shot codebook: retrieve the cascade's native donor from a bank by speaker similarity

**Status: kept in modified form.** Donor retrieval from a per-language bank is part of the final pipeline
(`src/inference/` donor retrieval; bank in `bank/`). What changed afterwards: the bank was rebuilt with a quality floor
(UTMOSv2) and k-medoids coverage at 1,000 speakers per language (500 per gender), Bhojpuri was added from Vaani only,
and both models were TRAINED with retrieved donors (round 2). The embedding (language-mean-centred ECAPA), the
same-person guard and the "nearest donor of the same language and gender" rule come from this experiment.

## What was tried

In the round-1 prompt-side cascade (enrollment + 0.3 s + a native speaker's clips converted into the enrolled voice by
Seed-VC, as the OmniVoice prompt), the native donor was a fixed IndicTTS studio artist. Here the donor is retrieved
from a bank of native speakers per language, searched by speaker similarity to the enrollment. Base OmniVoice and
base Seed-VC, nothing trained, 360 v4 items, same texts and seeds.

| Choice | Value |
|---|---|
| Bank | round-1 OmniVoice training pool (transcribed, quality-filtered; no dev / v4 speaker), native-region filter (Hindi: Hindi-belt states; Tamil: Tamil Nadu / Puducherry; English: Svarah + IndicTTS-English): hi 3,192 / ta 2,769 / en 767 speakers |
| Native part per donor | clips 3-10 s, highest SNR first, total <= 10 s, >= 6 s |
| Ranking embedding | lowest mean EER among ECAPA, WavLM-SV, CAM++ (raw or language-mean-centred) on 300 bank speakers per language: **centred ECAPA** |
| Same-person guard | drop candidates above a similarity threshold: hi / ta at FAR 0.1 %, en at the EER threshold ("mixed") |
| Systems | `mix` (IndicTTS donor), `cb_rand` (random same-gender bank donor: the control), `cb_nn` (nearest), `cb_top5` (5 nearest converted, keep the one whose converted part is closest to the enrollment by ECAPA) |
| Leakage | excess donor similarity = ECAPA(output, donor) − ECAPA(enrollment, donor) |

## Code (`code/`)

`paths.py` (reads the round-1 project read-only), `codebook.py` (plan / export / embed / eer / query),
`prompts.py` (build / rerank / mix of the v4 prompt sets), `eval_cb.py` (generate + score), `table.py`, `report.py`.
Order: `codebook.py plan` -> `export` (CPU shards) -> `embed` (EER + queries) -> `prompts.py` -> `eval_cb.py` ->
`table.py`.

## Outcome

Nearest donor vs random bank donor (hi + ta targets, n = 240): WavLM-SV **+0.0044 [+0.0018, +0.0071]**, CER not
significantly different. The ranking embedding chosen here, language-mean-centred ECAPA, had the lowest mean EER of the
candidates (3.4 %). The bank's phone-quality recordings motivated the UTMOSv2 quality floor of the later bank.
Best-of-top-5 did not improve WavLM-SV over nearest. Retrieval kept; reranking dropped. Compute ~1.4 A100-hours.
