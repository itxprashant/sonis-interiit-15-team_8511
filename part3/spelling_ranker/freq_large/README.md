# Final spelling ranker: LoRA r16 on raw MuRIL-large + word frequency (2 Dec)

Picks the native spelling (Devanagari / Tamil) of a romanised Hindi / Tamil word among IndicXlit's candidates, in its sentence.
Built on the **untrained MuRIL-large** (the same frozen base as the final tagger), so the pipeline holds one MuRIL-large and swaps
LoRA adapters. Research, ablations and every number: `research/spelling_ranker/RESULTS.md` sections 17-21 (laptop copy).

## Weights (cluster)

| what | path |
|---|---|
| run folder (training job 243639) | `/path/to/workdir/member_b/translit_abl2/runs/final_lora16_large/` |
| LoRA + head + frequency MLP, as trained (load this) | `<run>/best.pt` |
| the same LoRA as a peft folder / the head alone | `<run>/adapter/`, `<run>/head.pt` |
| base encoder (untrained MuRIL-large) | `/path/to/workdir/member_a/models/encoders/muril-large-cased` |
| frequency table | `data/freq_table.json.gz` here (same file as `.../member_b/translit_abl2/freq_table.json.gz`) |
| dev / test scores, training log | `<run>/final.json`, `<run>/log.json`, `<run>/scores_*.json.gz` |

## Results (job 243639, best checkpoint = step 17,500 of 20,000, dev mean 90.60)

Share of words with the right spelling (sound-equivalent spellings count). "IndicXlit first" = no ranker; "reachable" = the right
spelling is among IndicXlit's 16 at all (the ceiling).

| set | ranker hi / ta | IndicXlit first hi / ta | reachable hi / ta | previous best (base MuRIL, fq_k6_s2) hi / ta |
|---|---|---|---|---|
| eval test (real chat, frozen) | **98.76 / 98.52** | 93.07 / 91.85 | 100 / 100 | 98.05 / 98.52 |
| eval dev | 97.12 / 94.24 | 89.73 / 90.05 | 99.14 / 96.34 | 96.45 / 94.76 |
| Dakshina test (people typing) | **87.38 / 83.49** | 84.48 / 79.79 | 92.67 / 87.47 | 86.70 / 82.62 |
| Dakshina dev | 87.55 / 83.22 | 84.36 / 79.65 | 92.66 / 87.35 | 86.88 / 82.29 |

Reloaded through `ranker.py` (`check.py`, job 244576): eval dev 97.12 / 94.24, identical to training; eval test 98.76 / 97.78
(one Tamil word of 135 flips, bf16 batch padding). Fallback gate on eval (prob < 0.8 or unknown word): sends 7.6-10.0% of Hindi and
4.4-5.2% of Tamil words and catches 43-53% of Hindi and 55-100% of Tamil ranker errors. This model is more confident than the one the
gate was tuned on; raise `P_MIN` (e.g. 0.9) to send more.

## Use

```python
from spelling_ranker.freq_large.ranker import FreqRanker
rk = FreqRanker.load(RUN_DIR, MURIL_LARGE)            # cuda if available
out = rk.rank("hi", ctx, [(i, "chhodkar", xlit16)])   # xlit16 = IndicXlit's 16 (native, score), IndicXlit's order
out[0] -> {pick, index (in the 16), prob, count, fallback, options}
```

`ctx` is the reply's words with each romanised hi/ta word already replaced by its `function_words.tsv` form or IndicXlit's first
choice, English words as typed: exactly how `frontend/common/xlit_rerank.Transliterator.reply` builds it and how the training
decisions were built (24 words kept each side). Function words (table) and names (`names.tsv` path) never reach the ranker.

## What it does per word

1. IndicXlit's 16 candidates, sorted by `xlit_score + w * log(count + 0.5)`, `w` = 0.2 hi / 0.3 ta, `count` = background + 5 x chat
   counts of the candidate's sound key (`keys.eq2`). Keep the top 6. (log vs other curves: RESULTS.md section 21; log ties best.)
2. Each of the 6 is scored with `[CLS] left CANDIDATE right [SEP] typed [SEP]` through MuRIL-large + LoRA (r16, alpha 32, query and value),
   mean-pooled over the candidate's pieces -> `Linear(1024, 1)` + `a x xlit_score` + `MLP(8 frequency features)`.
3. Softmax over the 6 -> `pick`, `prob`.
4. **Fallback gate:** `fallback = prob < 0.8 OR count(pick) == 0`. Those words go to the Gemma 4 E4B fallback (prompted, no options
   given). Measured with the previous base-size ranker (RESULTS.md section 20): sends 12 / 10% of real-chat words (hi / ta) and catches
   75% of the ranker's errors; on Dakshina it sends 17.5 / 24.5% and catches 65 / 70%. E4B's own accuracy on those words is not measured yet.

## Training

`train/final.sh` -> `train/abl4.py lora16_large` (arm added in `train/abl3.py`: `BASE_ENC` = raw MuRIL-large). Data
`translit_final/data/final/train_nat.jsonl` (567,902 decisions; 291k with Gemma 4 31B labels, the rest native-corpus spellings),
best checkpoint by the mean over eval-dev and Dakshina-dev (hi, ta), 20k steps x 32, seed 2, top 6, frequency features on
(leave-one-out counts, dropped for 15% of rows). `train/freq_table_build.py` built the table. `check.py` loads the weights through
`ranker.py` and rescoring a test file must match the run's `final.json`.

**Provenance to settle before release:** the frequency table's Hindi `instruct` counts include IndicInstruct `lm_sys`
(LMSYS-Chat, closed-model replies). Only word counts are used, but PS section 9 may still count it; rebuild without it if so.
