# xlit_mlm_large: MuRIL-large as the transliteration reranker's MLM (2 Dec)

**Question.** The tagger moves to MuRIL-large if it wins (tagger/experiments/final_v7/OVERNIGHT_2DEC.md). Does the IndicXlit + MuRIL rerank
(`frontend/common/xlit_rerank.py`, also the sense picker's MLM) read romanised Hindi / Tamil better with MuRIL-large's masked LM?

**Inputs.** Dakshina v1.0 romanised sentences, **dev** split (`<lang>.romanized.rejoined.dev.{roman,native}.txt`), first N sentences per
language; IndicXlit (`$XLIT_MODEL_DIR`); MLM = MuRIL-base (`$MURIL_DIR`) vs MuRIL-large with its MLM head (`google/muril-large-cased`).
LAM = 0.2 (tuned for base) and a small sweep for large on the same dev sentences.

**Read.** Word exact match (punctuation stripped, NFC) per language and MLM; ms per sentence. The test split is not read.

`eval.py`, `job.sh`.
