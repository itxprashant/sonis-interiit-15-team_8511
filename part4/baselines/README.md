# Part 4 pronunciation baselines

The PS requires a reproducible public baseline that returns the same fields as the system and is
frozen with it. Both baselines write `clip_id, criterion, score, predicted_word`: one row per manifest
row, never an empty score, and the actual word (or `unclear`) on minimal-pair rows.

| Script | What it is | Status |
|---|---|---|
| `pron_indicconformer_gop.py` | **The declared baseline:** CTC GOP from AI4Bharat IndicConformer. Score = mean sigmoid(GOP) over the PS-contrast sounds. `predicted_word` comes from the higher CTC likelihood, and `unclear` on a tie (τ = 0). | the baseline we told the judges |
| `pron_mms_roundtrip.py` | The midterm stand-in: an MMS-1b-all ASR round trip. Score = 1 − CER; `predicted_word` = the word found in the transcript. | same method as `../pronunciation_baseline/`, fixed to write the actual word |

## Setup

```bash
cd TTSCOMP
python3.11 -m venv baselines/.venv
baselines/.venv/bin/pip install -r baselines/requirements.txt     # the system's pins + onnxruntime, sentencepiece
```

**IndicConformer access.** `ai4bharat/indic-conformer-600m-multilingual` @ `2a77d305` (MIT) is gated, so accept its terms on the Hugging Face Hub once. The baseline then runs the model's own ONNX parts directly (`preprocessor.ts` → `encoder.onnx` → `ctc_decoder.onnx` → the language's 257 outputs), so `trust_remote_code` is not needed.

**Tokenizers.** Text is converted to the model's BPE pieces with its own SentencePiece tokenizers: AI4Bharat/IndicVoices @ `1d4c3cf3`, `artifacts/tokenizers/{hi,ta}_256`. They are downloaded on first use into `baselines/.cache/` and checked against pinned SHA-256s. At load, the code also checks that their 256 pieces equal the model's vocabulary exactly.

## Run

```bash
baselines/.venv/bin/python -m baselines.pron_indicconformer_gop --input_manifest inputs/manifest.csv \
    --output_scores baseline_ic.csv [--details details.csv]
baselines/.venv/bin/python -m baselines.pron_mms_roundtrip --input_manifest inputs/manifest.csv \
    --output_scores baseline_rt.csv [--details details.csv]
```

## Checks

```bash
baselines/.venv/bin/python -m pytest baselines/tests -q
# the fixed round trip reproduces the midterm baseline's scores and decisions on PART_4_DS
baselines/.venv/bin/python -m baselines.pron_mms_roundtrip --input_manifest ../PART_4_DS/inputs/manifest.csv \
    --output_scores baselines/validation/part4ds_scores.csv
baselines/.venv/bin/python -m baselines.tests.check_regression --new baselines/validation/part4ds_scores.csv \
    --manifest ../PART_4_DS/inputs/manifest.csv
```
