# lora_extract: how close can a LoRA adapter on raw MuRIL get to C3? (2 Dec)

**Question.** C3 is a full fine-tune (B_s4 from MuRIL-base, then 8k warm steps). For each encoder Linear that LoRA wraps
(query / key / value / dense), the best rank-r adapter in Frobenius norm is the truncated SVD of dW = W_C3 - W_MuRIL (Eckart-Young). How
much of dW does rank r hold, and what dev macro-F1 does the extracted model reach before any training? If high, start LoRA training from
the extracted adapter instead of from zero (Member A's idea).

**Inputs.** `$W/final_v7/runs/C3/ckpt_8000.pt`, MuRIL-base-cased, v5dev (`data_c2f/v5dev.jsonl`, the labels C3 was selected on).

**Arms.** r in 16, 64, 128, 256, each three ways: `c3rest` (embeddings, LayerNorms, biases and heads from C3; only the wrapped matrices are
low rank) `lnbias` (as c3rest but MuRIL's word embeddings: the adapter plus ~0.6M small tensors), and `pure` (everything in the encoder except the adapters from MuRIL, heads from C3: a true adapter on the shared base).

**Read.** Energy share of dW kept per rank (median over layers), and dev macro-F1 per arm against C3's own (same code, same dev).
No criterion: a measurement that decides whether the extracted init is worth a training run.

`extract.py` (the measurement; `--save-init R` writes the rank-R adapter as a LoRA checkpoint for `train.py --init-lora`), `job.sh`.

**Result 1 (2 Dec, job 239279).** Energy of dW kept (median over layers): r16 0.28, r64 0.58, r128 0.76, r256 0.91. Dev macro-F1 with no
training: C3 0.9573; c3rest r16 0.888, r64 0.9596, r128 0.9605, r256 0.9578; pure r16 0.569, r64 0.806, r128 0.852, r256 0.860. The
non-adapter tensors matter (layer 11 output LayerNorm weight moved 167%), so a LoRA that matches C3 trains LayerNorms and biases too
(`train.py --lora-train-norms`). The rank-r adapter save crashed (adapters left on the CPU); fixed, rerun with the lnbias arm.
