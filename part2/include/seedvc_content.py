"""Content encoders for Seed-VC (training and inference use the same function).

  ws  whisper-small encoder, last layer, 768-d at 50 Hz (Seed-VC v1 as released)
  it  indic-transcribe-flex FastConformer encoder (32 layers, 1024-d, 8x subsampling = 12.5 Hz), output of layer
      `layer` (1-based; -1 = last). Weights frozen, bf16.
build(kind, device, layer) -> (fn, dim); fn(waves_16k [B, N] float, lengths_16k [B] long) -> [B, T, dim] float32.
Lengths of padded rows only matter for masking; the time axis stays proportional to the padded audio, which is
what Seed-VC's length regulator assumes when it interpolates content frames onto mel frames.
"""
import sys

import torch

from include import config as C

IT_DIR = C.MODELS_DIR / "indic-transcribe-flex"
WS_DIR = C.MODEL["whisper-small"]


def build(kind, device, layer=-1):
    if kind == "ws":
        from transformers import AutoFeatureExtractor, WhisperModel
        model = WhisperModel.from_pretrained(str(WS_DIR)).to(device).eval()
        del model.decoder
        fe = AutoFeatureExtractor.from_pretrained(str(WS_DIR))

        @torch.no_grad()
        def fn(waves_16k, lengths_16k=None):
            # log-mel STFT on the GPU (transformers >= 4.38 `device`); same features, frees the 4 CPUs
            inp = fe([w.cpu().numpy() for w in waves_16k], return_tensors="pt", return_attention_mask=True,
                     sampling_rate=16000, device=str(device))
            feats = model._mask_input_features(inp.input_features, attention_mask=inp.attention_mask).to(device)
            out = model.encoder(feats.to(model.encoder.dtype), return_dict=True).last_hidden_state.float()
            return out[:, :waves_16k.size(-1) // 320 + 1]

        return fn, 768

    if kind == "it":
        sys.path.insert(0, str(IT_DIR))
        from feature_extraction_indic_canary import IndicCanaryFeatureExtractor
        from modeling_indic_canary import IndicCanaryForConditionalGeneration
        full = IndicCanaryForConditionalGeneration.from_pretrained(str(IT_DIR), torch_dtype=torch.bfloat16)
        enc = full.model.encoder.to(device).eval()
        del full
        n = len(enc.layers) if layer in (-1, None) else int(layer)
        enc.layers = enc.layers[:n]                      # layers above `n` are never needed
        fe = IndicCanaryFeatureExtractor.from_pretrained(str(IT_DIR), device=device)
        min_len = fe.sample_rate                         # the model was trained on >= 1 s inputs

        @torch.no_grad()
        def fn(waves_16k, lengths_16k=None):
            B, N = waves_16k.shape
            if lengths_16k is None:
                lengths_16k = torch.full((B,), N, dtype=torch.long, device=waves_16k.device)
            if N < min_len:
                waves_16k = torch.nn.functional.pad(waves_16k, (0, min_len - N))
            feats, feat_lens = fe(waves_16k.to(device).float(), lengths_16k.clamp(min=min_len).to(device))
            mask = (torch.arange(feats.size(2), device=device)[None, :] < feat_lens[:, None]).long()
            return enc(feats, attention_mask=mask).last_hidden_state.float()

        return fn, 1024

    raise ValueError(f"unknown content encoder {kind!r}")
