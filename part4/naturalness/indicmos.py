"""IndicMOS baseline (Interspeech 2024), ported to run without s3prl/torchaudio.

Weights: SYSPIN/IndicMOS on Hugging Face (CC-BY-4.0), pinned revision below.
Model, as in its infer_indicmos.py: IndicWav2Vec base (fairseq wav2vec 2.0 base)
-> last Transformer layer -> mean over frames -> one linear layer -> MOS.

The released joint predictor was trained on Hindi, Telugu, Marathi, Kannada,
Bengali, English and Chhattisgarhi. Tamil is NOT among them.

Port: the wav2vec 2.0 weights load into the fairseq-compatible module vendored
with SpeechMOS (third_party/speechmos), whose parameter names match the
checkpoint exactly. verify_port() cross-checks it against transformers'
Wav2Vec2Model loaded from the same weights.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parent.parent
REPO_ID = "SYSPIN/IndicMOS"
REVISION = "8270effb5cb59b0fde53d5458df5948b13f406d9"
SSL_FILE = "indicw2v_base_pretrained.pt"
HEAD_FILE = "joint_indicw2v_base.pt"
MIN_SAMPLES = 8000


def _download(name: str) -> Path:
    local = REPO_ROOT / "data" / "indicmos" / name
    if local.exists():
        return local
    return Path(hf_hub_download(REPO_ID, name, revision=REVISION))


def _load(name: str) -> dict:
    # The checkpoints hold only tensors and plain dicts, so weights_only is safe.
    return torch.load(_download(name), map_location="cpu", weights_only=True)


def _fairseq_wav2vec2():
    sys.path.insert(0, str(REPO_ROOT / "third_party" / "speechmos"))
    from speechmos.utmos22.fairseq_alt import Wav2Vec2Model  # vendored, MIT

    model = Wav2Vec2Model()
    weights = _load(SSL_FILE)["model_weight"]
    unused = {k for k in weights if k.split(".")[0] in ("final_proj", "project_q", "quantizer")}
    model.load_state_dict({k: v for k, v in weights.items() if k not in unused}, strict=True)
    return model.eval()


class IndicMosScorer:
    """Baseline scorer. score(wave16k) -> MOS-like value."""

    def __init__(self) -> None:
        self.encoder = _fairseq_wav2vec2()
        head = _load(HEAD_FILE)
        self.weight, self.bias = head["linear.weight"][0], head["linear.bias"][0]

    @torch.inference_mode()
    def embed(self, wave16k: np.ndarray) -> torch.Tensor:
        """Mean over frames of the last layer: (768,)"""
        if len(wave16k) < MIN_SAMPLES:
            wave16k = np.pad(wave16k, (0, MIN_SAMPLES - len(wave16k)))
        hidden = self.encoder(torch.from_numpy(wave16k).float().unsqueeze(0))  # (1, frames, 768)
        return hidden[0].mean(dim=0)

    def score(self, wave16k: np.ndarray) -> float:
        return float(self.embed(wave16k) @ self.weight + self.bias)


def _hf_wav2vec2():
    """Same weights in transformers' Wav2Vec2Model, mapped key by key (for the cross-check)."""
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    config = Wav2Vec2Config(
        hidden_size=768, num_hidden_layers=12, num_attention_heads=12, intermediate_size=3072,
        feat_extract_norm="group", conv_bias=False, do_stable_layer_norm=False,
        num_conv_pos_embeddings=128, num_conv_pos_embedding_groups=16,
        hidden_dropout=0.0, attention_dropout=0.0, activation_dropout=0.0,
        feat_proj_dropout=0.0, layerdrop=0.0, mask_time_prob=0.0,
    )
    model = Wav2Vec2Model(config).eval()
    src = _load(SSL_FILE)["model_weight"]
    target_keys = set(model.state_dict())
    mapped = {}
    for key, value in src.items():
        k = key
        if k.startswith(("final_proj", "project_q", "quantizer", "mask_emb")):  # pre-training only
            continue
        k = k.replace("mask_emb", "masked_spec_embed")
        k = k.replace("post_extract_proj", "feature_projection.projection")
        if k.startswith("layer_norm."):
            k = "feature_projection." + k
        if k.startswith("feature_extractor.conv_layers."):
            parts = k.split(".")  # feature_extractor.conv_layers.i.j.param
            k = f"feature_extractor.conv_layers.{parts[2]}." + ("conv" if parts[3] == "0" else "layer_norm") + f".{parts[4]}"
        k = k.replace("self_attn_layer_norm", "layer_norm").replace("self_attn.", "attention.")
        k = k.replace(".fc1.", ".feed_forward.intermediate_dense.").replace(".fc2.", ".feed_forward.output_dense.")
        if k.startswith("encoder.pos_conv.0."):
            leaf = k.split(".")[-1]
            options = {
                "bias": ["encoder.pos_conv_embed.conv.bias"],
                "weight_g": ["encoder.pos_conv_embed.conv.weight_g",
                             "encoder.pos_conv_embed.conv.parametrizations.weight.original0"],
                "weight_v": ["encoder.pos_conv_embed.conv.weight_v",
                             "encoder.pos_conv_embed.conv.parametrizations.weight.original1"],
            }[leaf]
            k = next(o for o in options if o in target_keys)
        mapped[k] = value
    missing = target_keys - set(mapped)
    extra = set(mapped) - target_keys
    if missing or extra:
        raise RuntimeError(f"key mapping incomplete: missing {sorted(missing)[:5]} extra {sorted(extra)[:5]}")
    model.load_state_dict(mapped, strict=True)
    return model


@torch.inference_mode()
def verify_port(wave16k: np.ndarray) -> float:
    """Max absolute difference of last-layer features between the two implementations."""
    ours = _fairseq_wav2vec2()(torch.from_numpy(wave16k).float().unsqueeze(0))
    ref = _hf_wav2vec2()(torch.from_numpy(wave16k).float().unsqueeze(0)).last_hidden_state
    return float((ours - ref).abs().max())


if __name__ == "__main__":
    from naturalness.common import load_audio_16k

    samples = sorted((REPO_ROOT / "data" / "indicmos" / "sample_audio").glob("*.wav"))
    wave = load_audio_16k(samples[0])
    print(f"port check, max |difference| of last-layer features: {verify_port(wave):.2e}")
    scorer = IndicMosScorer()
    for path in samples:
        print(f"{path.name}: IndicMOS {scorer.score(load_audio_16k(path)):.3f}")
