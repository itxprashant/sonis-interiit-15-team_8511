"""Baseline: microsoft/wavlm-base-plus-sv (WavLM x-vector), cosine similarity of utterance embeddings.

HFXVector is the generic transformers x-vector wrapper; WavLMSV (the baseline) and
UniSpeechSATSV (second model, embedders.py) are pinned instances of it.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

MODEL_ID = "microsoft/wavlm-base-plus-sv"
REVISION = "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"
# SHA-256 of pytorch_model.bin as listed by the Hugging Face LFS tree (verified again after download)
EXPECTED_SHA256 = "e906bce2fa42fb497a1d1a9ecf81548adb7e03b12a5644e32d2f42f0d6500fad"
MIN_SECONDS = 0.5
MAX_SECONDS = 20.0


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class HFXVector:
    model_id = MODEL_ID
    revision = REVISION
    expected_sha256 = EXPECTED_SHA256
    cls_name = "WavLMForXVector"
    name = "wavlm_sv"

    def __init__(self, device: str = "cpu", verify_sha: bool = False):
        import torch
        import transformers
        from huggingface_hub import snapshot_download
        from transformers import AutoFeatureExtractor

        self.torch = torch
        torch.manual_seed(0)
        path = snapshot_download(self.model_id, revision=self.revision)
        if verify_sha:
            got = sha256_file(Path(path) / "pytorch_model.bin")
            if self.expected_sha256 and got != self.expected_sha256:
                raise RuntimeError(f"checkpoint sha256 mismatch: {got}")
        self.fe = AutoFeatureExtractor.from_pretrained(path)
        self.model = getattr(transformers, self.cls_name).from_pretrained(path).to(device).eval()
        self.device = device

    def embed(self, audio: np.ndarray) -> np.ndarray | None:
        """L2-normalised x-vector for a 16 kHz mono waveform, or None if shorter than MIN_SECONDS."""
        torch = self.torch
        a = np.asarray(audio, dtype=np.float32)[: int(MAX_SECONDS * 16000)]
        if len(a) < int(MIN_SECONDS * 16000) or not np.all(np.isfinite(a)) or np.abs(a).max() < 1e-6:
            return None
        inp = self.fe(a, sampling_rate=16000, return_tensors="pt", padding=True)
        with torch.inference_mode():
            emb = self.model(**{k: v.to(self.device) for k, v in inp.items()}).embeddings[0]
        return torch.nn.functional.normalize(emb.float(), dim=-1).cpu().numpy()

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))


class WavLMSV(HFXVector):
    """The baseline (microsoft/wavlm-base-plus-sv)."""
