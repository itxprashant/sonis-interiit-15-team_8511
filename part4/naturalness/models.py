"""Acoustic models used for naturalness.

* UtmosScorer       the baseline: UTMOS22 "strong" (SpeechMOS port), used unchanged.
* SslPooledFeatures our encoder side: a frozen self-supervised speech model whose
                    every layer is pooled over time (mean and std). A small head
                    trained on MANGO sits on top (see head.py).
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
UTMOS_URL = (
    "https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/"
    "utmos22_strong_step7459_v1.pt"
)

ENCODERS = {
    # name: (Hugging Face id, pinned revision)
    "mms-300m": ("facebook/mms-300m", "4ee317ce793c53dbc041fc4376c7558292dd38dc"),
    "wavlm-base-plus": ("microsoft/wavlm-base-plus", "4c66d4806a428f2e922ccfa1a962776e232d487b"),
}
MIN_SAMPLES = 8000  # 0.5 s at 16 kHz; shorter audio is zero-padded


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _pad(wave: np.ndarray) -> np.ndarray:
    if len(wave) < MIN_SAMPLES:
        wave = np.pad(wave, (0, MIN_SAMPLES - len(wave)))
    return wave


class UtmosScorer:
    """UTMOS22 strong learner. Returns a MOS-like value (about 1-5)."""

    def __init__(self) -> None:
        sys.path.insert(0, str(REPO_ROOT / "third_party" / "speechmos"))
        from speechmos.utmos22.strong.model import UTMOS22Strong  # vendored, MIT

        self.model = UTMOS22Strong()
        state = torch.hub.load_state_dict_from_url(UTMOS_URL, map_location="cpu", progress=False)
        self.model.load_state_dict(state)
        self.model.eval()
        ckpt = Path(torch.hub.get_dir()) / "checkpoints" / Path(UTMOS_URL).name
        self.checkpoint_sha256 = file_sha256(ckpt) if ckpt.exists() else "unknown"

    @torch.inference_mode()
    def score(self, wave16k: np.ndarray) -> float:
        wave = torch.from_numpy(_pad(wave16k)).unsqueeze(0)
        return float(self.model(wave, 16000)[0])


class SslPooledFeatures:
    """Frozen encoder -> per-layer [mean, std] over time: array (layers, 2 * dim)."""

    def __init__(self, name: str) -> None:
        from transformers import AutoFeatureExtractor, AutoModel

        model_id, revision = ENCODERS[name]
        self.name = name
        self.extractor = AutoFeatureExtractor.from_pretrained(model_id, revision=revision)
        self.model = AutoModel.from_pretrained(model_id, revision=revision)
        self.model.eval()

    @torch.inference_mode()
    def __call__(self, wave16k: np.ndarray) -> np.ndarray:
        inputs = self.extractor(_pad(wave16k), sampling_rate=16000, return_tensors="pt")
        hidden = self.model(**inputs, output_hidden_states=True).hidden_states
        layers = torch.stack(hidden)[:, 0]  # (layers, frames, dim)
        pooled = torch.cat([layers.mean(dim=1), layers.std(dim=1)], dim=-1)
        return pooled.numpy().astype(np.float32)
