"""Additional open speaker-verification embedders: UniSpeech-SAT-SV (transformers) and ECAPA-TDNN (speechbrain
modules loaded by hand; torchaudio is NOT installed, so a stub module satisfies speechbrain's top-level import).

ECAPA needs: pip install --no-deps --target data/speaker_similarity/pylibs speechbrain==1.1.2 HyperPyYAML==1.2.3
(only the pure-torch feature/model classes are used, never anything that calls torchaudio).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .wavlm_sv import MAX_SECONDS, MIN_SECONDS, HFXVector, WavLMSV, sha256_file

ROOT = Path(__file__).resolve().parent.parent
PYLIBS = ROOT / "data" / "speaker_similarity" / "pylibs"


class UniSpeechSATSV(HFXVector):
    model_id = "microsoft/unispeech-sat-base-plus-sv"
    revision = "a492b4bf41b1bd2fa6e6d07c6eae573b3f711b66"
    expected_sha256 = None  # filled from the downloaded file by evaluate.py --stage models
    cls_name = "UniSpeechSatForXVector"
    name = "unispeech_sv"


class EcapaSB:
    model_id = "speechbrain/spkrec-ecapa-voxceleb"
    revision = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
    name = "ecapa"

    def __init__(self, device: str = "cpu", verify_sha: bool = False):
        import torch
        from unittest.mock import MagicMock

        self.torch = torch
        torch.manual_seed(0)
        if str(PYLIBS) not in sys.path:
            sys.path.insert(0, str(PYLIBS))
        if "torchaudio" not in sys.modules:
            for n in ("torchaudio", "torchaudio.transforms", "torchaudio.functional",
                      "torchaudio.backend", "torchaudio.backend.common"):
                sys.modules[n] = MagicMock()
        from huggingface_hub import snapshot_download
        from speechbrain.lobes.features import Fbank
        from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
        from speechbrain.processing.features import InputNormalization

        path = Path(snapshot_download(self.model_id, revision=self.revision))
        self.ckpt_sha256 = sha256_file(path / "embedding_model.ckpt") if verify_sha else None
        self.fbank = Fbank(n_mels=80).eval()
        self.norm = InputNormalization(norm_type="sentence", std_norm=False).eval()
        self.net = ECAPA_TDNN(input_size=80, channels=[1024, 1024, 1024, 1024, 3072],
                              kernel_sizes=[5, 3, 3, 3, 1], dilations=[1, 2, 3, 4, 1],
                              attention_channels=128, lin_neurons=192)
        state = torch.load(path / "embedding_model.ckpt", map_location="cpu")
        self.net.load_state_dict(state, strict=True)
        self.net.eval()
        self.device = device

    def embed(self, audio: np.ndarray) -> np.ndarray | None:
        torch = self.torch
        a = np.asarray(audio, dtype=np.float32)[: int(MAX_SECONDS * 16000)]
        if len(a) < int(MIN_SECONDS * 16000) or not np.all(np.isfinite(a)) or np.abs(a).max() < 1e-6:
            return None
        with torch.inference_mode():
            wav = torch.from_numpy(a)[None, :]
            feats = self.fbank(wav)
            feats = self.norm(feats, torch.ones(1))
            emb = self.net(feats).squeeze(1)[0]
        return torch.nn.functional.normalize(emb.float(), dim=-1).numpy()

    @staticmethod
    def cosine(a, b) -> float:
        return float(np.dot(a, b))


MODEL_CLASSES = {"wavlm_sv": WavLMSV, "unispeech_sv": UniSpeechSATSV, "ecapa": EcapaSB}
