"""WeSpeaker VoxCeleb speaker embedders, run from their published ONNX exports with onnxruntime.

Front end follows WeSpeaker's own inference code: waveform scaled to int16 range, Kaldi fbank
(80 bins, 25 ms / 10 ms, Hamming, no dither), per-utterance mean normalisation.
Models (Hugging Face, pinned revisions; trained on VoxCeleb2 dev, released before 2025):
  wespeaker_r293  Wespeaker/wespeaker-voxceleb-resnet293-LM  CC-BY-4.0   (Vox1-O EER ~0.45 %)
  wespeaker_r34   Wespeaker/wespeaker-voxceleb-resnet34-LM   CC-BY-4.0
  wespeaker_campp Wespeaker/wespeaker-voxceleb-campplus      Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .wavlm_sv import MAX_SECONDS, MIN_SECONDS

SPECS = {
    "wespeaker_r293": ("Wespeaker/wespeaker-voxceleb-resnet293-LM", "6e6bffe5bf3d772a1f143dc6dbfea58a0799ea83", "voxceleb_resnet293_LM.onnx"),
    "wespeaker_r34": ("Wespeaker/wespeaker-voxceleb-resnet34-LM", "f0c48c298fd835726c27956a5d617bad7115627e", "voxceleb_resnet34_LM.onnx"),
    "wespeaker_campp": ("Wespeaker/wespeaker-voxceleb-campplus", "acf623ad8ca746e50baa432255cf8fc57c669c45", "voxceleb_CAM++.onnx"),
}


class WeSpeakerONNX:
    def __init__(self, name: str, threads: int = 4):
        import onnxruntime as ort
        import torch
        from huggingface_hub import hf_hub_download
        from torchaudio.compliance import kaldi

        repo, rev, fname = SPECS[name]
        self.name, self.torch, self.kaldi = name, torch, kaldi
        path = hf_hub_download(repo, fname, revision=rev)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(Path(path)), so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    def embed(self, audio: np.ndarray) -> np.ndarray | None:
        a = np.asarray(audio, dtype=np.float32)[: int(MAX_SECONDS * 16000)]
        if len(a) < int(MIN_SECONDS * 16000) or not np.all(np.isfinite(a)) or np.abs(a).max() < 1e-6:
            return None
        wav = self.torch.from_numpy(a)[None, :] * (1 << 15)
        f = self.kaldi.fbank(wav, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0,
                             sample_frequency=16000, window_type="hamming", use_energy=False)
        f = (f - f.mean(dim=0, keepdim=True)).numpy()[None].astype(np.float32)
        e = self.sess.run(None, {self.inp: f})[0][0]
        return (e / (np.linalg.norm(e) + 1e-9)).astype(np.float32)
