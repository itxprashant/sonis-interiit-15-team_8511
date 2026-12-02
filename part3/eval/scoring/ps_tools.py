"""The two tools the PS names for automatic measures (Evaluation.md): `openai/whisper-large-v3` for character error rate
(language forced to the reply's) and `microsoft/wavlm-base-plus-sv` for speaker similarity (cosine of x-vectors).

Both load from local folders (env WHISPER_V3, WAVLM_SV; on the cluster `$R/models/whisper-large-v3`,
`$R/models/wavlm-base-plus-sv`). Audio is read the way Part 2 reads it (`part2_cascade/common.py`): mono at 24 kHz,
peak-normalised to 0.9, then resampled to 16 kHz, so Part 2 and Part 3 report comparable numbers. CER itself is
`eval.scoring.cer`.
"""
from __future__ import annotations

import numpy as np

SR_IN, SR = 24000, 16000


def load16(path) -> np.ndarray:
    import librosa
    y = librosa.load(str(path), sr=SR_IN)[0]
    y = (y / (np.max(np.abs(y)) + 1e-7) * 0.9).astype(np.float32)
    return librosa.resample(y, orig_sr=SR_IN, target_sr=SR)


class WhisperV3:
    """Greedy transcription with the language forced. Clips over 30 s use Whisper's sequential long-form decoding."""

    def __init__(self, model_dir, device="cuda"):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.device, self.dtype = device, torch.float16 if device != "cpu" else torch.float32
        self.proc = WhisperProcessor.from_pretrained(str(model_dir))
        self.model = WhisperForConditionalGeneration.from_pretrained(str(model_dir), dtype=self.dtype).to(device).eval()

    def __call__(self, wav16: np.ndarray, lang: str) -> str:
        import torch
        x = self.proc(wav16, sampling_rate=SR, return_tensors="pt", truncation=False, padding="longest",
                      return_attention_mask=True)
        long = x.input_features.shape[-1] > 3000
        if not long:
            x = self.proc(wav16, sampling_rate=SR, return_tensors="pt", return_attention_mask=True)
        kw = {"language": lang, "task": "transcribe", "num_beams": 1, "do_sample": False}
        if long:
            kw["return_timestamps"] = True                   # long-form decoding needs Whisper's timestamp tokens
        else:
            kw["max_new_tokens"] = 440                       # 448 decoder positions less the 4 prompt tokens, rounded down
        with torch.inference_mode():
            ids = self.model.generate(input_features=x.input_features.to(self.device, self.dtype),
                                      attention_mask=x.attention_mask.to(self.device), **kw)
        return self.proc.batch_decode(ids, skip_special_tokens=True)[0].strip()


class WavLMSV:
    """Unit x-vectors from WavLM-base-plus-sv, cached by path; `sim(a, b)` is their cosine."""

    def __init__(self, model_dir, device="cuda"):
        from transformers import AutoFeatureExtractor, WavLMForXVector
        self.device, self.cache = device, {}
        self.feat = AutoFeatureExtractor.from_pretrained(str(model_dir))
        self.model = WavLMForXVector.from_pretrained(str(model_dir)).to(device).eval()

    def embed(self, path) -> np.ndarray:
        import torch
        import torch.nn.functional as F
        key = str(path)
        if key not in self.cache:
            wav = load16(path)
            if len(wav) < SR:                                 # the TDNN head fails on sub-second clips: pad to 1 s (as Part 2)
                wav = np.pad(wav, (0, SR - len(wav)))
            x = {k: v.to(self.device) for k, v in self.feat(wav, sampling_rate=SR, return_tensors="pt").items()}
            with torch.inference_mode():
                self.cache[key] = F.normalize(self.model(**x).embeddings, dim=-1).squeeze(0).float().cpu().numpy()
        return self.cache[key]

    def sim(self, a, b) -> float:
        return float(self.embed(a) @ self.embed(b))
