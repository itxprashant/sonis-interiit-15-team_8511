"""The scoring models, loaded from local paths under models/ (never Hub ids):
  Whisper-large-v3   CER (fixed PS tool), language forced to the sentence's language, greedy, ≤ 220 new tokens
  WavLM-base-plus-sv speaker similarity that decides the PS points (cosine of x-vectors)
  ECAPA-TDNN         speechbrain/spkrec-ecapa-voxceleb, our working "same voice" metric
  MMS-LID-4017       language posteriors (accent / nativeness proxy)
All audio goes through common.load16 (24 kHz peak-normalised, then 16 kHz).
"""
import os

import numpy as np
import torch
import torch.nn.functional as F

from common import MODELS, ROOT, load16


class Whisper:
    def __init__(self):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.proc = WhisperProcessor.from_pretrained(str(MODELS / "whisper-large-v3"))
        self.model = WhisperForConditionalGeneration.from_pretrained(
            str(MODELS / "whisper-large-v3"), dtype=torch.float16).to("cuda").eval()

    @torch.inference_mode()
    def __call__(self, path, lang):
        x = self.proc(load16(path), sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float16)
        ids = self.model.generate(input_features=x, language=lang, task="transcribe", max_new_tokens=220)
        return self.proc.batch_decode(ids, skip_special_tokens=True)[0].strip()


class LID:
    def __init__(self):
        from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification
        self.fe = AutoFeatureExtractor.from_pretrained(str(MODELS / "mms-lid-4017"))
        self.model = Wav2Vec2ForSequenceClassification.from_pretrained(str(MODELS / "mms-lid-4017")).to("cuda").eval()
        self.label = {v: int(k) for k, v in self.model.config.id2label.items()}

    @torch.inference_mode()
    def __call__(self, path):
        """Posterior over all MMS-LID languages; index with .label["hin"] etc."""
        z = self.fe(load16(path), sampling_rate=16000, return_tensors="pt").to("cuda")
        return self.model(**z).logits.float().softmax(-1)[0]


class Speaker:
    """Unit-normalised embeddings, cached per path. wavlm=True / ecapa=True choose which models load."""

    def __init__(self, wavlm=True, ecapa=True):
        self.cache = {}
        self.sv = self.ecapa = None
        if wavlm:
            from transformers import AutoFeatureExtractor, WavLMForXVector
            self.feat = AutoFeatureExtractor.from_pretrained(str(MODELS / "wavlm-base-plus-sv"))
            self.sv = WavLMForXVector.from_pretrained(str(MODELS / "wavlm-base-plus-sv")).to("cuda").eval()
        if ecapa:
            from speechbrain.inference.speaker import EncoderClassifier
            src = str(MODELS / "spkrec-ecapa-voxceleb")
            self.ecapa = EncoderClassifier.from_hparams(
                source=src, savedir=os.environ.get("ECAPA_SAVEDIR", str(ROOT / "cache" / "ecapa")),
                overrides={"pretrained_path": src}, run_opts={"device": "cuda"})

    @torch.inference_mode()
    def __call__(self, path):
        """(ecapa, wavlm) numpy vectors; an entry is None if that model was not loaded."""
        path = str(path)
        if path not in self.cache:
            wav = load16(path)
            if len(wav) < 16000:   # WavLM-SV's TDNN head fails below ~0.1 s; pad sub-second clips with silence to 1 s
                wav = np.pad(wav, (0, 16000 - len(wav)))
            e = w = None
            if self.ecapa is not None:
                e = F.normalize(self.ecapa.encode_batch(torch.tensor(wav)[None].to("cuda")).squeeze(), dim=-1)
                e = e.cpu().numpy()
            if self.sv is not None:
                x = {k: v.to("cuda") for k, v in self.feat(wav, sampling_rate=16000, return_tensors="pt").items()}
                w = F.normalize(self.sv(**x).embeddings, dim=-1).squeeze(0).cpu().numpy()
            self.cache[path] = (e, w)
        return self.cache[path]

    def sim(self, a, b):
        """(ecapa cosine, wavlm cosine) between two files."""
        (ea, wa), (eb, wb) = self(a), self(b)
        return (float(ea @ eb) if ea is not None else float("nan"),
                float(wa @ wb) if wa is not None else float("nan"))
