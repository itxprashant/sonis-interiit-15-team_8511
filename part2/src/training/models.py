"""GPU models used by the training data stages, loaded from local folders under P2_MODELS_DIR (never Hub ids).

  Ecapa        speechbrain/spkrec-ecapa-voxceleb, unit-normalised embedding of a file (include.audio.load16)
  Whisper      whisper-large-v3, language forced, greedy, <= 220 new tokens (English CER filter)
  GreedyIndicASR  indic-transcribe-flex, native-script prompt, ONE beam (greedy), <= 512 new tokens (hi/ta CER filter)
  UTMOS        UTMOSv2 (predicted MOS, not a human MOS), checkpoint fold0_s42, config fusion_stage3; its SSL backbone
               from models/wav2vec2-base; source code from P2_UTMOS_CODE (the public UTMOSv2 repository)
"""
import os
import sys

import numpy as np

from include.audio import load16
from include.models import UTMOS as _UTMOS
from include.models import load_ecapa
from src.training import settings as S


class Ecapa:
    def __init__(self, device='cuda'):
        self.device = device
        self.model = load_ecapa(str(S.MODEL['spkrec-ecapa-voxceleb']), device)

    def embed_wave(self, wav16):
        import torch
        with torch.inference_mode():
            e = self.model.encode_batch(torch.tensor(wav16)[None].to(self.device)).squeeze()
            return torch.nn.functional.normalize(e, dim=-1).cpu().numpy().astype(np.float32)

    def __call__(self, path):
        return self.embed_wave(load16(path))


class Whisper:
    def __init__(self):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        d = str(S.MODEL['whisper-large-v3'])
        self.proc = WhisperProcessor.from_pretrained(d)
        self.model = WhisperForConditionalGeneration.from_pretrained(d, dtype=torch.float16).to('cuda').eval()

    def __call__(self, path, lang):
        import torch
        with torch.inference_mode():
            x = self.proc(load16(path), sampling_rate=16000, return_tensors='pt').input_features.to('cuda', torch.float16)
            ids = self.model.generate(input_features=x, language=lang, task='transcribe',
                                      max_new_tokens=S.WHISPER_MAX_NEW_TOKENS)
        return self.proc.batch_decode(ids, skip_special_tokens=True)[0].strip()


class GreedyIndicASR:
    """indic-transcribe-flex decoded with one beam, from the model's own loader / features / native-script prompt."""

    def __init__(self, model_dir=None):
        import inspect
        import torch
        model_dir = str(model_dir or S.MODEL['indic-transcribe-flex'])
        torch.set_num_threads(S.ASR_THREADS)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        sys.path.insert(0, model_dir)
        from indic_transcribe import IndicTranscribe
        params = inspect.signature(IndicTranscribe.from_pretrained).parameters
        kw = {'device': self.device} if 'device' in params else {}
        if 'max_seconds' in params:
            kw['max_seconds'] = S.ASR_MAX_SECONDS
        self.asr = IndicTranscribe.from_pretrained(model_dir, **kw)
        mods = [self.asr] if isinstance(self.asr, torch.nn.Module) else [
            v for v in vars(self.asr).values() if isinstance(v, torch.nn.Module)]
        for m in mods:
            m.to(self.device).eval()
        if hasattr(self.asr, 'device'):
            self.asr.device = self.device
        if hasattr(self.asr, 'max_seconds'):
            self.asr.max_seconds = S.ASR_MAX_SECONDS

    def __call__(self, path, lang):
        import torch
        m = self.asr
        with torch.inference_mode():
            wav = m._load(str(path))
            feats, mask = m._features(wav)
            prompt = m.tokenizer.encode_prompt(lang, itn=False, romanized=False)
            ids = torch.tensor([prompt], device=self.device)
            seq = m.model.generate(input_features=feats, attention_mask=mask, decoder_input_ids=ids,
                                   max_new_tokens=S.ASR_MAX_NEW_TOKENS, num_beams=1, do_sample=False)
            seq = seq.sequences[0] if hasattr(seq, 'sequences') else seq[0]
        return m.tokenizer.decode(m.tokenizer.strip_prompt_and_trim(seq.tolist(), prompt)).strip()


class UTMOS(_UTMOS):
    """include.models.UTMOS with the training settings' checkpoint, SSL folder and code location."""

    def __init__(self, device='cuda:0'):
        super().__init__(S.UTMOS_CKPT, S.MODEL['wav2vec2-base'], S.UTMOS_CODE, device)


os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
