"""Model wrappers shared by inference, training and evaluation, all loaded from local folders under P2_MODELS_DIR:
  Speaker   speechbrain/spkrec-ecapa-voxceleb (donor retrieval) and/or microsoft/wavlm-base-plus-sv (PS metric):
            unit-normalised embeddings of load16 audio (sub-second clips padded with silence to 1 s), cached per path
  Whisper   openai/whisper-large-v3 transcription, language forced, greedy, <= 220 new tokens (PS CER tool)
  Words     whisper-large-v3 word timestamps (transformers pipeline, language forced) on 24 kHz audio
  IndicASR  indic-transcribe-flex (hi, ta) / indic-transcribe-core (bho): beam search with 10 beams, every candidate
            scored by raw log-probability (sum of normalised token log-probabilities, end token included), the highest
            wins (ties: better beam rank); native script, language fixed. Inference (enrollment transcript, hi / ta)
            and evaluation (main-ASR CER, src.evaluation.asr with the evaluation settings) share it.
  UTMOS     UTMOSv2 predicted MOS (paths given by the caller: training and evaluation settings)
  unit      unit-normalisation of embedding rows (donor retrieval, bank building, training prompts)
"""
import numpy as np

from include import config as C
from include.audio import load16


def unit(x):
    """Rows of x scaled to unit L2 norm (last axis)."""
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def load_ecapa(src, device):
    """speechbrain's ECAPA from the local folder `src`. from_hparams fills C.ECAPA_SAVEDIR (links to the model files);
    parallel slices of one batch share that folder, and a slice that opens it while another is filling it finds no
    hyperparams.yaml, so the load is serialised with a lock file next to it."""
    from speechbrain.inference.speaker import EncoderClassifier
    C.ECAPA_SAVEDIR.parent.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:                                  # not POSIX: no lock (one slice at a time)
        fcntl = None
    with open(C.ECAPA_SAVEDIR.parent / f'{C.ECAPA_SAVEDIR.name}.lock', 'w') as lk:
        if fcntl:
            fcntl.flock(lk, fcntl.LOCK_EX)
        return EncoderClassifier.from_hparams(source=src, savedir=str(C.ECAPA_SAVEDIR),
                                              overrides={'pretrained_path': src}, run_opts={'device': device})


class Speaker:
    def __init__(self, wavlm=True, ecapa=True, device='cuda'):
        import torch  # noqa: F401
        self.cache, self.device = {}, device
        self.sv = self.ecapa = None
        if wavlm:
            from transformers import AutoFeatureExtractor, WavLMForXVector
            self.feat = AutoFeatureExtractor.from_pretrained(str(C.MODEL['wavlm-base-plus-sv']))
            self.sv = WavLMForXVector.from_pretrained(str(C.MODEL['wavlm-base-plus-sv'])).to(device).eval()
        if ecapa:
            self.ecapa = load_ecapa(str(C.MODEL['spkrec-ecapa-voxceleb']), device)

    def __call__(self, path):
        """(ecapa, wavlm) numpy vectors; an entry is None if that model was not loaded."""
        import torch
        import torch.nn.functional as F
        path = str(path)
        if path not in self.cache:
            wav = load16(path)
            if len(wav) < C.SR_16K:
                wav = np.pad(wav, (0, C.SR_16K - len(wav)))
            e = w = None
            with torch.inference_mode():
                if self.ecapa is not None:
                    e = F.normalize(self.ecapa.encode_batch(torch.tensor(wav)[None].to(self.device)).squeeze(), dim=-1)
                    e = e.cpu().numpy()
                if self.sv is not None:
                    x = {k: v.to(self.device) for k, v in self.feat(wav, sampling_rate=C.SR_16K,
                                                                     return_tensors='pt').items()}
                    w = F.normalize(self.sv(**x).embeddings, dim=-1).squeeze(0).cpu().numpy()
            self.cache[path] = (e, w)
        return self.cache[path]

    def sim(self, a, b):
        """(ecapa cosine, wavlm cosine) between two files."""
        (ea, wa), (eb, wb) = self(a), self(b)
        return (float(ea @ eb) if ea is not None else float('nan'),
                float(wa @ wb) if wa is not None else float('nan'))


class Whisper:
    def __init__(self, device='cuda'):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.device = device
        self.proc = WhisperProcessor.from_pretrained(str(C.MODEL['whisper-large-v3']))
        self.model = WhisperForConditionalGeneration.from_pretrained(
            str(C.MODEL['whisper-large-v3']), dtype=torch.float16).to(device).eval()

    def __call__(self, path, lang):
        import torch
        x = self.proc(load16(path), sampling_rate=C.SR_16K, return_tensors='pt').input_features.to(self.device,
                                                                                                torch.float16)
        with torch.inference_mode():
            ids = self.model.generate(input_features=x, language=lang, task='transcribe', max_new_tokens=220)
        return self.proc.batch_decode(ids, skip_special_tokens=True)[0].strip()


class Words:
    """words(wav24, lang) -> [(text, start_s, end_s)]; lang is a pipeline language (bho is forced to Hindi)."""

    def __init__(self, device='cuda'):
        import torch
        from transformers import pipeline
        self.asr = pipeline('automatic-speech-recognition', model=str(C.MODEL['whisper-large-v3']),
                            dtype=torch.float16, device=device)

    def __call__(self, wav, lang):
        import librosa
        x = librosa.resample(np.asarray(wav, dtype=np.float32), orig_sr=C.SR, target_sr=C.SR_16K)
        out = self.asr({'raw': x, 'sampling_rate': C.SR_16K}, return_timestamps='word',
                       generate_kwargs={'language': C.WHISPER_LANG.get(lang, lang), 'task': 'transcribe'})
        return [(c['text'], c['timestamp'][0], c['timestamp'][1]) for c in out['chunks']]


class IndicASR:
    """asr(audio_path, language) -> text. The model's own code (indic_transcribe.py) ships in its folder."""

    def __init__(self, model_dir, threads=2, beams=C.INDIC_ASR_BEAMS, max_new_tokens=C.INDIC_ASR_MAX_NEW_TOKENS,
                 max_seconds=C.INDIC_ASR_MAX_SECONDS):
        import inspect
        import sys
        import torch
        torch.set_num_threads(threads)
        self.torch, self.beams, self.max_new_tokens, self.max_seconds = torch, beams, max_new_tokens, max_seconds
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        sys.path.insert(0, str(model_dir))
        from indic_transcribe import IndicTranscribe
        params = inspect.signature(IndicTranscribe.from_pretrained).parameters
        kwargs = {'device': self.device} if 'device' in params else {}
        if 'max_seconds' in params:
            kwargs['max_seconds'] = max_seconds
        self.asr = IndicTranscribe.from_pretrained(str(model_dir), **kwargs)
        modules = [self.asr] if isinstance(self.asr, torch.nn.Module) else [
            v for v in vars(self.asr).values() if isinstance(v, torch.nn.Module)]
        for m in modules:
            m.to(self.device).eval()
        if hasattr(self.asr, 'device'):
            self.asr.device = self.device
        if hasattr(self.asr, 'max_seconds'):
            self.asr.max_seconds = max_seconds

    def candidates(self, audio, language):
        import soundfile as sf
        if sf.info(str(audio)).duration > self.max_seconds:
            raise ValueError(f'clip longer than {self.max_seconds} s')
        with self.torch.inference_mode():
            wav = self.asr._load(str(audio))
            feats, mask = self.asr._features(wav)
            prompt = self.asr.tokenizer.encode_prompt(language, itn=False, romanized=False)
            ids = self.torch.tensor([prompt], device=self.device)
            gen = self.asr.model.generate(
                input_features=feats, attention_mask=mask, decoder_input_ids=ids, max_new_tokens=self.max_new_tokens,
                num_beams=self.beams, num_return_sequences=self.beams, do_sample=False,
                return_dict_in_generate=True, output_scores=True)
        lp = self.asr.model.compute_transition_scores(gen.sequences, gen.scores, gen.beam_indices,
                                                      normalize_logits=True)
        raw = lp.sum(dim=1)
        return [{'rank': rank, 'raw': float(r),
                 'text': self.asr.tokenizer.decode(self.asr.tokenizer.strip_prompt_and_trim(seq.tolist(), prompt)).strip()}
                for rank, (seq, r) in enumerate(zip(gen.sequences, raw), 1)]

    def __call__(self, audio, language):
        return pick_best(self.candidates(audio, language))


def pick_best(cands):
    """Highest raw log-probability; ties go to the better (lower) beam rank."""
    return max(cands, key=lambda c: (c['raw'], -c['rank']))['text']


def _patch_utmos_hub_ids(ssl_dir):
    """UTMOSv2 asks the Hub for facebook/wav2vec2-base and builds timm backbones pretrained: use the local SSL folder
    and build empty backbones (the full checkpoint loaded afterwards overwrites every weight)."""
    import timm
    import transformers
    local = {'facebook/wav2vec2-base': str(ssl_dir)}
    for cls in (transformers.AutoModel, transformers.AutoFeatureExtractor, transformers.AutoConfig):
        orig = cls.from_pretrained.__func__

        def fp(c, name, *a, _orig=orig, **k):
            return _orig(c, local.get(name, name), *a, **k)
        cls.from_pretrained = classmethod(fp)
    orig_cm = timm.create_model

    def cm(*a, **k):
        k['pretrained'] = False
        return orig_cm(*a, **k)
    timm.create_model = cm


class UTMOS:
    """UTMOSv2 (config fusion_stage3) from local files: a PREDICTED MOS, not a human MOS. ckpt = the fold checkpoint,
    ssl_dir = the local facebook/wav2vec2-base folder, code_dir = the public UTMOSv2 repository (P2_UTMOS_CODE).
    Training (src.training.models) and evaluation (src.evaluation.asr) bind their own settings' paths."""

    def __init__(self, ckpt, ssl_dir, code_dir, device='cuda:0'):
        import sys
        if not ckpt.exists():
            raise FileNotFoundError(ckpt)
        _patch_utmos_hub_ids(ssl_dir)
        if str(code_dir) not in sys.path:
            sys.path.insert(0, str(code_dir))
        import utmosv2
        self.model = utmosv2.create_model(pretrained=True, config='fusion_stage3', checkpoint_path=ckpt, device=device)
        self.device = device

    def __call__(self, path):
        return float(self.model.predict(input_path=str(path), device=self.device, num_workers=0, num_repetitions=1,
                                        verbose=False))
