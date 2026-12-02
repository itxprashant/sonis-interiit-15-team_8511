"""Full-parameter B1 with trainable prosody, starting from the merged final frame-tag model."""
import hashlib
import importlib.util
import os
import random
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from plan_frames import LOUD_CLIP, PITCH_CLIP, TILT_CLIP, Plan


def predict_plan(planner, x):
    """Return relative semitones, voicing logits, relative dB, and relative tilt dB."""
    from prosody_planner import LS, PS, TS

    pl, shape, voice, ll, loud_shape, tilt, _ = planner(x["text"], x["labels"], x["regs"])
    pitch = (pl.float()[:, None] + shape.float()) * PS
    loud = (ll.float()[:, None] + loud_shape.float()) * LS
    return pitch, voice.float(), loud, tilt.float() * TS


def frame_plan(pitch, voice, loud, tilt, count, *, logits):
    """Use the same hard midpoint-grid conditioning in training and generation.

    The forward mask thresholds each grid logit, interpolates that binary mask, and
    thresholds again at the codec positions. Only its backward pass uses probabilities.
    Inputs contain one utterance and are already relative to the actual enrollment.
    """
    pitch, voice, loud, tilt = (v.squeeze(0).float() for v in (pitch, voice, loud, tilt))
    if pitch.ndim != 1 or voice.shape != pitch.shape or loud.shape != pitch.shape or tilt.ndim != 0 or count < 1:
        raise ValueError("Expected one aligned pitch, voicing and loudness grid and one tilt scalar")
    points = pitch.numel()
    # (i+0.5)*points/count-0.5 on the source grid; repeat endpoints on both sides.
    numerator = (2 * torch.arange(count, device=pitch.device) + 1) * points - count
    left = numerator.div(2 * count, rounding_mode="floor")
    weight = numerator.remainder(2 * count).float() / (2 * count)
    right = (left + 1).clamp(0, points - 1)
    left = left.clamp(0, points - 1)

    def interpolate(values):
        return torch.lerp(values[left], values[right], weight)

    if logits:
        hard = (interpolate((voice >= 0).float()) >= .5).float()
        soft = interpolate(voice.sigmoid())
        voiced = hard + (soft - soft.detach())
    else:
        voiced = (interpolate(voice) >= .5).float()
    f0 = (interpolate(pitch) * voiced).clamp(-PITCH_CLIP, PITCH_CLIP)
    db = interpolate(loud).clamp(-LOUD_CLIP, LOUD_CLIP)
    return Plan(torch.stack((f0, voiced), dim=-1), db - db.mean(), tilt.clamp(-TILT_CLIP, TILT_CLIP))


class JointB1(nn.Module):
    """Single-utterance forward, suitable for DDP and gradient accumulation.

    source is the complete expanded B1 run with its original frozen codec cache.
    The speech generator and conditioner remain FP32 parameters under BF16 autocast.
    JointData owns the frozen text features, enrollment statistics and supervision.
    """
    def __init__(self, source, pretrained_b1_path, planner, *, device="cuda:0", inference=False):
        super().__init__()
        from adapter import MOD
        from control3c import Control
        from omnivoice import OmniVoice
        self.source = Path(source) if source is not None else None
        self.net = OmniVoice.from_pretrained(str(MOD), device_map=str(device), dtype=torch.float32)
        # The native waveform decoder converts its result directly to NumPy.
        # Keep that frozen final operation in FP32 even when token generation uses BF16.
        self.net._decode_and_post_process = torch.autocast(self.net.device.type, enabled=False)(
            self.net._decode_and_post_process)
        if not inference:
            from peft import PeftModel
            weights = Path(pretrained_b1_path)
            adapter = PeftModel.from_pretrained(self.net.llm, str(weights))
            self.net.llm = adapter.merge_and_unload(safe_merge=True)
        self.net.requires_grad_(not inference)
        self.net.audio_tokenizer.requires_grad_(False)
        self.ctrl = Control(self.net.config.llm_config.hidden_size).float().to(self.net.device)
        if not inference:
            self.ctrl.load_state_dict(torch.load(weights / "condition.pt", map_location="cpu", weights_only=True))
        self.ctrl.requires_grad_(not inference)
        self.ctrl.attach(self.net)
        self.planner = planner.to(device=self.net.device, dtype=torch.float32).requires_grad_(not inference)
        if not inference:
            self.net.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if any(p.dtype != torch.float32 for p in self.parameters() if p.requires_grad):
                raise ValueError("Trainable B1 and planner master weights must be FP32")
        self.train(not inference)

    def train(self, mode=True):
        super().train(mode)
        self.net.audio_tokenizer.eval()
        return self

    @lru_cache(maxsize=256)
    def _target(self, path, text):
        # Fixed target labels from the original expanded run.
        key = hashlib.sha256((path + "\0" + text).encode()).hexdigest()
        cached = self.source / "codec" / f"target_{key}.pt" if self.source else None
        if cached and cached.is_file():
            return torch.load(cached, weights_only=True, map_location="cpu")
        from tracks import SR, waveform
        wav = torch.from_numpy(waveform(path))
        with torch.autocast(self.net.device.type, enabled=False):
            target = self.net.create_voice_clone_prompt(ref_audio=(wav, SR), ref_text=text, preprocess_prompt=False)
        return target.ref_audio_tokens.cpu()

    @lru_cache(maxsize=512)
    def _prompt(self, path, text):
        from omnivoice.models.omnivoice import VoiceClonePrompt
        # Old expanded-run *enrollment* caches used training-mode layer dropout.
        # Encode in frozen eval mode here exactly as a new deployment enrollment is encoded.
        cache_dir = os.environ.get("B1_JOINT_REF_CACHE")
        if cache_dir:
            key = hashlib.sha256((path + "\0" + text).encode()).hexdigest()
            cached = Path(cache_dir) / f"eval_ref_{key}.pt"
            if cached.is_file():
                return VoiceClonePrompt(**torch.load(cached, weights_only=True, map_location="cpu"))
        with torch.autocast(self.net.device.type, enabled=False):
            prompt = self.net.create_voice_clone_prompt(ref_audio=path, ref_text=text)
        fields = dict(ref_audio_tokens=prompt.ref_audio_tokens.cpu(), ref_text=prompt.ref_text, ref_rms=prompt.ref_rms)
        if cache_dir:
            cached.parent.mkdir(parents=True, exist_ok=True)
            temp = cached.with_suffix(f".{os.getpid()}.{os.environ.get('RANK','0')}.tmp")
            try:
                torch.save(fields, temp)
                os.replace(temp, cached)
            finally:
                temp.unlink(missing_ok=True)
        return VoiceClonePrompt(**fields)

    def _condition(self, row, x, mode, target):
        from frame_tts3 import EMOTIONS
        if mode not in ("predicted", "recording", "tag"):
            raise ValueError(f"Unknown joint conditioning mode: {mode}")
        emotion = EMOTIONS.index(row["emotion"])
        if x["labels"].numel() != 1 or int(x["labels"].item()) != emotion:
            raise ValueError("The B1 tag and planner label must refer to the same utterance and emotion")
        pred = predict_plan(self.planner, x)
        if mode == "predicted":
            provider = lambda n: frame_plan(*pred, n, logits=True)
        elif mode == "recording":
            if target is None:
                raise ValueError("Recording-plan mode requires the actor's measured plan")
            measured = tuple(target[k] for k in ("pitch", "voiced", "loud", "tilt"))
            provider = lambda n: frame_plan(*measured, n, logits=False)
        else:
            provider = None
        self.ctrl.emotion, self.ctrl.provider, self.ctrl.curve = emotion, provider, None
        return pred

    def _clear(self):
        self.ctrl.provider = self.ctrl.curve = self.ctrl.count = None
        self.ctrl.emotion = 0

    def forward(self, row, x, draw, mode="predicted", target=None):
        tokens = self._target(row["emotional"], row["text"]).to(self.net.device)
        prompt = self._prompt(row["ref"], row["ref_text"])
        count = tokens.shape[-1]
        rng = torch.Generator(device=self.net.device).manual_seed(20261129 + draw)
        ratio = random.Random(20261128 + draw * 13).uniform(.4, 1.)
        masked = torch.rand(count, generator=rng, device=self.net.device) < ratio
        masked[0] = True
        try:
            with torch.autocast(self.net.device.type, dtype=torch.bfloat16, enabled=self.net.device.type == "cuda"):
                pred = self._condition(row, x, mode, target)
                batch = self.net._prepare_inference_inputs(row["text"], count, prompt.ref_text,
                                                          prompt.ref_audio_tokens.to(self.net.device), row["lang"])
                ids = batch["input_ids"]
                ids[:, :, -count:][:, :, ~masked] = tokens[:, ~masked]
                labels = torch.full_like(ids, -100)
                labels[:, :, -count:][:, :, masked] = tokens[:, masked]
                length = ids.shape[-1]
                batch["attention_mask"] = torch.ones((1, 1, length, length), dtype=torch.bool, device=ids.device)
                return self.net(**batch, labels=labels).loss, pred
        finally:
            self._clear()

    @torch.inference_mode()
    def generate(self, row, x, mode="predicted", target=None, seed=None, *, duration=None):
        """Render with native CFG and optionally use a previous draft's duration in seconds."""
        if self.training:
            raise RuntimeError("Call eval() on JointB1 before generating")
        # Preserve the training RNG; paired modes and validation use the same seed.
        devices = [self.net.device] if self.net.device.type == "cuda" else []
        prompt = self._prompt(row["ref"], row["ref_text"])
        with torch.random.fork_rng(devices=devices), torch.autocast(self.net.device.type, dtype=torch.bfloat16,
                                                                    enabled=self.net.device.type == "cuda"):
            try:
                torch.manual_seed(row["seed"] if seed is None else seed)
                self._condition(row, x, mode, target)
                timing = {} if duration is None else {"duration": float(duration)}
                audio = self.net.generate(text=row["text"], language=row["lang"], voice_clone_prompt=prompt, **timing)[0]
                if mode != "tag" and self.ctrl.curve is None:
                    raise RuntimeError("The supplied plan was not applied by OmniVoice")
                return audio
            finally:
                self._clear()

    def trainable_state_dict(self):
        """All generator, control and planner state; the frozen external codec is restored from its source."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith("net.audio_tokenizer.")}

    def load_trainable_state_dict(self, state):
        expected = self.trainable_state_dict().keys()
        if state.keys() != expected:
            raise ValueError(f"Joint checkpoint keys differ: missing {expected - state.keys()}, extra {state.keys() - expected}")
        result = self.load_state_dict(state, strict=False)
        if result.unexpected_keys or any(not k.startswith("net.audio_tokenizer.") for k in result.missing_keys):
            raise ValueError(f"Incomplete joint checkpoint: {result}")

    def export(self, directory, *, norm, signature):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "model.pt"
        tmp = directory / f"model.{os.getpid()}.tmp"
        try:
            torch.save(dict(model=self.trainable_state_dict(), norm=norm, signature=signature,
                            emotions=["neutral", "happy", "angry", "sad"],
                            text_width=self.planner.text[0].normalized_shape[0]), tmp)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        return path

    @classmethod
    def load_export(cls, checkpoint, device="cuda:0"):
        """Load the stage-2 model.pt without the expanded training corpus or an initial adapter."""
        import numpy as np
        os.environ.setdefault("PLANNER_EMOTIONS", "neutral,happy,angry,sad")
        os.environ.setdefault("PLANNER_GRID", "64")
        from prosody_planner import ProsodyTransformer
        from semantic_pitch import EMOTIONS, GRID

        path = Path(checkpoint)
        saved = torch.load(path / "model.pt" if path.is_dir() else path, map_location="cpu",
                           weights_only=False, mmap=True)
        if tuple(saved["emotions"]) != tuple(EMOTIONS) or tuple(EMOTIONS) != ("neutral", "happy", "angry", "sad") or GRID != 64:
            raise ValueError("Joint deployment requires the trained 64-point grid and neutral,happy,angry,sad tag order")
        if saved["signature"]["stage"] != "stage2":
            raise ValueError("Expected a complete stage-2 speech-generator export")
        planner = ProsodyTransformer(saved["text_width"])
        model = cls(None, None, planner, device=device, inference=True)
        model.load_trainable_state_dict(saved["model"])
        model.enrollment_norm = torch.as_tensor(np.asarray(saved["norm"]), dtype=torch.float32)
        if (model.enrollment_norm.shape != (2, 2) or not model.enrollment_norm.isfinite().all()
                or not model.enrollment_norm[1].gt(0).all()):
            raise ValueError("Invalid training normalization for enrollment dB and tilt")
        return model

    @lru_cache(maxsize=1)
    def _text_encoder(self):
        from semantic_pitch import ENCODER_NAME, load_encoder
        if ENCODER_NAME != "gemma-3-270m-it":
            raise ValueError("This checkpoint requires the frozen gemma-3-270m-it text encoder")
        tokenizer, encoder = load_encoder(self.net.device)
        return tokenizer, encoder.requires_grad_(False)

    @lru_cache(maxsize=32)
    def _text_features(self, text):
        from semantic_pitch import embeddings
        with TemporaryDirectory() as directory:
            features = embeddings([text], self.net.device, Path(directory) / "features.npz", encoder=self._text_encoder())
        return torch.as_tensor(features[text], dtype=torch.float16)

    @staticmethod
    @lru_cache(maxsize=1)
    def _pitch_extractor():
        from tracks import ROOT
        # The frozen RMVPE front end is the standalone module used to build the training tracks.
        module = ROOT / "third_party/seed-vc/modules/rmvpe.py"
        spec = importlib.util.spec_from_file_location("b1_inference_rmvpe", module)
        implementation = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(implementation)
        return implementation.RMVPE(str(ROOT / "t1_bench/models_x/rmvpe/rmvpe.pt"), is_half=False, device="cpu")

    @lru_cache(maxsize=64)
    def _enrollment_stats(self, path):
        import librosa
        import numpy as np
        from plan_frames import frame_prosody, reference_stats
        from tracks import SR, median, waveform
        wave = waveform(path)
        audio16 = librosa.resample(wave, orig_sr=SR, target_sr=16000)
        hz = np.asarray(self._pitch_extractor().infer_from_audio(audio16, thred=.03)).reshape(-1)
        db, tilt = reference_stats(frame_prosody(wave))
        return torch.tensor([median(hz), db, tilt], dtype=torch.float32)

    @torch.inference_mode()
    def generate_from_text(self, text, language, emotion, ref, ref_text, seed, *, mode="predicted"):
        """Predict/read only from text, intended emotion and the actual enrollment."""
        from frame_tts3 import EMOTIONS
        if mode not in ("predicted", "tag"):
            raise ValueError("A fresh utterance supports predicted or tag-only generation")
        if emotion not in EMOTIONS or not text.strip() or not ref_text.strip():
            raise ValueError("Expected an emotion tag and nonempty target and enrollment transcripts")
        device = self.net.device
        ref = str(Path(ref).resolve(strict=True))
        stats = self._enrollment_stats(ref).clone()
        stats[0] = (stats[0] - 7) / 8
        stats[1:] = (stats[1:] - self.enrollment_norm[0]) / self.enrollment_norm[1]
        x = dict(text=self._text_features(text).unsqueeze(0).to(device),
                 labels=torch.tensor([EMOTIONS.index(emotion)], device=device), regs=stats.unsqueeze(0).to(device))
        row = dict(text=text, lang=language, emotion=emotion, ref=ref, ref_text=ref_text, seed=seed)
        return self.generate(row, x, mode=mode)


if __name__ == "__main__":
    import argparse
    import soundfile as sf
    from tracks import SR
    parser = argparse.ArgumentParser(description="Synthesize from the final stage-2 B1 using a new sentence and speaker recording.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--text", required=True)
    parser.add_argument("--language", choices=("en","hi","ta"), required=True)
    parser.add_argument("--emotion", choices=("neutral","happy","angry","sad"), required=True)
    parser.add_argument("--ref", type=Path, required=True)
    parser.add_argument("--ref-text", required=True)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--mode", choices=("predicted","tag"), default="predicted")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = JointB1.load_export(args.checkpoint, device=args.device)
    wave = model.generate_from_text(args.text, args.language, args.emotion, args.ref, args.ref_text, args.seed, mode=args.mode)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, wave, SR, subtype="PCM_16")
