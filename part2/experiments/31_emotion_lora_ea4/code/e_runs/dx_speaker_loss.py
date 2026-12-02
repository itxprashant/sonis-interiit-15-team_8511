"""Differentiable speaker loss on the generator's predicted speech tokens (1 Dec 2026).
tokens -> soft code embeddings -> frozen codec decoder -> 24 kHz audio -> 16 kHz -> ECAPA-TDNN and WavLM-SV embeddings -> cosine to the enrollment.
Forward pass = the decode of an actual sampled token sequence (straight-through Gumbel over the 1,024 real codes); backward pass goes through the
soft probabilities, the decoder and both speaker models (all frozen) into the generator logits."""
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


class _Safe(torch.autograd.Function):
    """Identity forward; the backward gradient has non-finite entries zeroed and its norm capped (the decoder and speaker models can produce
    a rare inf/NaN gradient, which must not reach the generator)."""
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        g = torch.nan_to_num(g, nan=0., posinf=0., neginf=0.)
        norm = g.norm()
        return g * (1. / norm.clamp_min(1.))


def soft_decode(tokenizer, mix):
    """mix [Q, T, 1024] (rows sum to one) -> audio [1, 1, N]; with one-hot rows this equals tokenizer.decode(codes)."""
    total = 0
    for i, quantizer in enumerate(tokenizer.quantizer.quantizers):
        embedding = mix[i] @ quantizer.codebook.embed.float()
        total = total + quantizer.project_out(embedding)
    quantized = total.t()[None]
    acoustic = tokenizer.fc2(quantized.transpose(1, 2)).transpose(1, 2)
    return tokenizer.acoustic_decoder(acoustic)


class SpeakerLoss(nn.Module):
    def __init__(self, net):
        super().__init__()
        from p2bench import MODELS
        from speechbrain.inference.speaker import EncoderClassifier
        from transformers import WavLMForXVector

        self.holder = [net.audio_tokenizer]                         # reference only: the net already owns and freezes it
        source = str(MODELS / "spkrec-ecapa-voxceleb")
        self.ecapa = EncoderClassifier.from_hparams(source=source, savedir=tempfile.mkdtemp(), overrides={"pretrained_path": source},
                                                    run_opts={"device": "cuda"})
        for p in self.ecapa.mods.parameters():
            p.requires_grad_(False)
        self.wavlm = WavLMForXVector.from_pretrained(str(MODELS / "wavlm-base-plus-sv")).cuda().eval().requires_grad_(False)
        self.cache = {}

    def train(self, mode=True):         # the frozen speaker models stay in eval mode whatever the generator does
        return super().train(False)

    def embed(self, wave16):
        """wave16 [1, M] (16 kHz) -> unit ECAPA and WavLM-SV embeddings (differentiable in wave16)."""
        e = self.ecapa.encode_batch(wave16).reshape(-1)
        normal = (wave16 - wave16.mean()) / (wave16.std() + 1e-7)
        w = self.wavlm(input_values=normal).embeddings.reshape(-1)
        return F.normalize(e, dim=0), F.normalize(w, dim=0)

    def enrollment(self, path):
        if path not in self.cache:
            from p2bench import load16
            if len(self.cache) > 4096:
                self.cache.clear()
            with torch.no_grad():
                wave = torch.from_numpy(load16(path, 30)).float().cuda()[None]
                self.cache[path] = tuple(v.detach() for v in self.embed(wave))
        return self.cache[path]

    def real_cos(self, tokens, ref_path):
        """(ECAPA, WavLM-SV) cosine of the REAL target tokens, decoded, to the enrollment: what a real performance achieves (no gradient)."""
        import torchaudio.functional as AF
        try:
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                wave = soft_decode(self.holder[0], F.one_hot(tokens.long(), 1024).float())[0]
                e, w = self.embed(AF.resample(wave, 24000, 16000))
                e0, w0 = self.enrollment(ref_path)
                return float(e @ e0), float(w @ w0)
        except Exception as error:
            print(f"real similarity skipped: {type(error).__name__}", flush=True)
            return None

    def loss(self, logits, tokens, masked, ref_path, w_ecapa, w_wavlm, parts=False, floor=None, post=None):
        """logits [Q, T, 1025]; tokens [Q, T] real target codes; masked [T] bool; returns the weighted (1 - cosine) sum."""
        import torchaudio.functional as AF

        zero = logits.float().sum() * 0.
        try:
            with torch.autocast("cuda", enabled=False):
                soft = F.gumbel_softmax(_Safe.apply(logits[..., :1024].float()), tau=1., hard=True, dim=-1)
                real = F.one_hot(tokens.long(), 1024).float()
                mix = torch.where(masked[None, :, None], soft, real)
                wave = checkpoint(lambda m: soft_decode(self.holder[0], m), mix, use_reentrant=False)[0]            # [1, N]
                sr = 24000
                if post is not None:                        # post(wave [1, N] at 24 kHz) -> (wave, sample rate): e.g. the frozen Seed-VC, differentiable
                    wave, sr = post(wave)
                wave16 = AF.resample(wave, sr, 16000)
                e, w = self.embed(wave16)
                e0, w0 = self.enrollment(ref_path)
                if parts:
                    return float(e @ e0), float(w @ w0)
                if floor is not None:                       # only ask for similarity above what a real performance reaches (floor = real + margin)
                    total = w_ecapa * (floor[0] - e @ e0).relu() + w_wavlm * (floor[1] - w @ w0).relu()
                else:
                    total = w_ecapa * (1 - e @ e0) + w_wavlm * (1 - w @ w0)
        except Exception as error:                      # a failing or degenerate decode must never stall the other ranks
            print(f"speaker loss skipped: {type(error).__name__}: {str(error)[:120]}", flush=True)
            return zero
        if not bool(torch.isfinite(total)):             # e.g. a degenerate waveform in the speaker model; a NaN would also crash the progress log
            print("speaker loss skipped: non-finite value", flush=True)
            return zero
        return total
