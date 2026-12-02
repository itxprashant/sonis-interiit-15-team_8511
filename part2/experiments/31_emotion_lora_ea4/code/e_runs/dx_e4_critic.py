"""Differentiable copy of the benchmark's emotion judge, for run E4 (2 Dec 2026, agent 1).
Same model, layers, pooling and heads as b1_delivery_eval.score: WavLM-large (models/wavlm-large, input normalised to zero mean / unit variance as its
Wav2Vec2FeatureExtractor does, do_normalize=true), hidden states at the five fold layers, mean over frames, standardised with the fold's mu / sd,
linear head, average over the five folds -> scores for (happy, sad, angry, fear). Frozen: no parameter is trained, gradients flow only to the input wave.
CAVEAT: training against the same judge the benchmark reports makes E4's emotion score NOT an independent measure; listening decides."""
import sys

import numpy as np
import torch
from torch import nn

ROOT = "<ROOT>"
CHOICES = ((14, 1.), (9, 10.), (11, 1.), (10, 1.), (12, 1.))          # as b1_delivery_eval.CHOICES (layer, ridge lambda)
LABELS = ["happy", "sad", "angry", "fear"]                               # as wavlm_muffle.E4
HEADS = f"{ROOT}/t1_bench/runs/data_exp_20261201_claude_bho/run/eval/delivery_heads.npz"


class EmotionCritic(nn.Module):
    def __init__(self, heads=HEADS, device="cuda"):
        super().__init__()
        from transformers import AutoModel
        self.net = AutoModel.from_pretrained(f"{ROOT}/models/wavlm-large").eval().float().to(device).requires_grad_(False)
        self.labels = list(LABELS)
        with np.load(heads) as ar:
            for fold in range(len(CHOICES)):
                for part in ("mu", "sd", "w", "b"):
                    self.register_buffer(f"h{fold}_{part}", torch.as_tensor(np.asarray(ar[f"{fold}_{part}"], dtype=np.float32), device=device))

    def train(self, mode=True):                 # stays in eval mode (no dropout) whatever the generator does
        return super().train(False)

    def forward(self, wave16):
        """wave16 [1, N] at 16 kHz (differentiable) -> scores [4] in LABELS order."""
        wave16 = wave16[:, :30 * 16000]
        x = (wave16 - wave16.mean()) / torch.sqrt(wave16.var(unbiased=False) + 1e-7)
        states = self.net(x, output_hidden_states=True).hidden_states
        out = []
        for fold, (layer, _) in enumerate(CHOICES):
            pooled = states[layer][0].mean(0)
            mu, sd, w, b = (getattr(self, f"h{fold}_{p}") for p in ("mu", "sd", "w", "b"))
            out.append(((pooled - mu.reshape(-1)) / sd.reshape(-1)) @ w + b.reshape(-1))
        return torch.stack(out).mean(0)
