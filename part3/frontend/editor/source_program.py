"""Candidate-conditioned attention over frozen source-token representations.

The model adds a zero-initialized correction to the existing instruction logits.
Only source tokens, source-derived operation/group descriptors and frozen logits
enter the readout; targets and menu-index embeddings have no input slot.
"""
from __future__ import annotations

from .group_program import FEATURES

VERSION = "source_token_program_readout_v1"


def build(hidden_size, *, width=128, device="cuda"):
    import torch
    from torch import nn

    class SourceProgram(nn.Module):
        def __init__(self):
            super().__init__()
            self.key = nn.Linear(hidden_size, width, bias=False)
            self.value = nn.Linear(hidden_size, width, bias=False)
            self.query = nn.Linear(len(FEATURES), width, bias=False)
            self.output = nn.Linear(width, 1, bias=False)
            self.bias = nn.Parameter(torch.zeros(len(FEATURES)))
            nn.init.zeros_(self.output.weight)

        def forward(self, tokens, mask, frozen_logits, candidates):
            if (tokens.ndim != 3 or tokens.shape[-1] != hidden_size
                    or mask.shape != tokens.shape[:2] or mask.dtype != torch.bool
                    or candidates.ndim != 3 or candidates.shape[-1] != len(FEATURES)
                    or candidates.shape[:2] != frozen_logits.shape
                    or candidates.shape[0] != tokens.shape[0]
                    or not mask.any(dim=1).all()):
                raise ValueError("aligned nonempty source tokens, masks, scores and descriptors required")
            # Padding cannot affect keys, values, output or input gradients.
            source = tokens.float().masked_fill(~mask.unsqueeze(-1), 0.)
            keys, values = self.key(source), self.value(source)
            queries = self.query(candidates.float())
            scores = queries @ keys.transpose(-1, -2) / width ** .5
            weights = scores.masked_fill(~mask.unsqueeze(1), float("-inf")).softmax(-1)
            correction = self.output(weights @ values).squeeze(-1)
            correction = correction + candidates.float() @ self.bias
            return frozen_logits.float() + correction

    if min(hidden_size, width) < 1:
        raise ValueError("positive representation dimensions required")
    return SourceProgram().to(device)
