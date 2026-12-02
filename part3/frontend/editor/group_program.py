"""Shared source-group corrections to frozen legal-edit scores.

The descriptor contains operation and relative source boundaries only. It has
no slot for menu indices, target facts or exact numerical values. The frozen
instruction representation still contains the full source and displayed menu.
"""
from __future__ import annotations

from .facts import OPERATIONS, key, plans

VERSION = "source_group_residual_v1"
STARTS = (-2, -1, 0)
ENDS = (1, 2, 3)
FEATURES = tuple(
    ["operation:" + op for op in OPERATIONS]
    + ["start:" + str(i) for i in STARTS]
    + ["end:" + str(i) for i in ENDS]
)


def descriptors(row, choices):
    """Bind a complete candidate list to the source before describing it."""
    legal = plans(row["text"], row["lang"])
    if len(choices) != len(legal) or sorted(map(key, choices)) != sorted(map(key, legal)):
        raise ValueError("complete, unique source-derived legal candidates required")
    output = []
    for plan in choices:
        vector = [0.0] * len(FEATURES)
        vector[OPERATIONS.index(plan["operation"])] = 1.0
        if plan["operation"] != "COPY":
            start, end = plan["group"]
            vector[len(OPERATIONS) + STARTS.index(start)] = 1.0
            vector[len(OPERATIONS) + len(STARTS) + ENDS.index(end)] = 1.0
        output.append(vector)
    return output


def build(hidden_size, *, rank=4, device="cuda"):
    import torch
    from torch import nn

    class GroupProgram(nn.Module):
        def __init__(self):
            super().__init__()
            self.down = nn.Linear(hidden_size, rank, bias=False)
            self.up = nn.Linear(rank, len(FEATURES), bias=False)
            self.bias = nn.Parameter(torch.zeros(len(FEATURES)))
            nn.init.zeros_(self.up.weight)

        def forward(self, hidden, frozen_logits, candidates):
            if (hidden.ndim != 2 or frozen_logits.ndim != 2 or candidates.ndim != 3
                    or candidates.shape[:2] != frozen_logits.shape
                    or candidates.shape[0] != hidden.shape[0]
                    or candidates.shape[2] != len(FEATURES)):
                raise ValueError("aligned hidden states, candidate scores and descriptors required")
            weights = self.up(self.down(hidden.float())) + self.bias
            correction = (candidates.float() * weights.unsqueeze(1)).sum(-1)
            return frozen_logits.float() + correction

    if min(hidden_size, rank) < 1:
        raise ValueError("positive representation dimensions required")
    return GroupProgram().to(device)
