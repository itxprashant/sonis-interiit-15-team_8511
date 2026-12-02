"""A small learned correction to frozen source-program logits."""
from __future__ import annotations


def build(hidden_size, *, rank=4, labels=10, device="cuda"):
    from torch import nn

    class ResidualProgram(nn.Module):
        def __init__(self):
            super().__init__()
            self.down = nn.Linear(hidden_size, rank, bias=False)
            self.up = nn.Linear(rank, labels, bias=False)
            nn.init.zeros_(self.up.weight)

        def forward(self, hidden, frozen_logits):
            # Zero initialization preserves the frozen policy exactly. No
            # dropout: consistency compares source interventions, not noise.
            return frozen_logits.float()+self.up(self.down(hidden.float()))

    if min(hidden_size, rank, labels) < 1:
        raise ValueError("positive representation dimensions required")
    return ResidualProgram().to(device)
