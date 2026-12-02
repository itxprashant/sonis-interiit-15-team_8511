"""Group-conditioned readout of surrounding source tokens for operation choice.

An architectural ablation of the span-only editor, not a new attention method.
The source lattice, exact executor and semantic consistency objective are shared.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from . import model as span_model
from .facts import OPERATIONS

WIDTH = 128
HEADS = ("operation", "start", "end", "query", "key", "value", "context_operation")


def context_pool(states, pooled, source_mask, group_mask, query, key, value, *, return_attention=False):
    allowed = source_mask.bool() & ~group_mask.bool()
    logits = (key(states).float() * query(pooled).float().unsqueeze(1)).sum(-1) / WIDTH**.5
    # A source containing only the numerical group has no context. Its context
    # vector is exactly zero, with finite forward/backward values.
    masked = logits.masked_fill(~allowed, -1e4)
    weights = masked.softmax(-1) * allowed
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
    context = (weights.unsqueeze(-1) * value(states).float()).sum(1)
    # Expose source-only scores for optional training supervision/diagnostics.
    # No evidence target or operation label is accepted by this runtime API.
    return (context, masked, allowed) if return_attention else context


class ContextEditor(span_model.Editor):
    def __init__(self, encoder, hidden):
        super().__init__(encoder, hidden)
        self.query = nn.Linear(hidden, WIDTH, bias=False)
        self.key = nn.Linear(hidden, WIDTH, bias=False)
        self.value = nn.Linear(hidden, WIDTH, bias=False)
        self.context_operation = nn.Linear(hidden+WIDTH, len(OPERATIONS))

    def forward(self, inputs, masks, starts, ends, owners, operations, *, return_attention=False):
        encoder_inputs = {k: v for k, v in inputs.items() if k != "context_source_mask"}
        hidden = self.encoder(**encoder_inputs).last_hidden_state.float()
        states = hidden[owners]
        pooled = (states*masks.unsqueeze(-1)).sum(1)/masks.sum(1, keepdim=True).clamp(min=1)
        # The BERT pair tokenizer assigns 1 to source tokens and 0 to the
        # language prefix. Its trailing SEP is masked explicitly by the coder.
        source_mask = inputs["context_source_mask"][owners]
        context, attention, allowed = context_pool(states, pooled, source_mask, masks,
                                                   self.query, self.key, self.value, return_attention=True)
        op_scores = self.operation(pooled) + self.context_operation(torch.cat((pooled, context), dim=-1))
        op_scores = op_scores.gather(1, operations[:, None]).squeeze(1)
        row = torch.arange(len(owners), device=owners.device)
        scores = op_scores+self.start(states[row, starts]).squeeze(-1)+self.end(states[row, ends]).squeeze(-1)
        return (scores, attention, allowed) if return_attention else scores


class Coder(span_model.Coder):
    def prepare(self, row):
        prepared = super().prepare(row)
        encoded = self.tokenizer(row["lang"], row["text"], return_offsets_mapping=True, truncation=False)
        prepared["inputs"]["context_source_mask"] = [int(seq == 1 and b > a)
            for seq, (a, b) in zip(encoded.sequence_ids(), encoded["offset_mapping"])]
        return prepared


def scores_and_attention(model, coder, prepared, device="cuda"):
    """Same edit inference, additionally returning its masked context readout."""
    args, sizes = coder.batch(prepared, device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
        logits, attention, allowed = model(*args, return_attention=True)
    return list(logits.float().split(sizes)), list(attention.float().split(sizes)), list(allowed.split(sizes))


def build(encoder_path, *, rank=16, device="cuda", adapter=None):
    base, coder = span_model.build(encoder_path, rank=rank, device=device, adapter=adapter)
    model = ContextEditor(base.encoder, base.operation.in_features).to(device)
    return model, Coder(coder.tokenizer)


def heads(model):
    return {name: getattr(model, name).state_dict() for name in HEADS}


def load(directory, encoder_path, *, device="cuda"):
    directory = Path(directory)
    cfg = json.loads((directory/"config.json").read_text())
    if cfg.get("context_attention") is not True:
        raise ValueError("context checkpoint needs its explicit architecture flag")
    model, coder = build(encoder_path, rank=cfg["rank"], device=device, adapter=directory/"adapter")
    state = torch.load(directory/"heads.pt", map_location=device, weights_only=True)
    if set(state) != set(HEADS):
        raise ValueError("complete context readout checkpoint required")
    for name, weights in state.items():
        getattr(model, name).load_state_dict(weights)
    if cfg.get("mask_number", False):
        from .value_mask import mask_coder
        coder = mask_coder(coder)
    model.eval()
    return model, coder
