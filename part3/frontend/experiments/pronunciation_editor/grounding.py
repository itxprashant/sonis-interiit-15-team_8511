"""Constructed role evidence as training targets, never as encoder features."""
from __future__ import annotations

from dataset_generation.data.pronunciation_editor.context_order import (
    VERSION as ORDER_VERSION,
)
from dataset_generation.data.pronunciation_editor.context_scope import ROLES, VERSION

POLICY = "constructed_asserted_role_mass_v1"


def evidence_span(row):
    """Derive supervision from the known construction, not from model outputs."""
    if row["provenance"]["spec"] not in (VERSION, ORDER_VERSION) or row["target_operation"] not in ("DIGITS", "QUANTITY"):
        raise ValueError("role evidence is defined only for constructed v2 or order-balanced context targets")
    roles = ROLES[row["lang"]]
    if any(row["text"].count(role) != 1 for role in roles):
        raise ValueError("exactly one occurrence of each constructed role is required")
    phrase = roles[row["target_operation"] == "QUANTITY"]
    start = row["text"].index(phrase)
    end = start+len(phrase)
    a, b = row["target_span"]
    if start < b and end > a:
        raise ValueError("evidence must be outside the numerical edit")
    return start, end


def evidence_positions(row, tokenizer, prepared):
    start, end = evidence_span(row)
    encoded = tokenizer(row["lang"], row["text"], return_offsets_mapping=True, truncation=False)
    if encoded["input_ids"] != prepared["inputs"]["input_ids"]:
        raise ValueError("evidence and model tokenization differ")
    offsets = encoded["offset_mapping"]
    positions = [i for i, ((a, b), seq) in enumerate(zip(offsets, encoded.sequence_ids()))
                 if seq == 1 and b > start and a < end]
    if (not positions or offsets[positions[0]][0] > start or offsets[positions[-1]][1] < end
            or any(not prepared["inputs"]["context_source_mask"][i] for i in positions)):
        raise ValueError("source tokens must cover the complete role evidence")
    return positions


def grounding_loss(attention, allowed, edit_targets, token_targets):
    """Negative log mass on evidence; each example receives equal weight."""
    import torch
    if not (len(attention) == len(allowed) == len(edit_targets) == len(token_targets)) or not attention:
        raise ValueError("complete aligned evidence targets required")
    losses = []
    for logits, mask, edits, tokens in zip(attention, allowed, edit_targets, token_targets):
        if (not edits or not tokens or logits.shape != mask.shape
                or any(i < 0 or i >= logits.shape[0] for i in edits)
                or any(i < 0 or i >= logits.shape[1] for i in tokens)
                or len(set(edits)) != len(edits) or len(set(tokens)) != len(tokens)):
            raise ValueError("unique in-range edit and evidence indices required")
        if not mask[edits][:, tokens].all():
            raise ValueError("evidence cannot refer to masked or numerical-group tokens")
        # Mask again here so the loss cannot assign mass/gradient to excluded
        # tokens, even when called independently of the model's masked output.
        distribution = logits[edits].masked_fill(~mask[edits], float("-inf")).log_softmax(-1)
        losses.append(-distribution[:, tokens].logsumexp(-1).mean())
    return torch.stack(losses).mean()
