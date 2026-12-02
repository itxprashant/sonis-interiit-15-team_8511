"""MuRIL LoRA candidate scorer with retrieved evidence and an abstention option.

Adapted from spelling_ranker/train/train.py (8389435). The public encoder is
loaded directly: no task-trained legacy tagger weights enter this model.
The multi-positive ranking objective is established in Wu, Gorman & Sproat
(2016), arXiv:1609.06649; the experiment tests evidence conditioning, not a new loss.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch import nn

MAX_LENGTH = 512
NO_READING = "[no faithful candidate]"


class EvidenceRanker(nn.Module):
    def __init__(self, encoder, hidden):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(hidden, 1)
        self.prior_weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, ids, attention, types, candidate_mask, prior):
        hidden = self.encoder(input_ids=ids, attention_mask=attention, token_type_ids=types).last_hidden_state.float()
        pooled = (hidden * candidate_mask.unsqueeze(-1)).sum(1) / candidate_mask.sum(1, keepdim=True).clamp(min=1)
        return self.head(pooled).squeeze(-1) + self.prior_weight * prior


class Coder:
    def __init__(self, tokenizer, evidence=True):
        self.tokenizer, self.evidence = tokenizer, evidence

    def encode(self, row, candidate):
        t = self.tokenizer
        enc = lambda text: t.encode(text, add_special_tokens=False)
        # Reserve source/candidate before truncating context or evidence. Reject
        # rather than silently losing part of a long factual span.
        original = enc(f"{row['tag']} {row['lang']} {row['orig']}")
        choice = enc(candidate)
        if not choice:
            choice = [t.unk_token_id]
        if len(original) + len(choice) > 280:
            raise ValueError(f"source/candidate exceeds factual token budget: {row['id']}")
        left = enc(" ".join(row["left"]))[-48:]
        right = enc(" ".join(row["right"]))[:40]
        prefix = [t.cls_token_id] + left
        a, b = len(prefix), len(prefix) + len(choice)
        first = prefix + choice + right + [t.sep_token_id]
        second = original + [t.sep_token_id]
        if self.evidence:
            shots = row.get("evidence", [])[:4]
            for shot in shots:
                piece = enc(f"{shot['lang']} {shot['orig']} => {shot['reading']}") + [t.sep_token_id]
                if len(first) + len(second) + len(piece) <= MAX_LENGTH:
                    second.extend(piece)
        return first + second, len(first), a, b

    def batch(self, rows, device, *, supervised=True):
        sequences, priors, owners, gold = [], [], [], []
        for n, row in enumerate(rows):
            candidates = row["cands"] + [NO_READING]
            feat = row.get("feat") or [0.0] * len(row["cands"])
            # Per-decision centering keeps LM score calibration from dominating
            # one language solely because its tokenizer uses more pieces.
            mean = sum(feat) / max(1, len(feat))
            sd = (sum((x - mean) ** 2 for x in feat) / max(1, len(feat))) ** 0.5
            normalized = [(x - mean) / max(sd, 0.1) for x in feat] + [0.0]
            for candidate, f in zip(candidates, normalized):
                sequences.append(self.encode(row, candidate))
                priors.append(f)
                owners.append(n)
            if supervised:
                if "acceptable" not in row:
                    raise ValueError("supervised batches require explicit acceptable labels")
                acceptable = row["acceptable"]
                gold.append(acceptable if acceptable else [len(row["cands"])])
        width = max(len(s[0]) for s in sequences)
        ids = torch.full((len(sequences), width), self.tokenizer.pad_token_id, dtype=torch.long)
        att = torch.zeros_like(ids)
        types = torch.zeros_like(ids)
        mask = torch.zeros_like(ids, dtype=torch.float)
        for i, (s, first, a, b) in enumerate(sequences):
            ids[i, :len(s)] = torch.tensor(s)
            att[i, :len(s)] = 1
            types[i, first:len(s)] = 1
            mask[i, a:b] = 1
        count = max(len(r["cands"]) + 1 for r in rows)
        slots = torch.full((len(rows), count), -1, dtype=torch.long)
        target = torch.zeros_like(slots, dtype=torch.bool) if supervised else None
        seen = [0] * len(rows)
        for i, owner in enumerate(owners):
            slots[owner, seen[owner]] = i
            seen[owner] += 1
        for i, acceptable in enumerate(gold):
            target[i, acceptable] = True
        tensors = [ids, att, types, mask, torch.tensor(priors, dtype=torch.float)]
        return [x.to(device) for x in tensors], slots.to(device), target.to(device) if supervised else None


def build(encoder_path, rank=16, evidence=True, adapter=None, device="cuda"):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(encoder_path, local_files_only=True)
    base = AutoModel.from_pretrained(encoder_path, local_files_only=True)
    for p in base.parameters():
        p.requires_grad = False
    if adapter:
        enc = PeftModel.from_pretrained(base, str(adapter))
    else:
        enc = get_peft_model(base, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
                                             target_modules=["query", "value"]))
    model = EvidenceRanker(enc, base.config.hidden_size).to(device)
    return model, Coder(tok, evidence=evidence)


def scores(model, coder, rows, device="cuda", *, supervised=True):
    args, slots, target = coder.batch(rows, device, supervised=supervised)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
        flat = model(*args).float()
    table = torch.where(slots >= 0, flat[slots.clamp(min=0)], torch.full_like(slots, -1e4, dtype=torch.float))
    return table, target


def infer(model, coder, rows, batch_size=16, device="cuda"):
    """Select candidates without reading labels or manufacturing NONE targets."""
    if batch_size < 1:
        raise ValueError("positive inference batch size required")
    was_training = model.training
    model.eval()
    predictions = []
    try:
        with torch.inference_mode():
            for at in range(0, len(rows), batch_size):
                part = rows[at:at + batch_size]
                logits, _ = scores(model, coder, part, device, supervised=False)
                for row, sc in zip(part, logits.float().tolist()):
                    sc = sc[:len(row["cands"]) + 1]
                    if not all(math.isfinite(value) for value in sc):
                        raise ValueError(f"non-finite inference scores: {row['id']}")
                    picked = max(range(len(sc)), key=sc.__getitem__)
                    predictions.append({"id": row["id"], "pick": picked, "logits": sc})
    finally:
        model.train(was_training)
    return predictions


def multiple_answer_loss(table, target):
    return (torch.logsumexp(table, dim=-1) - torch.logsumexp(table.masked_fill(~target, -1e4), dim=-1)).mean()


def load(directory, encoder_path, device="cuda"):
    directory = Path(directory)
    cfg = json.loads((directory / "config.json").read_text())
    model, coder = build(encoder_path, cfg["rank"], cfg["evidence"], adapter=directory / "adapter", device=device)
    head = torch.load(directory / "head.pt", map_location=device, weights_only=True)
    model.head.load_state_dict(head["head"])
    model.prior_weight.data.copy_(head["prior_weight"].to(device))
    model.eval()
    return model, coder
