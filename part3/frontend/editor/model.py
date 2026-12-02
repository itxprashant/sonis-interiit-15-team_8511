"""Source encoder with separate grouping and editing-operation scores.

Each source is encoded once. No candidate readings, target records, type hints
or retrieval judgments enter its features. Group alternatives use character
pointers onto that source. Numerical facts are carried by executable operations.
"""
from __future__ import annotations

import torch
from torch import nn

from .facts import OPERATIONS, plans, projection_ids


class Editor(nn.Module):
    def __init__(self, encoder, hidden):
        super().__init__()
        self.encoder = encoder
        self.operation = nn.Linear(hidden, len(OPERATIONS))
        self.start = nn.Linear(hidden, 1)
        self.end = nn.Linear(hidden, 1)

    def forward(self, inputs, masks, starts, ends, owners, operations):
        hidden = self.encoder(**inputs).last_hidden_state.float()
        states = hidden[owners]
        pooled = (states*masks.unsqueeze(-1)).sum(1)/masks.sum(1, keepdim=True).clamp(min=1)
        op_scores = self.operation(pooled).gather(1, operations[:, None]).squeeze(1)
        row = torch.arange(len(owners), device=owners.device)
        group_scores = self.start(states[row, starts]).squeeze(-1)+self.end(states[row, ends]).squeeze(-1)
        return op_scores+group_scores


class Coder:
    def __init__(self, tokenizer):
        if not tokenizer.is_fast:
            raise ValueError("exact source character alignment needs a fast tokenizer")
        self.tokenizer = tokenizer

    def prepare(self, row):
        # Whitelist model inputs: supervision metadata is never tokenized.
        text, lang = row["text"], row["lang"]
        choices = plans(text, lang)
        encoded = self.tokenizer(lang, text, return_offsets_mapping=True, truncation=False)
        if len(encoded["input_ids"]) > 384:
            raise ValueError("refusing to truncate a numerical source")
        offsets, sequence = encoded.pop("offset_mapping"), encoded.sequence_ids()
        positions = []
        for p in choices:
            at = [i for i, ((a, b), seq) in enumerate(zip(offsets, sequence))
                  if seq == 1 and b > p["start"] and a < p["end"]]
            if p["operation"] == "COPY":
                at = [0]
            elif not at or offsets[at[0]][0] > p["start"] or offsets[at[-1]][1] < p["end"]:
                raise ValueError("tokenizer does not cover a proposed source edit")
            positions.append(at)
        return {"id": row["id"], "inputs": dict(encoded), "positions": positions, "plans": choices}

    def batch(self, prepared, device):
        width = max(len(r["inputs"]["input_ids"]) for r in prepared)
        inputs = {k: torch.zeros((len(prepared), width), dtype=torch.long) for k in prepared[0]["inputs"]}
        inputs["input_ids"].fill_(self.tokenizer.pad_token_id)
        masks, starts, ends, owners, operations, sizes = [], [], [], [], [], []
        for owner, row in enumerate(prepared):
            for k, v in row["inputs"].items():
                inputs[k][owner, :len(v)] = torch.tensor(v)
            sizes.append(len(row["plans"]))
            for p, at in zip(row["plans"], row["positions"]):
                mask = torch.zeros(width)
                mask[at] = 1
                masks.append(mask)
                starts.append(at[0]); ends.append(at[-1]); owners.append(owner)
                operations.append(OPERATIONS.index(p["operation"]))
        args = [{k: v.to(device) for k, v in inputs.items()}, torch.stack(masks).to(device)]
        args.extend(torch.tensor(v, device=device) for v in (starts, ends, owners, operations))
        return args, sizes


def build(encoder_path, *, rank=16, device="cuda", adapter=None):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(encoder_path, local_files_only=True, use_fast=True)
    base = AutoModel.from_pretrained(encoder_path, local_files_only=True, attn_implementation="eager")
    for p in base.parameters():
        p.requires_grad = False
    enc = PeftModel.from_pretrained(base, str(adapter)) if adapter else get_peft_model(
        base, LoraConfig(r=rank, lora_alpha=2*rank, lora_dropout=0.05, target_modules=["query", "value"]))
    return Editor(enc, base.config.hidden_size).to(device), Coder(tok)


def scores(model, coder, prepared, device="cuda"):
    args, sizes = coder.batch(prepared, device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
        logits = model(*args).float()
    return list(logits.split(sizes))


def acceptable(row, choices):
    return [i for i, p in enumerate(choices) if p["fact"] == row["target_fact"]
            and p["operation"] == row["target_operation"]
            and [p["start"], p["end"]] == row["target_span"]]


def text_loss(logits, targets):
    if any(not t for t in targets) or len(logits) != len(targets):
        raise ValueError("each supervised source requires at least one legal target")
    return torch.stack([x.logsumexp(0)-x[t].logsumexp(0) for x, t in zip(logits, targets)]).mean()


def projected_js(left, right, a, b, size):
    """JS after summing probability over semantic equivalents; differentiable."""
    pa = torch.zeros(size, device=left.device).scatter_add(0, torch.tensor(a, device=left.device), left.softmax(0))
    pb = torch.zeros(size, device=right.device).scatter_add(0, torch.tensor(b, device=right.device), right.softmax(0))
    mean = (pa+pb)/2
    eps = torch.finfo(pa.dtype).tiny
    return ((pa*(pa.clamp_min(eps).log()-mean.clamp_min(eps).log())).sum()
            +(pb*(pb.clamp_min(eps).log()-mean.clamp_min(eps).log())).sum())/2


def consistency_loss(logits, prepared, pairs):
    if len(logits) != 2*len(pairs) or len(prepared) != len(logits):
        raise ValueError("consistency requires complete ordered original/mutation pairs")
    facts, operations = [], []
    for i, pair in enumerate(pairs):
        a, b = prepared[2*i], prepared[2*i+1]
        if (a["id"], b["id"]) != (pair["original"]["id"], pair["mutation"]["id"]):
            raise ValueError("counterfactual pair alignment mismatch")
        for use_ops, losses in [(False, facts), (True, operations)]:
            ia, ib, n = projection_ids(a["plans"], b["plans"], pair["relation"], operations=use_ops)
            losses.append(projected_js(logits[2*i], logits[2*i+1], ia, ib, n))
    return torch.stack(facts).mean(), torch.stack(operations).mean()


def heads(model):
    return {name: getattr(model, name).state_dict() for name in ("operation", "start", "end")}


def load(directory, encoder_path, *, device="cuda"):
    import json
    from pathlib import Path
    directory = Path(directory)
    cfg = json.loads((directory/"config.json").read_text())
    model, coder = build(encoder_path, rank=cfg["rank"], device=device, adapter=directory/"adapter")
    state = torch.load(directory/"heads.pt", map_location=device, weights_only=True)
    for name, weights in state.items():
        getattr(model, name).load_state_dict(weights)
    if cfg.get("mask_number", False):
        from .value_mask import mask_coder
        coder = mask_coder(coder)
    model.eval()
    return model, coder
