"""Source-only frozen instruction features for a trainable legal-edit scorer."""
from __future__ import annotations

import hashlib
import json

from frontend.experiments.retrieval_research.llm import request_hash

from .program_choice import request

POLICY = "source_edit_prefix_features_v1"
LABELS = 10


def prepare(tokenizer, row, *, max_tokens=1024):
    # Do not even pass target/parent/template metadata to the prompt builder.
    req = request({k: row[k] for k in ("id", "text", "lang")})
    if not 2 <= len(req["legal_plans"]) <= LABELS:
        raise ValueError("two to ten legal source plans required; no candidate truncation")
    chat = tokenizer.apply_chat_template(req["messages"], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)
    # Tokenizers can merge a trailing space with its continuation. Derive the
    # actual shared token prefix rather than assume character/token boundaries.
    endings = [tokenizer(chat+'{"plan": '+str(i), add_special_tokens=False)["input_ids"]
               for i in range(LABELS)]
    common = 0
    while common < min(map(len, endings)) and len({x[common] for x in endings}) == 1:
        common += 1
    if any(len(x) != common+1 for x in endings) or len({x[-1] for x in endings}) != LABELS:
        raise ValueError("plan indices must be ten distinct single-token continuations")
    inputs = endings[0][:common]
    if not inputs or len(inputs) > max_tokens:
        raise ValueError("refusing empty or truncated source-program context")
    result = {"id": row["id"], "input_ids": inputs, "label_token_ids": [x[-1] for x in endings],
                  "plans": req["legal_plans"], "request_sha256": request_hash(req)}
    result["encoding_sha256"] = hashlib.sha256(json.dumps(
        {k:result[k] for k in ("input_ids", "label_token_ids", "plans")},
        ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return result


def inputs_for(prepared, pad_token_id, device="cuda"):
    import torch
    if not prepared or any(p["label_token_ids"] != prepared[0]["label_token_ids"] for p in prepared):
        raise ValueError("aligned single-token label vocabulary required")
    width = max(len(p["input_ids"]) for p in prepared)
    ids = [[pad_token_id]*(width-len(p["input_ids"]))+p["input_ids"] for p in prepared]
    mask = [[0]*(width-len(p["input_ids"]))+[1]*len(p["input_ids"]) for p in prepared]
    attention = torch.tensor(mask, device=device)
    # Explicit positions give each unpadded source the same rotary positions.
    return {"input_ids": torch.tensor(ids, device=device), "attention_mask": attention,
                "position_ids": (attention.cumsum(-1)-1).clamp_min(0)}


def extract(model, tokenizer, prepared, *, check_full_forward=False):
    import torch
    if model.__class__.__name__ != "MistralForCausalLM":
        raise ValueError("this feature protocol is pinned to the Sarvam Mistral backbone")
    inputs = inputs_for(prepared, tokenizer.pad_token_id)
    tokens = torch.tensor(prepared[0]["label_token_ids"], device="cuda")
    with torch.inference_mode():
        hidden = model.model(**inputs, use_cache=False, return_dict=True).last_hidden_state[:, -1, :]
        # All ten index logits use the actual frozen LM head. No new head is
        # randomly substituted for the pretrained instruction decisions.
        logits = model.lm_head(hidden).float()[:, tokens]
        parity = None
        if check_full_forward:
            reference = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()[:, tokens]
            maximum = float((reference-logits).abs().max())
            if maximum > 1e-5 or not torch.equal(reference.argmax(-1), logits.argmax(-1)):
                raise ValueError("body/LM-head feature extraction differs from the frozen forward")
            parity = {"rows": len(prepared), "maximum_logit_difference": maximum, "tolerance": 1e-5}
    if not torch.isfinite(hidden).all() or not torch.isfinite(logits).all():
        raise ValueError("finite frozen features and logits required")
    return hidden.float().cpu(), logits.cpu(), parity
