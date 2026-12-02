"""Bind source-token readouts to the unchanged canonical instruction prefix."""
from __future__ import annotations

import hashlib
import json

from frontend.editor.group_program import descriptors

from .prefix_features import inputs_for
from .prefix_features import prepare as prepare_prefix
from .program_choice import request

POLICY = "canonical_source_token_features_v1"


def prepare(tokenizer, row, *, max_tokens=1024):
    canonical = prepare_prefix(tokenizer, row, max_tokens=max_tokens)
    req = request({k: row[k] for k in ("id", "text", "lang")})
    content = req["messages"][-1]["content"]
    encoded_source = json.dumps(row["text"], ensure_ascii=False)
    # sort_keys places the top-level source last. Candidate snippets can contain
    # the same text, so never locate the source with an unconstrained text search.
    if not content.endswith(', "source": ' + encoded_source + '}'):
        raise ValueError("canonical top-level source field required")
    chat = tokenizer.apply_chat_template(req["messages"], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)
    if chat.count(content) != 1:
        raise ValueError("one exact serialized user message required")
    start = chat.index(content) + len(content) - len(encoded_source)
    end = start + len(encoded_source) - 2
    encoded = tokenizer(chat + '{"plan": 0', add_special_tokens=False,
                        return_offsets_mapping=True, truncation=False)
    if encoded["input_ids"] != canonical["input_ids"] + [canonical["label_token_ids"][0]]:
        raise ValueError("offset extraction changed the canonical prefix")
    offsets = encoded.get("offset_mapping", [])
    if len(offsets) != len(encoded["input_ids"]):
        raise ValueError("complete actual tokenizer offsets required")
    selected, covered = [], set()
    for i, (a, b) in enumerate(offsets[:len(canonical["input_ids"])]):
        if not 0 <= a <= b <= len(chat + '{"plan": 0'):
            raise ValueError("invalid tokenizer character offset")
        if a < end and b > start:
            selected.append(i)
            covered.update(range(max(start, a), min(end, b)))
    if (not selected or start >= end or chat[start:end] != encoded_source[1:-1]
            or any(i not in covered and not chat[i].isspace() for i in range(start, end))):
        raise ValueError("tokenizer must cover the entire escaped source field without truncation")
    result = dict(canonical, source_token_indices=selected, source_char_span=[start, end],
                  source_token_offsets=[list(offsets[i]) for i in selected],
                  descriptors=descriptors(row, canonical["plans"]),
                  serialized_chat_sha256=hashlib.sha256(chat.encode()).hexdigest())
    result["source_encoding_sha256"] = hashlib.sha256(json.dumps(
        {k: v for k, v in result.items() if k not in ("id", "request_sha256")},
        ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return result


def canonical_part(item):
    return {k: item[k] for k in ("id", "input_ids", "label_token_ids", "plans",
                                "request_sha256", "encoding_sha256")}


def extract(model, tokenizer, prepared, *, check_full_forward=False):
    import torch
    if model.__class__.__name__ != "MistralForCausalLM":
        raise ValueError("this protocol requires the frozen Sarvam Mistral backbone")
    inputs = inputs_for(prepared, tokenizer.pad_token_id)
    labels = torch.tensor(prepared[0]["label_token_ids"], device="cuda")
    with torch.inference_mode():
        states = model.model(**inputs, use_cache=False, return_dict=True).last_hidden_state
        hidden = states[:, -1, :]
        logits = model.lm_head(hidden).float()[:, labels]
        tokens = states.new_zeros((len(prepared), max(len(p["source_token_indices"]) for p in prepared),
                                   states.shape[-1]))
        mask = torch.zeros(tokens.shape[:2], device="cuda", dtype=torch.bool)
        for i, item in enumerate(prepared):
            positions = torch.tensor(item["source_token_indices"], device="cuda")
            positions += states.shape[1] - len(item["input_ids"])
            tokens[i, :len(positions)] = states[i, positions]
            mask[i, :len(positions)] = True
        parity = None
        if check_full_forward:
            reference = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()[:, labels]
            maximum = float((reference - logits).abs().max())
            if maximum > 1e-5 or not torch.equal(reference.argmax(-1), logits.argmax(-1)):
                raise ValueError("source features differ from the unchanged full LM forward")
            from .prefix_features import extract as old_extract
            old_hidden, old_logits, _ = old_extract(model, tokenizer, prepared)
            if not torch.equal(old_hidden, hidden.float().cpu()) or not torch.equal(old_logits, logits.cpu()):
                raise ValueError("canonical body/LM-head extraction changed on the same batch")
            parity = {"rows": len(prepared), "maximum_logit_difference": maximum,
                          "canonical_hidden_and_logits_identical": True, "tolerance": 1e-5}
    values = {"hidden": hidden.float().cpu(), "logits": logits.cpu(),
                  "source_tokens": tokens.cpu(), "source_mask": mask.cpu()}
    if any(not torch.isfinite(v).all() for v in values.values()):
        raise ValueError("finite frozen source features required")
    return values, parity


def collect(rows, model_directory, out, *, expected_model, reference_prepared=None, batch_size=8):
    """Extract one immutable cache on an allocated node, without fitting heads."""
    import gc
    import time
    from importlib import metadata
    from pathlib import Path

    import torch
    from transformers import AutoTokenizer

    from dataset_generation.data.retrieval_research.supervision import write
    from frontend.experiments.retrieval_research.campaign import write_json
    from frontend.experiments.retrieval_research.llm import sha
    from frontend.fallback.propose import _load_causal
    from shared.paths import ROOT

    from .program_residual import model_identity

    if not torch.cuda.is_available() or not rows or batch_size != 8:
        raise ValueError("allocated CUDA, complete sources and unchanged batch size eight required")
    if len({r["id"] for r in rows}) != len(rows) or (out / "feature_manifest.json").exists():
        raise ValueError("unique source rows and new immutable feature output required")
    phase_start = time.perf_counter()
    identity = model_identity(Path(model_directory))
    if identity != expected_model:
        raise ValueError("frozen Sarvam model/tokenizer asset changed")
    tokenizer = AutoTokenizer.from_pretrained(model_directory, local_files_only=True, fix_mistral_regex=True)
    if not tokenizer.is_fast:
        raise ValueError("actual fast-tokenizer offsets are required")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prepared = [prepare(tokenizer, row) for row in rows]
    if reference_prepared is not None and any(canonical_part(p) != reference_prepared[p["id"]] for p in prepared):
        raise ValueError("canonical source encodings differ from the historical cache")
    checked = set()
    for row, item in zip(rows, prepared):
        cell = (row["provenance"]["spec"], row["lang"])
        if cell not in checked:
            poisoned = prepare(tokenizer, dict(row, id="poison", target_fact=None, target_operation="COPY",
                target_span=[0, 0], context_template="poison", context_order="poison", parent_id="poison"))
            if ({k: v for k, v in item.items() if k not in ("id", "request_sha256")}
                    != {k: v for k, v in poisoned.items() if k not in ("id", "request_sha256")}):
                raise ValueError("metadata changed source features")
            checked.add(cell)
        if descriptors(row, item["plans"][::-1]) != item["descriptors"][::-1]:
            raise ValueError("source descriptors must follow candidate permutation")
    probes = (("en", 'The "source" code is 00804.\nKeep \\ intact.'),
              ("hi", "इसका कोड ००८०४ है।"), ("ta", "குறியீடு ௦௦௮௦௪ ஆகும்."))
    for lang, text in probes:
        prepare(tokenizer, {"id": "offset_probe", "text": text, "lang": lang})
    preprocessing_seconds = time.perf_counter() - phase_start
    width = max(len(p["source_token_indices"]) for p in prepared)
    values = {"hidden": torch.empty((len(rows), 5120)), "logits": torch.empty((len(rows), 10)),
        "source_tokens": torch.zeros((len(rows), width, 5120), dtype=torch.bfloat16),
        "source_mask": torch.zeros((len(rows), width), dtype=torch.bool),
        "descriptors": torch.tensor([p["descriptors"] + [[0.] * 11] * (10 - len(p["plans"])) for p in prepared])}
    load_start = time.perf_counter()
    model = _load_causal(str(model_directory), torch.bfloat16, "cuda", None, "eager").eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    if model.config.hidden_size != 5120:
        raise ValueError("unchanged 5120-dimensional Sarvam backbone required")
    load_seconds = time.perf_counter() - load_start
    parameters = sum(p.numel() for p in model.parameters())
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    forward_checks, checked = [], set()
    for at in range(0, len(rows), batch_size):
        cells = {(r["provenance"]["spec"], r["lang"]) for r in rows[at:at + batch_size]}
        batch, check = extract(model, tokenizer, prepared[at:at + batch_size],
                               check_full_forward=bool(cells - checked))
        for name, data in batch.items():
            if name.startswith("source_"):
                values[name][at:at + len(data), :data.shape[1]] = data
            else:
                values[name][at:at + len(data)] = data
        if check is not None:
            forward_checks.append(dict(check, offset=at, cells=sorted(cells - checked)))
        checked.update(cells)
        if at % (32 * batch_size) == 0:
            print(json.dumps({"feature_rows": min(at + batch_size, len(rows)), "total_rows": len(rows)}), flush=True)
    torch.cuda.synchronize()
    metrics = {"seconds": time.perf_counter() - start, "rows": len(rows), "batch_size": batch_size,
        "preprocessing_seconds": preprocessing_seconds, "load_seconds": load_seconds,
        "peak_memory_bytes": torch.cuda.max_memory_allocated(), "loaded_parameters": parameters,
        "maximum_source_tokens": width, "total_source_tokens": sum(len(p["source_token_indices"]) for p in prepared),
        "source_cache_bytes": values["source_tokens"].numel() * 2,
        "forward_checks": forward_checks, "metadata_poisoning_cells": len(checked), "actual_offset_probes": len(probes),
        "scope": "frozen_source_prefill_not_audio_latency_or_head_training"}
    del model, tokenizer, batch
    gc.collect()
    torch.cuda.empty_cache()
    cache = out / "cache"
    cache.mkdir(parents=True)
    torch.save(values, cache / "features.pt")
    write(out / "source_features.jsonl", prepared)
    bound = {"policy": POLICY, "model": identity, "seed": 4, "dtype": "bfloat16", "attention": "eager",
        "fix_mistral_regex": True, "full_backbone_frozen": True, "feature_sha256": sha(cache / "features.pt"),
        "source_features_sha256": sha(out / "source_features.jsonl"), "metrics": metrics,
        "feature_sources": {p: sha(ROOT / p) for p in (
            "frontend/experiments/pronunciation_editor/source_features.py",
            "frontend/experiments/pronunciation_editor/prefix_features.py",
            "frontend/experiments/pronunciation_editor/program_choice.py",
            "frontend/editor/group_program.py", "frontend/editor/facts.py")},
        "versions": {p: metadata.version(p) for p in ("torch", "transformers")}}
    write_json(out / "feature_manifest.json", bound)
    # Reload ordinary tensors: inference-mode tensors cannot be saved for head autograd.
    del values
    gc.collect()
    return prepared, torch.load(cache / "features.pt", map_location="cpu", weights_only=True), bound
