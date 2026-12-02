"""Pinned, resumable open-model inference, adapted from server exp13/exp14.

Input JSONL: id, messages. Output JSONL: id, texts, scores, request hash.
Only unfinished requests are evaluated. An input/model/config mismatch cannot
reuse a previous output. No silent unconstrained retry or CPU fallback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from importlib import metadata
from pathlib import Path

from .campaign import write_json

SPOKEN_CHARS = re.compile(r"^[ A-Za-zऀ-ॿ஀-௿.,'’\-!?():;/]+$")


def spoken_token_allowed(text):
    """exp14-style character guard; explicitly not a semantic constraint."""
    return bool(SPOKEN_CHARS.fullmatch(text)) and not any(c.isnumeric() for c in text)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def request_hash(row):
    return hashlib.sha256(json.dumps(row, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def complete_rows(path):
    """Ignore only an incomplete final line; reject corruption in the middle."""
    if not Path(path).exists():
        return {}
    lines = Path(path).read_bytes().splitlines(keepends=True)
    rows = {}
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if i != len(lines) - 1 or line.endswith(b"\n"):
                raise
            # Repair the truncated tail before appending new completed records.
            with Path(path).open("r+b") as f:
                f.truncate(sum(map(len, lines[:i])))
            break
        if r["id"] in rows:
            raise ValueError("duplicate completed request id")
        rows[r["id"]] = r
        if i == len(lines) - 1 and not line.endswith(b"\n"):
            # A complete record may have reached disk immediately before its
            # separator. Preserve it and make the next append a separate row.
            with Path(path).open("ab") as f:
                f.write(b"\n")
    return rows


def retry_oom(function, rows, oom_type, release):
    """Leave the failed frame/traceback before freeing memory and splitting."""
    try:
        return function(rows)
    except oom_type:
        if len(rows) == 1:
            raise
    # Retrying inside the except block would keep the exception traceback and
    # its GPU tensors alive, defeating empty_cache even for a smaller batch.
    release()
    half = len(rows) // 2
    print("OOM: reducing batch", len(rows), "to", half, flush=True)
    return (retry_oom(function, rows[:half], oom_type, release)
            + retry_oom(function, rows[half:], oom_type, release))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--requests", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default="generator", help="asset name in the frozen manifest")
    p.add_argument("--beams", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new", type=int, default=96)
    p.add_argument("--token-budget", type=int, default=12000)
    p.add_argument("--cap", type=int, default=0)
    p.add_argument("--attention", default="eager", choices=("eager", "sdpa"))
    p.add_argument("--spoken-only", action="store_true", help="exp14-style letters/space/punctuation token mask for plain readings")
    p.add_argument("--fix-mistral-regex", action="store_true", help="apply the installed tokenizer's correction for affected Mistral-derived checkpoints")
    a = p.parse_args()
    import torch
    from transformers import AutoTokenizer

    from frontend.fallback.propose import _load_causal, _stop_ids

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required; refusing an accidental CPU run")
    if a.beams < 1 or a.batch_size < 1 or a.max_new < 1:
        raise SystemExit("positive beams, batch size and output length required")
    torch.manual_seed(4)
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    model_path = manifest["models"][a.model]
    paths = Path(model_path)
    # Hash on the allocated compute node, never on the login node. A model
    # directory name alone does not pin its mutable local weight files.
    weights = sorted([*paths.glob("*.safetensors"), *paths.glob("pytorch_model*.bin")])
    if not weights:
        raise SystemExit("no local model weights found to fingerprint")
    config = {"model": model_path, "model_configs": {x.name: sha(x) for x in paths.glob("*.json")},
                  "model_weights": {x.name: sha(x) for x in weights},
                  "tokenizer_files": {x.name: sha(x) for x in paths.iterdir() if x.name in
                                   ("tokenizer.model", "spiece.model", "sentencepiece.bpe.model", "vocab.txt", "merges.txt") or x.suffix == ".jinja"},
                  "requests_sha256": sha(a.requests), "beams": a.beams, "batch_size": a.batch_size,
                  "max_new": a.max_new, "token_budget": a.token_budget, "attention": a.attention, "spoken_only": a.spoken_only,
                  "do_sample": False, "enable_thinking": False, "use_cache": True, "dtype": "bfloat16", "fix_mistral_regex": a.fix_mistral_regex, "seed": 4, "cap": a.cap,
                  "versions": {x: metadata.version(x) for x in ("torch", "transformers")}, "git_sha": manifest["git_sha"]}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    sidecar = a.output.with_suffix(".config.json")
    if sidecar.exists() and json.loads(sidecar.read_text()) != config:
        raise SystemExit("output belongs to another input/model/config/code revision")
    write_json(sidecar, config)
    rows = load_jsonl(a.requests)
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("input IDs must be unique")
    if a.cap:
        rows = rows[:a.cap]
    completed = complete_rows(a.output)
    for r in rows:
        if r["id"] in completed and completed[r["id"]]["request_sha256"] != request_hash(r):
            raise SystemExit("completed request content changed")
    todo = [r for r in rows if r["id"] not in completed]
    if not todo:
        print("all requests already complete", flush=True)
        return
    tokenizer_options = {"fix_mistral_regex": True} if a.fix_mistral_regex else {}
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, **tokenizer_options)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = _load_causal(model_path, torch.bfloat16, "cuda", None, a.attention).eval()
    stop_ids = _stop_ids(tok, model_path)
    processors = []
    if a.spoken_only:
        from transformers import LogitsProcessor
        width = model.get_output_embeddings().weight.shape[0]
        allowed = torch.zeros(width, dtype=torch.bool, device="cuda")
        special = set(tok.all_special_ids)
        permitted = [i for i in range(min(width, len(tok))) if i not in special and spoken_token_allowed(tok.decode([i]))]
        allowed[permitted + stop_ids] = True

        class SpokenMask(LogitsProcessor):
            def __call__(self, input_ids, values):
                return values.masked_fill(~allowed[:values.shape[-1]], float("-inf"))

        processors.append(SpokenMask())
    for r in todo:
        text = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        r["_ids"] = tok(text, add_special_tokens=False)["input_ids"]
        r["_request_hash"] = request_hash({k: v for k, v in r.items() if not k.startswith("_")})
    todo.sort(key=lambda r: (-len(r["_ids"]), r["id"]))

    def generate_once(part):
        t = max(len(r["_ids"]) for r in part)
        ids = torch.tensor([[tok.pad_token_id] * (t - len(r["_ids"])) + r["_ids"] for r in part], device="cuda")
        mask = torch.tensor([[0] * (t - len(r["_ids"])) + [1] * len(r["_ids"]) for r in part], device="cuda")
        args = {"do_sample": False, "use_cache": True, "max_new_tokens": a.max_new, "pad_token_id": tok.pad_token_id,
                        "eos_token_id": stop_ids, "num_beams": a.beams, "num_return_sequences": a.beams,
                        "return_dict_in_generate": True, "output_scores": a.beams > 1, "logits_processor": processors}
        if a.beams > 1:
            args.update(early_stopping=True, length_penalty=1.0)
        with torch.inference_mode():
            g = model.generate(input_ids=ids, attention_mask=mask, **args)
        texts = [tok.decode(s[t:], skip_special_tokens=True).strip() for s in g.sequences]
        scores = g.sequences_scores.float().tolist() if a.beams > 1 else [0.0] * len(texts)
        return [{"id": r["id"], "texts": texts[i * a.beams:(i + 1) * a.beams],
                           "scores": scores[i * a.beams:(i + 1) * a.beams], "request_sha256": r["_request_hash"],
                           "prompt_tokens": len(r["_ids"]), "generation_tokens": [int(len(s) - t) for s in g.sequences[i * a.beams:(i + 1) * a.beams]]}
                      for i, r in enumerate(part)]

    start, at = time.monotonic(), 0
    print(json.dumps({"model": model_path, "todo": len(todo), "config": config}, ensure_ascii=False), flush=True)
    with a.output.open("a", encoding="utf-8") as f:
        while at < len(todo):
            size = max(1, min(a.batch_size, a.token_budget // ((len(todo[at]["_ids"]) + a.max_new) * a.beams)))
            part = todo[at:at + size]
            result = retry_oom(generate_once, part, torch.OutOfMemoryError, torch.cuda.empty_cache)
            for row in result:
                f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
            at += len(part)
            if at <= a.batch_size or at % max(1, a.batch_size * 10) < size or at == len(todo):
                print(json.dumps({"done": at, "total": len(todo), "seconds": round(time.monotonic() - start, 2)}), flush=True)
    write_json(a.output.with_suffix(".metrics.json"), {"n": len(rows), "generated": len(todo),
               "seconds": time.monotonic() - start, "peak_memory_bytes": torch.cuda.max_memory_allocated(), "complete": True,
               "gpu": torch.cuda.get_device_name(), "model_class": type(model).__name__,
               "loaded_parameters": sum(p.numel() for p in model.parameters())})


if __name__ == "__main__":
    main()
