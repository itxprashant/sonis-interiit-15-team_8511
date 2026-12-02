"""Small GPU smoke: environment, model readability, and real bilingual generation."""
from __future__ import annotations

import hashlib
import json
import os
import time
from importlib import metadata
from pathlib import Path

from .campaign import write_json


def main():
    import torch
    import transformers
    from transformers import AutoTokenizer

    m = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    out = Path(os.environ["RESEARCH_OUT"])
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    torch.manual_seed(4)
    versions = {}
    for name in ("torch", "transformers", "peft", "xgrammar", "numpy", "scikit-learn", "omnivoice", "soundfile"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    report = {"versions": versions, "gpu": torch.cuda.get_device_name(), "models": {}, "generation": []}
    for name, value in m["models"].items():
        path = Path(value)
        files = sorted(path.glob("*.json"))
        report["models"][name] = {"path": str(path), "readable": path.is_dir(), "configs": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.stat().st_size < 100_000_000}}
    write_json(out / "preflight.json", report)
    model_path = m["models"]["generator"]
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = None
    errors = []
    for clsname in ("AutoModelForCausalLM", "AutoModelForMultimodalLM"):
        cls = getattr(transformers, clsname, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True).to("cuda").eval()
            break
        except (ValueError, KeyError, TypeError) as e:
            errors.append(f"{clsname}: {type(e).__name__}: {e}")
    if model is None:
        raise RuntimeError("; ".join(errors))
    for lang, text in (("Hindi", "₹250"), ("Tamil", "3 kg")):
        messages = [{"role": "user", "content": f"Write only the spoken reading of {text} in {lang}, with no digits."}]
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        start = time.monotonic()
        with torch.inference_mode():
            result = model.generate(**inputs, do_sample=False, max_new_tokens=48)
        reading = tok.decode(result[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        report["generation"].append({"language": lang, "text": text, "output": reading, "seconds": time.monotonic() - start})
        print(report["generation"][-1], flush=True)
    report["peak_memory_bytes"] = torch.cuda.max_memory_allocated()
    report["status"] = "passed"
    write_json(out / "preflight.json", report)


if __name__ == "__main__":
    main()
