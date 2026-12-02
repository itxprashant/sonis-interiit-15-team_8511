"""the cluster entry point of the questionnaire study.

    {python} -m eval.experiments.questionnaire.job answer --model sarvam --out {out}

``answer``: every question of ``items.records()`` to one model (vLLM in the teammate env, greedy for n=1 records,
temperature 0.8 / top-p 0.95 for the sampled ones, seed 4, thinking off). Writes ``<out>/<model>/answers.jsonl``:
{key, texts} with completions decoded (Sarvam's byte-level output repaired) and anything before ``</think>`` dropped.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

CHECK_TEXT = "Aapka ₹2,500 ka EMI 5 tarikh ko due hai। உங்கள் கட்டணம் ₹1,200."


def gpu_indices(visible: str) -> str:
    """batch gives GPU UUIDs; vLLM wants indices (as ``eval/jobs/holy.sh``)."""
    if "GPU-" not in visible:
        return visible
    rows = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], check=True, text=True,
                          capture_output=True).stdout.splitlines()
    by_uuid = {u.strip(): i.strip() for i, u in (r.split(",") for r in rows if "," in r)}
    return ",".join(by_uuid[u.strip()] for u in visible.split(",") if u.strip())


def sarvam_tok(path: Path, workdir: Path) -> Path:
    """Sarvam-M's tokenizer with class PreTrainedTokenizerFast (as LlamaTokenizer it loses Indic text: eval/RUNBOOK.md)."""
    from transformers import AutoTokenizer
    tok_dir = workdir / "sarvam_tok"
    tok_dir.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "special_tokens_map.json", "config.json", "generation_config.json", "chat_template.jinja"):
        if (path / name).exists():
            shutil.copy(path / name, tok_dir / name)
    cfg = json.loads((path / "tokenizer_config.json").read_text(encoding="utf-8"))
    cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
    (tok_dir / "tokenizer_config.json").write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    back = tok.decode(tok(CHECK_TEXT, add_special_tokens=False)["input_ids"])
    if back.strip() != CHECK_TEXT:
        raise SystemExit(f"tokenizer round trip lost text: {back!r}")
    return tok_dir


def answer(a):
    from eval.experiments.questionnaire.items import records
    from eval.runner.frontends import detokenize, extract_completion
    with open(os.environ["RESEARCH_MANIFEST"]) as _fh:
        m = json.load(_fh)["models"]
    d = Path(a.out) / a.model
    d.mkdir(parents=True, exist_ok=True)
    rows = records()
    if a.only:
        rows = [r for r in rows if r["set"] in a.only.split(",")]
    if a.select:
        import re
        rows = [r for r in rows if re.search(a.select, r["key"])]
    inp, raw = d / "prompts.jsonl", d / "raw.jsonl"
    with open(inp, "w", encoding="utf-8") as f:
        f.writelines(json.dumps({k: r[k] for k in ("key", "prompt", "n", "temperature", "max_tokens")}, ensure_ascii=False) + "\n" for r in rows)
    env = dict(os.environ, PATH=str(Path(m["env_vllm"]).parent) + ":" + os.environ.get("PATH", ""))
    env["CUDA_VISIBLE_DEVICES"] = gpu_indices(os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    short = Path("/tmp") / f"pq_{os.environ.get('JOB_ID', 'x').split('.')[0]}"
    short.mkdir(parents=True, exist_ok=True)
    env.update(TMPDIR=str(short), VLLM_RPC_BASE_PATH=str(short))
    model = Path(m[a.model])
    tok = sarvam_tok(model, d) if a.model == "sarvam" else model
    r = subprocess.run([m["env_vllm"], "-u", "-m", "eval.experiments.questionnaire.vllm_gen", "--model", str(model),
                        "--tok", str(tok), "--inp", str(inp), "--out", str(raw), "--max-len", "4096"]
                       + (["--util", "0.92"] if a.model == "qwen27b" else []), env=env, check=False)
    if r.returncode:
        raise SystemExit(f"vllm failed ({r.returncode})")
    with open(d / "answers.jsonl", "w", encoding="utf-8") as f, open(raw, encoding="utf-8") as _fh:
        for line in _fh:
            x = json.loads(line)
            x["texts"] = [extract_completion(detokenize(t)) for t in x["texts"]]
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("done", a.model, len(rows), flush=True)


def loop(a):
    """Run 4: the agentic loop for one model (loads it once, in the vLLM env, as one subprocess)."""
    with open(os.environ["RESEARCH_MANIFEST"]) as _fh:
        man = json.load(_fh)
    m, data = man["models"], man["data"]
    d = Path(a.out) / "loop" / a.model
    d.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PATH=str(Path(m["env_vllm"]).parent) + ":" + os.environ.get("PATH", ""))
    env["CUDA_VISIBLE_DEVICES"] = gpu_indices(os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    short = Path("/tmp") / f"pq_{os.environ.get('JOB_ID', 'x').split('.')[0]}"
    short.mkdir(parents=True, exist_ok=True)
    env.update(TMPDIR=str(short), VLLM_RPC_BASE_PATH=str(short))
    model = Path(m[a.model])
    tok = sarvam_tok(model, d) if a.model == "sarvam" else model
    r = subprocess.run([m["env_vllm"], "-u", "-m", "eval.experiments.questionnaire.loop", "--model", a.model,
                        "--path", str(model), "--tok", str(tok), "--surfaces", data["corpus_surfaces"], "--out", str(d),
                        "--rounds", str(a.rounds), "--util", "0.92" if a.model == "qwen27b" else "0.88",
                        "--version", str(a.version)], env=env, check=False)
    if r.returncode:
        raise SystemExit(f"loop failed ({r.returncode})")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("answer")
    s.add_argument("--model", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--only", default="", help="comma-separated item sets (gold,pool,probe); default all")
    s.add_argument("--select", default="", help="regex on record keys")
    lp = sub.add_parser("loop")
    lp.add_argument("--model", required=True)
    lp.add_argument("--out", required=True)
    lp.add_argument("--rounds", type=int, default=6)
    lp.add_argument("--version", type=int, default=1)
    a = p.parse_args()
    {"answer": answer, "loop": loop}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
