"""Natural format stress: open chat models reformat held-out replies the way chat assistants do, words kept.

    python -m eval.experiments.input_robustness.stress gen --out OUT [--writers qwen4b,gemma4_e4b,sarvam]   (the cluster, GPU)
    python -m eval.experiments.input_robustness.stress items --out OUT                                       (CPU)

The perturbations in ``perturb.py`` are ours; a writer model formats in ways we did not think of. Each writer gets each
``holdout`` reply (never read while the sanitizer was written) under two prompts, greedy: ``md`` (format it for a chat
window: markdown, bullets, line breaks, emoji) and ``notify`` (a mobile notification: emphasis by capitals, bold,
emoji). Both say: do not add, remove, translate or change any word, number or symbol.

A reformatted reply is kept only if its word skeleton (letters and digits, any script, case and digit script folded,
everything else dropped) equals the original's: the same words in the same order, so the gold readings still apply.
The rest are counted (``kept`` rate per writer and prompt) and dropped. Kept rows become fuzz items
(``<row id>~<writer>_<prompt>~<arm>``) plus the clean rows, scored by ``fuzz score`` like the perturbations.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path

from .fuzz import load_rows, make_items

PROMPTS = {
    "md": ("You are the formatting layer of a customer-support chat app. Reformat the agent reply below for display in a "
           "chat window, the way a chat assistant formats its answers: you may add markdown (bold, bullet points, line "
           "breaks) and emoji. Do not add, remove, translate or change any word, number or symbol, and keep the language "
           "and script of every word exactly as written. Output only the formatted reply.\n\nReply:\n{text}"),
    "notify": ("Reformat the agent reply below as a short mobile notification: emphasise the important parts the way "
               "support messages do (capital letters, bold, emoji, line breaks). Do not add, remove, translate or change "
               "any word, number or symbol, and keep the language and script of every word exactly as written. Output "
               "only the reformatted reply.\n\nReply:\n{text}"),
}
WRITERS = ("qwen4b", "gemma4_e4b", "sarvam")
CHECK_TEXT = "Aapka ₹2,500 ka EMI 5 tarikh ko due hai। உங்கள் கட்டணம் ₹1,200."


def skeleton(text: str) -> list[str]:
    t = unicodedata.normalize("NFKC", text or "")
    t = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in t)
    return re.findall(r"[^\W_]+", t.lower())


def strip_wrapper(text: str) -> str:
    """drop a thinking block and a code fence or quotes the writer put around the whole reply"""
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    m = re.fullmatch(r"```[a-z]*\n?(.*?)\n?```", t, flags=re.DOTALL)
    if m:
        t = m.group(1).strip()
    if len(t) > 1 and t[0] == t[-1] and t[0] in "\"'":
        t = t[1:-1].strip()
    return t


def gpu_indices(visible: str) -> str:
    """batch gives GPU UUIDs; vLLM wants indices (as ``eval/jobs/holy.sh``)"""
    if "GPU-" not in visible:
        return visible
    rows = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], check=True, text=True,
                          capture_output=True).stdout.splitlines()
    by_uuid = {u.strip(): i.strip() for i, u in (r.split(",") for r in rows if "," in r)}
    return ",".join(by_uuid[u.strip()] for u in visible.split(",") if u.strip())


def sarvam_tok(path: Path, workdir: Path) -> Path:
    """Sarvam-M's tokenizer files with class PreTrainedTokenizerFast (as LlamaTokenizer it loses Indic text: eval/RUNBOOK.md)"""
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


def gen(a):
    with open(os.environ["RESEARCH_MANIFEST"]) as _fh:
        m = json.load(_fh)["models"]
    out = Path(a.out)
    work = out / "gen"
    work.mkdir(parents=True, exist_ok=True)
    rows = load_rows("holdout")
    env = dict(os.environ, PATH=str(Path(m["env_vllm"]).parent) + ":" + os.environ.get("PATH", ""))
    env["CUDA_VISIBLE_DEVICES"] = gpu_indices(os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    short = Path("/tmp") / f"irb_{os.environ.get('JOB_ID', 'x').split('.')[0]}"     # vLLM IPC paths must be short
    short.mkdir(parents=True, exist_ok=True)
    env.update(TMPDIR=str(short), VLLM_RPC_BASE_PATH=str(short))
    prompts = [(r["id"], k, PROMPTS[k].format(text=r["text"])) for k in PROMPTS for r in rows]
    for w in a.writers.split(","):
        dest = work / f"{w}.jsonl"
        if dest.exists():
            continue
        path = Path(m[w])
        tok = sarvam_tok(path, work) if w == "sarvam" else path
        inp = work / f"{w}_prompts.jsonl"
        inp.write_text("".join(json.dumps({"prompt": q}, ensure_ascii=False) + "\n" for _, _, q in prompts), encoding="utf-8")
        raw = work / f"{w}_answers.jsonl"
        r = subprocess.run([m["env_vllm"], "-u", "-m", "eval.experiments.input_robustness.vllm_gen", "--model", str(path),
                            "--tok", str(tok), "--inp", str(inp), "--out", str(raw), "--max-tokens", "400"], env=env, check=False)
        if r.returncode:
            print(f"writer {w} failed (exit {r.returncode}); continuing", flush=True)
            continue
        answers = [json.loads(l)["text"] for l in raw.read_text(encoding="utf-8").splitlines() if l.strip()]
        with open(dest, "w", encoding="utf-8") as f:
            f.writelines(json.dumps({"id": rid, "prompt": k, "writer": w, "raw": ans}, ensure_ascii=False, sort_keys=True) + "\n" for (rid, k, _), ans in zip(prompts, answers))
    items(a)


def items(a):
    out = Path(a.out)
    rows = {r["id"]: r for r in load_rows("holdout")}
    kept, stats = [], {}
    for f in sorted((out / "gen").glob("*.jsonl")):
        if f.name.endswith(("_prompts.jsonl", "_answers.jsonl")):
            continue
        with open(f, encoding="utf-8") as _fh:
            for line in _fh:
                g = json.loads(line)
                key = f"{g['writer']}_{g['prompt']}"
                s = stats.setdefault(key, {"n": 0, "kept": 0, "changed": 0})
                s["n"] += 1
                text = strip_wrapper(g["raw"])
                ok = skeleton(text) == skeleton(rows[g["id"]]["text"])
                if ok:
                    s["kept"] += 1
                    s["changed"] += text != rows[g["id"]]["text"]
                    kept.append((g["id"], key, text))
    by_key = {}
    for rid, key, text in kept:
        by_key.setdefault(key, {})[rid] = text
    its = make_items(list(rows.values()), [])                       # the clean rows, both arms
    from frontend.common.sanitize import sanitize
    for key, texts in by_key.items():
        for rid, text in texts.items():
            if text == rows[rid]["text"]:
                continue
            r = rows[rid]
            for arm in ("raw", "san"):
                t = sanitize(text) if arm == "san" else text
                its.append({"id": f"{rid}~{key}~{arm}", "base": rid, "pert": key, "arm": arm, "pair": r["pair"], "slice": r.get("slice"),
                                "split": r.get("split"), "text": t, "words": t.split(), "gold_labels": [], "facts": r["facts"],
                                "others": r["others"], "names": r["names"], "oracle": r["normalised"], "flags": []})
    d = out / "stress"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "items.json", "w", encoding="utf-8") as _fh:
        json.dump({"set": "stress", "n": len(its), "items": its}, _fh, ensure_ascii=False)
    (out / "kept.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats), f"{len(its)} items", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen"); g.add_argument("--out", required=True); g.add_argument("--writers", default=",".join(WRITERS))
    i = sub.add_parser("items"); i.add_argument("--out", required=True)
    a = p.parse_args()
    {"gen": gen, "items": items}[a.cmd](a)


if __name__ == "__main__":
    main()
