"""Answer questionnaire records through OpenRouter (when no GPU job can run): the same records, settings and output as
``job.py answer`` with vLLM.

    python -m eval.experiments.questionnaire.openrouter_gen --model-id qwen/qwen3.8-27b --name qwen27b --only te11,te12 \
        --out outputs/questionnaire/runs/te11or_qwen27b/out

Greedy records (n = 1, temperature 0) are one call; sampled records (n = 3, temperature 0.8, top-p 0.95) are three calls
with seeds 4, 5, 6 (vLLM drew them from seed 4 in one request). Thinking is off (``reasoning.enabled = false``); any text
before ``</think>`` is dropped as in ``job.py``. Writes ``<out>/<name>/answers.jsonl`` ({key, texts}) and
``<out>/<name>/meta.json`` (model id, providers that served it, token usage, cost). The API key is read from
``$OPENROUTER_API_KEY`` or ``~/.config/openrouter/key``; it is never printed or written.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://openrouter.ai/api/v1/chat/completions"


def api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        key = (Path.home() / ".config" / "openrouter" / "key").read_text().strip()
    return key


def clean(text: str) -> str:
    text = (text or "").strip().split("</think>")[-1]
    for tag in ("</s>", "<|eot_id|>", "<eos>", "<end_of_turn>"):
        text = text.replace(tag, "")
    return text.strip()


def call(key, model, prompt, temperature, max_tokens, seed, tries=6):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": temperature,
                "max_tokens": max_tokens, "seed": seed, "reasoning": {"enabled": False}, "usage": {"include": True}}
    if temperature > 0:
        body["top_p"] = 0.95
    data = json.dumps(body).encode("utf-8")
    for k in range(tries):
        req = urllib.request.Request(URL, data=data, headers={"Authorization": f"Bearer {key}",
                                                               "Content-Type": "application/json",
                                                               "X-Title": "questionnaire study"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                out = json.loads(r.read().decode("utf-8"))
            if out.get("error"):
                raise RuntimeError(str(out["error"])[:200])
            msg = out["choices"][0]["message"]
            return clean(msg.get("content") or ""), out.get("provider"), out.get("usage") or {}
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, RuntimeError, KeyError, IndexError) as e:
            code = getattr(e, "code", None)
            if code in (400, 401, 402, 403) and k >= 1:
                raise
            time.sleep(min(60, 2 ** k + 1))
    raise RuntimeError("no answer after retries")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", required=True, help="OpenRouter model id")
    p.add_argument("--name", required=True, help="answers folder name (the study's model key)")
    p.add_argument("--only", default="", help="comma-separated record sets (te11,te12)")
    p.add_argument("--select", default="", help="regex on record keys (a test subset)")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    from eval.experiments.questionnaire.items import records
    rows = records()
    if a.only:
        rows = [r for r in rows if r["set"] in a.only.split(",")]
    if a.select:
        rows = [r for r in rows if re.search(a.select, r["key"])]
    key = api_key()
    d = Path(a.out) / a.name
    d.mkdir(parents=True, exist_ok=True)
    jobs = []                                         # (row index, sample index, temperature, seed)
    for i, r in enumerate(rows):
        n, t = r.get("n", 1), r.get("temperature", 0.0)
        for s in range(n):
            jobs.append((i, s, t, 4 + s))
    texts = collections.defaultdict(dict)
    providers, usage, failed = collections.Counter(), collections.Counter(), []
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(call, key, a.model_id, rows[i]["prompt"], t, rows[i].get("max_tokens", 256), seed): (i, s)
                for i, s, t, seed in jobs}
        for k, f in enumerate(cf.as_completed(futs)):
            i, s = futs[f]
            try:
                text, prov, u = f.result()
            except Exception as e:                    # a failed call stays empty; the checks then reject it  # noqa: BLE001 - broad catch kept as in the run
                failed.append((rows[i]["key"], s, str(e)[:120]))
                text, prov, u = "", None, {}
            texts[i][s] = text
            providers[prov or "?"] += 1
            for kk in ("prompt_tokens", "completion_tokens", "cost"):
                if isinstance(u.get(kk), (int, float)):
                    usage[kk] += u[kk]
            if (k + 1) % 50 == 0:
                print(f"{k + 1}/{len(jobs)} calls", flush=True)
    with open(d / "answers.jsonl", "w", encoding="utf-8") as fh:
        for i, r in enumerate(rows):
            fh.write(json.dumps({"key": r["key"], "texts": [texts[i].get(s, "") for s in range(r.get("n", 1))]},
                                ensure_ascii=False) + "\n")
    meta = {"model_id": a.model_id, "name": a.name, "records": len(rows), "calls": len(jobs), "failed": len(failed),
                "providers": dict(providers), "usage": dict(usage), "failures": failed[:20]}
    (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("done", a.name, json.dumps({k: meta[k] for k in ("records", "calls", "failed", "providers", "usage")}), flush=True)


if __name__ == "__main__":
    main()
