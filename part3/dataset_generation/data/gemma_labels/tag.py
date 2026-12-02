"""Tag cleaned rows with Gemma (prompt v3e) through an OpenAI-compatible vLLM server. Resumable, shardable.

  python dataset_generation/data/gemma_labels/tag.py --rows dataset_generation/data/gemma_labels/out/clean/rows.jsonl --out dataset_generation/data/gemma_labels/out/tag/tags.jsonl --url http://127.0.0.1:8000/v1
                    [--shard 0/1] [--workers 256] [--limit N] [--splits train,dev,test_in,test_b,test_c]
                    [--prompt prompt | path/to/prompt.py]   (v5a: dataset_generation/data/tagging_v5/prompt.py)

Each output line: {id, source, pair, split, tokens, tags, langs, p_tag, p_lang, status}
  p_tag / p_lang = probability of the chosen first token of the TAG / lang word (None if not returned).
Rows already in --out (any status) are skipped, so a rerun only does what is missing.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import re
import sys
import threading
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib
import importlib.util

import prompt as P
import prompt_pack as PK

MODEL = "google/gemma-4-31B-it"
LINE = re.compile(r"^\s*[`*\-]*\s*(\d+)\s*\*?[.):]?\s+([A-Za-z]+)\s+([A-Za-z]{2})\b", re.MULTILINE)


def load_prompt(name):
    """a prompt module next to this file (prompt) or the path of a prompt file with the same interface"""
    if not name.endswith(".py"): return importlib.import_module(name)
    spec = importlib.util.spec_from_file_location("prompt_from_path", name); mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def call(url, items, timeout=900):
    """items: one dict (single prompt) or a list (packed prompt)"""
    if isinstance(items, list):
        n = sum(len(x["tokens"]) for x in items); msgs = PK.build_messages(items); mt = 14 * n + 40 * len(items) + 64
    else:
        n = len(items["tokens"]); msgs = P.build_messages(items); mt = (14 if not hasattr(P, "locate") else 6) * n + 64
    body = {"model": MODEL, "messages": msgs, "temperature": 0, "seed": 4, "max_tokens": mt, "logprobs": True}
    last = None
    for k in range(5):
        try:
            r = requests.post(url + "/chat/completions", json=body, timeout=timeout); r.raise_for_status()
            ch = r.json()["choices"][0]
            return ch["message"]["content"] or "", (ch.get("logprobs") or {}).get("content") or [], None
        except Exception as e:  # noqa: BLE001 - a failing item is recorded, the run goes on
            last = repr(e)[:200]; time.sleep(min(30, 2 ** k))
    return "", [], last


def parse(text, lp, n, offset=0, end=None):
    """parse one reply's answer text[offset:end]; probabilities come from the matching logprob tokens"""
    starts, pos = [], 0
    for t in lp: starts.append(pos); pos += len(t["token"])
    def prob(ch):
        if not starts: return None
        k = max(i for i, s in enumerate(starts) if s <= ch)
        return round(math.exp(lp[k]["logprob"]), 4)
    tags, langs, pt, pl = [None] * n, [None] * n, [None] * n, [None] * n
    for m in LINE.finditer(text, offset, end if end is not None else len(text)):
        i = int(m.group(1)) - 1
        if not 0 <= i < n: continue
        t, l = m.group(2).upper(), m.group(3).lower()
        tags[i] = t if t in P.TAGS else None; langs[i] = l if l in P.LANGS else None
        pt[i], pl[i] = prob(m.start(2)), prob(m.start(3))
    ok = all(tags) and all(langs)
    return tags, langs, pt, pl, "ok" if ok else "short"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1"); ap.add_argument("--shard", default="0/1")
    ap.add_argument("--workers", type=int, default=256); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--splits", default="train,dev,test_in,test_b,test_c")
    ap.add_argument("--pack", type=int, default=1, help="replies per request (1 = single prompt)")
    ap.add_argument("--prompt", default="prompt", help="prompt module: prompt (line per token), or the path of a prompt .py file")
    a = ap.parse_args()
    global P
    P = load_prompt(a.prompt)
    if not hasattr(P, "locate"): PK.P = P                         # --pack uses the chosen prompt's system text and examples
    si, sn = map(int, a.shard.split("/")); keep = set(a.splits.split(","))
    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as _fh1:
            for line in _fh1:
                try: done.add(json.loads(line)["id"])
                except Exception: pass  # noqa: BLE001, S110 - a failing item is skipped, the run goes on
    todo = []
    with open(a.rows, encoding="utf-8") as _fh:
        for line in _fh:
            r = json.loads(line)
            if r["split"] not in keep or r["id"] in done: continue
            if int(hashlib.md5(r["id"].encode()).hexdigest()[:8], 16) % sn != si: continue
            todo.append(r)
            if a.limit and len(todo) >= a.limit: break
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    print(f"shard {a.shard}: {len(done)} already done, {len(todo)} to tag, prompt sha1 "
          f"{hashlib.sha1(P.SYSTEM.encode()).hexdigest()[:10]}", flush=True)
    lock = threading.Lock(); fout = open(a.out, "a", encoding="utf-8"); t0 = time.time(); cnt = {"ok": 0, "bad": 0}  # noqa: SIM115 - the handle is kept open or the call shares its statement

    def one(rows):
        items = [{"id": r["id"], "pair": r["pair"], "tokens": r["text"].split()} for r in rows]
        if a.pack == 1:
            text, lp, err = call(a.url, items[0]); spans = [(0, None)]
        else:
            text, lp, err = call(a.url, items)
            heads = list(PK.HEAD.finditer(text)); spans = []
            for r_i in range(1, len(items) + 1):
                h = [m for m in heads if int(m.group(1)) == r_i]
                if not h: spans.append(None); continue
                nxt = [m.start() for m in heads if m.start() > h[0].end()]
                spans.append((h[0].end(), nxt[0] if nxt else None))
        recs = []
        for r, item, sp in zip(rows, items, spans):
            n = len(item["tokens"])
            tags, langs, pt, pl, st = parse(text, lp, n, *sp) if sp else ([None] * n, [None] * n, [None] * n, [None] * n, "short")
            recs.append({"id": r["id"], "source": r["source"], "pair": r["pair"], "split": r["split"], "tokens": item["tokens"], "tags": tags,
                             "langs": langs, "p_tag": pt, "p_lang": pl, "status": "error" if err else st, "raw": None if st == "ok" else text[:2000]})
        with lock:
            for rec in recs:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); cnt["ok" if rec["status"] == "ok" else "bad"] += 1
            k = cnt["ok"] + cnt["bad"]
            if k // 2000 != (k - len(recs)) // 2000:
                fout.flush(); el = time.time() - t0
                print(f"{time.strftime('%H:%M:%S')} {k}/{len(todo)} ({cnt['bad']} not ok) {k / el * 60:.0f} rows/min, "
                      f"eta {(len(todo) - k) / max(k / el, 1e-9) / 60:.0f} min", flush=True)

    groups = [todo[i:i + a.pack] for i in range(0, len(todo), a.pack)]
    with cf.ThreadPoolExecutor(a.workers) as ex: list(ex.map(one, groups))
    fout.close()
    print(f"done {cnt} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
