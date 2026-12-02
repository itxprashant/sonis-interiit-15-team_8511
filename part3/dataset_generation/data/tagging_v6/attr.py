"""Attribute pass (schema v6, level 2): Gemma 31B picks the context subclass of every already-labelled span. Resumable, shardable.

  python dataset_generation/data/tagging_v6/attr.py --rows labels.jsonl --out attrs.jsonl --url http://127.0.0.1:8000/v1 \
         [--shard 0/4] [--workers 256] [--limit N] [--splits train,dev,validation]

Input rows: {id, pair, tokens, tags, langs, ...} with v16 leaf tags (prompt v5a / rule16 / eval gold). A span = a maximal run of one
non-PLAIN tag and lang. Spans whose leaf has values in shared.tags_v6.ASK are asked in ONE request per row: the reply is shown with
the spans marked [[k: ...]], and the answer is JSON {"s1": value, ...} constrained by an xgrammar JSON schema (enum per span).
temperature 0, seed 4. Rows with no askable span are written without a call.

Output row = input row + {spans: [{i, j, leaf, s}], attr_status: ok | none | error, attr_prompt: sha1[:10]}; s = "LEAF.value"
(a leaf with no ASK values gets "LEAF.default"). Rows already in --out are skipped.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from shared.tags_v6 import ASK

MODEL = "google/gemma-4-31B-it"

SYSTEM_HEAD = """# Role
You help an Indian text-to-speech system read agent replies written in Hindi-English (hi-en) or Tamil-English (ta-en).
Some spans in the reply are already marked as [[k: ...]] and already have a CLASS (MONEY, ORDINAL, ID, ...). For each marked
span you choose ONE value that says how the span must be READ ALOUD in THIS sentence. Decide from the words around the span
(what it refers to, the noun it goes with, how a native speaker would say it), not only from its characters.
If none of the special values clearly applies, choose "default".

# Values per class
"""

SYSTEM_TAIL = """
# Output
JSON only: {"s1": "<value>", "s2": "<value>", ...}, one key per marked span, the value from that span's list."""


def system_text():
    parts = []
    for leaf, vals in ASK.items():
        lines = "\n".join(f"  - {v}: {d}" for v, d in vals.items())
        parts.append(f"{leaf}:\n  - default: read it the usual way for its class (none of the values below clearly applies)\n{lines}")
    return SYSTEM_HEAD + "\n".join(parts) + SYSTEM_TAIL


SYSTEM = system_text()
PROMPT_SHA = hashlib.sha1(SYSTEM.encode()).hexdigest()[:10]


def spans_of(tags, langs):
    out, i, n = [], 0, len(tags)
    while i < n:
        if tags[i] == "PLAIN": i += 1; continue
        j = i + 1
        while j < n and tags[j] == tags[i] and langs[j] == langs[i]: j += 1
        out.append((i, j, tags[i])); i = j
    return out


def user_text(row, asked):
    toks = list(row["tokens"])
    for k, (i, j, _) in enumerate(asked, 1):
        toks[i] = f"[[{k}: " + toks[i]; toks[j - 1] = toks[j - 1] + "]]"
    lines = "\n".join(f"s{k}: {leaf} [[{' '.join(row['tokens'][i:j])}]] -> one of: {', '.join(['default'] + list(ASK[leaf]))}"
                      for k, (i, j, leaf) in enumerate(asked, 1))
    return f"pair: {row['pair']}\nreply: {' '.join(toks)}\n\nmarked spans:\n{lines}\n\nAnswer with the JSON object."


def schema(asked):
    props = {f"s{k}": {"type": "string", "enum": ["default"] + list(ASK[leaf])} for k, (_, _, leaf) in enumerate(asked, 1)}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def call(url, row, asked, timeout=600):
    import requests
    body = {"model": MODEL, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text(row, asked)}],
                "temperature": 0, "seed": 4, "max_tokens": 16 * len(asked) + 32,
                "response_format": {"type": "json_schema", "json_schema": {"name": "attrs", "schema": schema(asked), "strict": True}}}
    last = None
    for k in range(4):
        try:
            r = requests.post(url + "/chat/completions", json=body, timeout=timeout); r.raise_for_status()
            return json.loads(r.json()["choices"][0]["message"]["content"] or "{}"), None
        except Exception as e:  # noqa: BLE001 - a failing item is recorded, the run goes on
            last = repr(e)[:200]; time.sleep(min(30, 2 ** k))
    return None, last


def label(row, url):
    sp = spans_of(row["tags"], row["langs"])
    asked = [s for s in sp if s[2] in ASK]
    got, err = ({}, None) if not asked else call(url, row, asked)
    out = dict(row, attr_prompt=PROMPT_SHA)
    if got is None:
        out.update(spans=[{"i": i, "j": j, "leaf": t, "s": f"{t}.*"} for i, j, t in sp], attr_status="error", attr_error=err); return out
    amap = {(i, j): got.get(f"s{k}", "default") for k, (i, j, _) in enumerate(asked, 1)}
    out["spans"] = [{"i": i, "j": j, "leaf": t, "s": f"{t}.{amap.get((i, j), 'default')}"} for i, j, t in sp]
    out["attr_status"] = "ok" if asked else "none"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1"); ap.add_argument("--shard", default="0/1")
    ap.add_argument("--workers", type=int, default=256); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--splits", default="")
    ap.add_argument("--dry", action="store_true", help="print the prompt of the first askable row and exit")
    a = ap.parse_args()
    si, sn = map(int, a.shard.split("/"))
    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as f:
            for line in f:
                try: done.add(json.loads(line)["id"])
                except Exception: pass  # noqa: BLE001, S110 - a failing item is skipped, the run goes on
    rows = []
    with open(a.rows, encoding="utf-8") as f:
        for n, line in enumerate(f):
            if n % sn != si: continue
            r = json.loads(line)
            if r.get("status", "ok") != "ok" or not r.get("tokens") or any(t is None for t in r.get("tags", [None])): continue
            if a.splits and r.get("split") not in a.splits.split(","): continue
            if r["id"] in done: continue
            rows.append(r)
    from shared.rng import rng_for
    rng_for("tagging_v6_attr", a.rows.rsplit("/", 1)[-1]).shuffle(rows)      # a finished prefix is a random sample of the shard
    if a.limit: rows = rows[:a.limit]
    if a.dry:
        r = next(r for r in rows if any(s[2] in ASK for s in spans_of(r["tags"], r["langs"])))
        asked = [s for s in spans_of(r["tags"], r["langs"]) if s[2] in ASK]
        print(SYSTEM); print("-----"); print(user_text(r, asked)); print(json.dumps(schema(asked))); return
    print(f"attr pass {PROMPT_SHA}: {len(rows)} rows to do, {len(done)} done, shard {a.shard}", flush=True)
    lock, t0, cnt = threading.Lock(), time.time(), {"ok": 0, "none": 0, "error": 0}
    with open(a.out, "a", encoding="utf-8") as f, cf.ThreadPoolExecutor(a.workers) as ex:
        for k, res in enumerate(ex.map(lambda r: label(r, a.url), rows), 1):
            with lock:
                f.write(json.dumps(res, ensure_ascii=False, sort_keys=True) + "\n"); cnt[res["attr_status"]] += 1
                if k % 2000 == 0:
                    f.flush(); print(f"{k}/{len(rows)} {cnt} {k / (time.time() - t0):.1f} rows/s", flush=True)
    print(f"done {cnt} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
