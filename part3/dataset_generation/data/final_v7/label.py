"""v7 labelling client (final tagger run): an open model (Gemma 4 31B or Qwen3.8-27B on a local vLLM) labels rows in two passes.

  python dataset_generation/data/final_v7/label.py --rows rows.jsonl --out labels.jsonl --url http://127.0.0.1:8000/v1 \
         --model google/gemma-4-31B-it [--shard 0/4] [--workers 256] [--limit N] [--passes tag+value] [--prompt v7a|v7b|v7c] [--dry]

--prompt: v7a (default; old runs reproduce), v7b (prompt_v7b.py: endterm fixes, NAME = any proper noun) or v7c (prompt_v7c.py: v7b + C2 product / Unicode math / homograph conventions). It swaps the tag-pass system
text and the label_prompt sha1 recorded in every row; the value pass and the parser are the same.

Pass 1 (tag): prompt v7a (`prompt.py`): one line per token `<index> <TAG> <lang>`, TAG = PLAIN | B-<CLASS> | I-<CLASS>. temperature 0,
seed 4; a span the model gave two langs is made one lang by code (`resolve_langs`, CONVENTIONS C3; counted in `lang_fixed`); a reply
that does not parse is asked once more (temperature 0.3, seed 5); still short -> status `short`, no spans.
Pass 2 (value): every span whose leaf has a subhead (shared.tags_v7.SUBHEADS) and more than one legal value for its surface
(`allowed`) is asked in ONE request per row, JSON constrained to the legal values per span (xgrammar), definitions = tags_v7.DEFINE.
`--passes value` skips pass 1 and reads tags / langs / spans from the input rows (relabel values of an existing gold).

Output row = input row + {tags (v16 leaf / PLAIN), langs, spans [{i, j, leaf, s}], status ok|short|bad|error, value_status
ok|none|error, label_model, label_prompt (sha1[:10] of both system texts)}. An input row that already has tags / langs / spans keeps
them under `old_tags`, `old_langs`, `old_spans`. Rows whose id is already in --out are skipped (resumable). Stdlib only.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from dataset_generation.data.final_v7 import prompt as P
from dataset_generation.data.final_v7 import prompt_v7b, prompt_v7c, prompt_v7d
from shared import tags_v7 as T

VALUE_HEAD = """# Role
You help an Indian text-to-speech system read agent replies written in Hindi-English (hi-en) or Tamil-English (ta-en).
Some spans in the reply are already marked as [[k: ...]] and already have a CLASS (ORDINAL, SCORE, ID, EMAIL, MEASURE). For each
marked span choose ONE value that says how the span must be READ ALOUD in THIS sentence. Decide from the words around the span
(what it refers to, the noun it goes with, how a native speaker would say it), not only from its characters.
Each span lists the values allowed for it. If none of the special values clearly applies, choose "default".

# Values per class
"""
VALUE_TAIL = """
# Output
JSON only: {"s1": "<value>", "s2": "<value>", ...}, one key per marked span, the value from that span's list."""


def value_system():
    parts = []
    for leaf, (name, vals) in T.SUBHEADS.items():
        lines = "\n".join(f"  - {v}: {T.DEFINE[leaf][v]}" for v in vals)
        parts.append(f"{leaf} ({name}):\n{lines}")
    return VALUE_HEAD + "\n".join(parts) + VALUE_TAIL


VALUE_SYSTEM = value_system()
PROMPTS = {"v7a": P, "v7b": prompt_v7b, "v7c": prompt_v7c, "v7d": prompt_v7d}


def prompt_sha(mod):
    return hashlib.sha1((mod.SYSTEM + "\n----\n" + VALUE_SYSTEM).encode()).hexdigest()[:10]


PROMPT_SHA = prompt_sha(P)


def use_prompt(name):
    """swap the tag-pass system prompt (v7a default, so old runs reproduce) and the sha every output row records"""
    global P, PROMPT_SHA
    P = PROMPTS[name]; PROMPT_SHA = prompt_sha(P)


def post(url, body, timeout=900):
    last = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.loads(r.read())["choices"][0]["message"]["content"] or ""
            return re.sub(r"^\s*<think>.*?</think>\s*", "", out, flags=re.DOTALL)
        except Exception as e:  # noqa: BLE001 - a failing item is recorded, the run goes on
            last = repr(e)[:300]; time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"vLLM call failed 5 times: {last}")


def body(model, messages, max_tokens, temperature=0.0, seed=4, **kw):
    return dict(model=model, messages=messages, temperature=temperature, top_p=0.95 if temperature else 1.0, seed=seed,
                max_tokens=max_tokens, chat_template_kwargs={"enable_thinking": False}, **kw)


# ------------------------------------------------------------------------------------------------------------------ pass 1
NATIVE_SCRIPT = re.compile(r"[\u0900-\u097F\u0B80-\u0BFF]")


def resolve_langs(row, spans, langs):
    """a span whose tokens the model gave two langs (P.parse status `bad`), made one lang by code: native when any token of the span
    is in native script (CONVENTIONS C3: `08:55PM baje` is native as a whole), else the majority, a tie native. -> (langs, fixed)"""
    langs, nat, fixed = list(langs), T.native_of(row["pair"]), 0
    for i, j, _c in spans:
        seen = [langs[k] for k in range(i, j)]
        if len(set(seen)) < 2: continue
        native = any(NATIVE_SCRIPT.search(w) for w in row["tokens"][i:j]) or seen.count(nat) * 2 >= len(seen)
        for k in range(i, j): langs[k] = nat if native else "en"
        fixed += 1
    return langs, fixed


def tag_pass(row, url, model):
    """-> (tags, langs, spans [(i, j, leaf)], status, raw, lang_fixed)"""
    n = len(row["tokens"])
    msgs = P.build_messages({"pair": row["pair"], "tokens": row["tokens"]})
    raw, res, fixed = "", ([], [None] * n, [None] * n, "short"), 0
    for temp, seed in ((0.0, 4), (0.3, 5)):
        raw = post(url, body(model, msgs, 14 * n + 64, temp, seed))
        res = P.parse(raw, n)
        if res[3] == "bad":                                         # only a mixed-lang span makes `bad`
            langs, fixed = resolve_langs(row, res[0], res[2]); res = (res[0], res[1], langs, "ok")
        if res[3] == "ok": break
    spans, cls, langs, status = res
    return cls, langs, spans, status, raw, fixed


# ------------------------------------------------------------------------------------------------------------------ pass 2
def askable(row, spans):
    """[(k, i, j, leaf, legal values)] of the spans whose value is not forced"""
    out = []
    for i, j, leaf in spans:
        legal = T.allowed(leaf, row["tokens"][i:j], row["langs"][i])
        if len(legal) > 1: out.append((i, j, leaf, legal))
    return out


def value_user(row, asked):
    toks = list(row["tokens"])
    for k, (i, j, _l, _v) in enumerate(asked, 1):
        toks[i] = f"[[{k}: " + toks[i]; toks[j - 1] = toks[j - 1] + "]]"
    lines = "\n".join(f"s{k}: {leaf} [[{' '.join(row['tokens'][i:j])}]] -> one of: {', '.join(legal)}"
                      for k, (i, j, leaf, legal) in enumerate(asked, 1))
    return f"pair: {row['pair']}\nreply: {' '.join(toks)}\n\nmarked spans:\n{lines}\n\nAnswer with the JSON object."


def value_schema(asked):
    props = {f"s{k}": {"type": "string", "enum": legal} for k, (_i, _j, _l, legal) in enumerate(asked, 1)}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def value_pass(row, spans, url, model):
    """-> ({(i, j): value}, status ok | none | error)"""
    asked = askable(row, spans)
    if not asked: return {}, "none"
    msgs = [{"role": "system", "content": VALUE_SYSTEM}, {"role": "user", "content": value_user(row, asked)}]
    try:
        raw = post(url, body(model, msgs, 16 * len(asked) + 32, response_format={
            "type": "json_schema", "json_schema": {"name": "values", "schema": value_schema(asked), "strict": True}}))
        got = json.loads(raw or "{}")
    except Exception:  # noqa: BLE001 - a failing item is recorded, the run goes on
        return {}, "error"
    out = {}
    for k, (i, j, _leaf, legal) in enumerate(asked, 1):
        v = got.get(f"s{k}")
        out[(i, j)] = v if v in legal else "*"
    return out, "ok"


# ------------------------------------------------------------------------------------------------------------------ a row
def label_row(row, url, model, passes):
    out = dict(row, label_model=model, label_prompt=PROMPT_SHA)
    if "tag" in passes:
        for k in ("tags", "langs", "spans"):
            if k in row: out[f"old_{k}"] = row[k]
        try:
            tags, langs, spans, status, raw, fixed = tag_pass(row, url, model)
        except Exception as e:  # noqa: BLE001 - a failing item is recorded, the run goes on
            out.update(status="error", error=repr(e)[:300], tags=None, langs=None, spans=None); return out
        out.update(tags=tags, langs=langs, status=status, lang_fixed=fixed)
        if status != "ok":
            out.update(spans=None, raw=raw); return out
    else:
        spans = [(s["i"], s["j"], s["leaf"]) for s in row["spans"]]
        out["status"] = row.get("status", "ok")
    vals, vstat = value_pass(out, spans, url, model) if "value" in passes else ({}, "none")
    out["value_status"] = vstat
    def s_of(i, j, leaf):
        if leaf not in T.SUBHEADS: return f"{leaf}.default"
        legal = T.allowed(leaf, out["tokens"][i:j], out["langs"][i])
        if len(legal) == 1: return f"{leaf}.default"
        return f"{leaf}.{vals.get((i, j), '*')}"
    out["spans"] = [{"i": i, "j": j, "leaf": leaf, "s": s_of(i, j, leaf)} for i, j, leaf in spans]
    T.check_row(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1"); ap.add_argument("--model", default="google/gemma-4-31B-it")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--workers", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--passes", default="tag+value")
    ap.add_argument("--prompt", default="v7a", choices=sorted(PROMPTS), help="tag-pass prompt (v7b: endterm fixes, NAME = any proper noun; v7c: + product / Unicode math / homograph conventions, C2)")
    ap.add_argument("--dry", action="store_true", help="print both prompts for the first row and exit")
    a = ap.parse_args()
    use_prompt(a.prompt)
    passes = set(a.passes.split("+"))
    si, sn = map(int, a.shard.split("/"))
    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as _fh1:
            for line in _fh1:
                try: done.add(json.loads(line)["id"])
                except Exception: pass  # noqa: BLE001, S110 - a failing item is skipped, the run goes on
    rows = []
    with open(a.rows, encoding="utf-8") as _fh:
        for n, line in enumerate(_fh):
            if n % sn != si: continue
            r = json.loads(line)
            if not r.get("tokens") or r["id"] in done: continue
            if "claude_synth" in str(r["id"]) or "claude_synth" in str(r.get("source", "")): continue      # PS §9
            rows.append(r)
    if a.limit: rows = rows[:a.limit]
    if a.dry:
        r = rows[0]
        print(P.SYSTEM); print("-----"); print(P.user_text({"pair": r["pair"], "tokens": r["tokens"]})); print("-----")
        print(VALUE_SYSTEM); return
    print(f"v7 label {a.prompt} {PROMPT_SHA} {a.model} passes={sorted(passes)}: {len(rows)} rows to do, {len(done)} done, shard {a.shard}", flush=True)
    lock, t0, cnt = threading.Lock(), time.time(), {}
    with open(a.out, "a", encoding="utf-8") as f, cf.ThreadPoolExecutor(a.workers) as ex:
        def safe(r):
            try: return label_row(r, a.url, a.model, passes)
            except Exception as e: return dict(r, status="error", error=repr(e)[:300], label_model=a.model, label_prompt=PROMPT_SHA)  # noqa: BLE001 - a failing item is recorded, the run goes on
        futs = [ex.submit(safe, r) for r in rows]
        for k, fut in enumerate(cf.as_completed(futs), 1):          # write each row when done: a walltime kill loses only rows in flight
            res = fut.result()
            with lock:
                f.write(json.dumps(res, ensure_ascii=False, sort_keys=True) + "\n")
                key = f"{res.get('status')}/{res.get('value_status', '-')}"; cnt[key] = cnt.get(key, 0) + 1
                if k % 100 == 0: f.flush()
                if k % 2000 == 0: print(f"{k}/{len(rows)} {cnt} {k / (time.time() - t0):.1f} rows/s", flush=True)
    print(f"done {cnt} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
