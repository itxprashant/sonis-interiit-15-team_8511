"""Chat client for the local vLLM server (OpenAI-compatible), stdlib only, plus a fake backend for dry runs.

Every call is cached in OUT/cache.jsonl by a hash of (model, messages, params), so a rerun after a crash or a walltime
kill repeats nothing. Greedy, seed 4; thinking is switched off through the chat template. `schema` asks the server for
constrained decoding against a JSON schema (vLLM structured outputs; the backend is chosen by the server flag).
"""
import concurrent.futures as cf
import hashlib
import json
import re
import threading

from shared.llm import chat_body, post_chat

from .const import MODEL, SEED


class Client:
    def __init__(self, url, cache_path, workers=64, timeout=900):
        self.url, self.workers, self.timeout = url.rstrip("/"), workers, timeout
        self.cache_path, self.lock = cache_path, threading.Lock()
        self.cache = {}
        try:
            with open(cache_path, encoding="utf-8") as handle:
                for line in handle:
                    try: r = json.loads(line); self.cache[r["k"]] = r["v"]
                    except Exception: pass  # noqa: BLE001, S110 - the failure is ignored on purpose
        except FileNotFoundError: pass
        self.calls = 0

    @staticmethod
    def key(messages, max_tokens, json_mode, schema=None):
        parts = [MODEL, messages, max_tokens, json_mode] + ([schema] if schema is not None else [])   # no schema: the old keys stay valid
        return hashlib.sha1(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def chat(self, messages, max_tokens=2048, json_mode=False, schema=None):
        k = self.key(messages, max_tokens, json_mode, schema)
        if k in self.cache: return self.cache[k]
        fmt = {"type": "json_object"} if json_mode else None
        if schema is not None: fmt = {"type": "json_schema", "json_schema": {"name": "verdicts", "schema": schema, "strict": True}}
        body = chat_body(MODEL, messages, max_tokens=max_tokens, seed=SEED, response_format=fmt)
        try:
            msg, _ = post_chat(self.url, body, timeout=self.timeout, wait=lambda attempt: min(30, 2 ** attempt))
        except Exception as e:  # noqa: BLE001 - re-raised with a clearer message
            raise RuntimeError(f"vLLM call failed 5 times: {repr(e)[:300]}")
        out = msg.get("content") or ""
        with self.lock:
            self.cache[k] = out; self.calls += 1
            with open(self.cache_path, "a", encoding="utf-8") as f: f.write(json.dumps({"k": k, "v": out}, ensure_ascii=False) + "\n")
        return out

    def map(self, fn, items):
        """fn(item) -> result, run with `workers` threads; order kept. Exceptions are returned, not raised."""
        def safe(x):
            try: return fn(x)
            except Exception as e: return e  # noqa: BLE001 - any failure maps to the fallback value
        with cf.ThreadPoolExecutor(self.workers) as ex: return list(ex.map(safe, items))


def parse_json(text):
    """first JSON object in the text (tolerates code fences and prose around it)"""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try: return json.loads(text)
    except Exception: pass  # noqa: BLE001, S110 - the failure is ignored on purpose
    start = text.find("{")
    while start >= 0:
        depth = 0
        for i in range(start, len(text)):
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            if depth == 0:
                try: return json.loads(text[start:i + 1])
                except Exception: break  # noqa: BLE001 - a failing item is skipped
        start = text.find("{", start + 1)
    raise ValueError("no JSON object in the reply")


class Fake(Client):
    """Dry-run backend: deterministic stand-in answers with the right shape, so every stage and check can be exercised
    without a GPU. Never use its output as data."""
    def __init__(self, cache_path=None, workers=8):
        self.workers, self.cache, self.calls, self.lock = workers, {}, 0, threading.Lock()

    def chat(self, messages, max_tokens=2048, json_mode=False, schema=None):
        self.calls += 1
        system, user = messages[0]["content"], messages[-1]["content"]
        if system.startswith("You judge spoken readings"):       # eval.scoring.llm_judge: correct when the first accepted reading is in the output
            out = user.split("\noutput to judge:\n", 1)[1].split("\n\n", 1)[0].lower()
            firsts = [json.loads(m.group(0)) if (m := re.match(r'"(?:[^"\\]|\\.)*"', a)) else "\0"
                      for a in re.findall(r"^item_\d+: .*\n  accepted: (.*)$", user, re.MULTILINE)]
            ans = {f"item_{i}": {"said_as": r if r.lower() in out else "", "verdict": "correct" if r.lower() in out else "missing"}
                   for i, r in enumerate(firsts, 1)}
            return json.dumps(dict(ans, reply={"changes": "", "verdict": "same"}), ensure_ascii=False)
        if system.startswith("You write realistic replies"):
            keys = re.findall(r"^- (\{[FXAN]\d+\})", user, re.MULTILINE)
            words = "aapka" if "hi-en" in user else "உங்க"
            return " ".join(f"{words} {k}" for k in keys) + " dhanyavaad."
        if system.startswith("You are the gold annotator"):
            text = [m.group(1) for x in messages if x["role"] == "user" for m in [re.search(r"^reply: (.*)$", x["content"], re.MULTILINE)] if m][-1]
            facts = [{"surface": t.strip(".,"), "cls": "ID", "value": {"chars": re.sub(r"\W", "", t)}, "preferred": "one two",
                          "readings": ["one two", "ek do"], "forbidden": ["twelve"], "note": ""} for t in text.split() if re.search(r"\d", t)]
            return json.dumps({"facts": facts, "others": [], "names": [], "normalised": re.sub(r"\S*\d\S*", "one two", text)}, ensure_ascii=False)
        if system.startswith("You are a careful second annotator"):
            spans = re.findall(r"^\d+\. \"(.*?)\"", user, re.MULTILINE)
            n = [len(re.findall(r"^   - ", block, re.MULTILINE)) for block in re.split(r"^\d+\. ", user, flags=re.MULTILINE)[1:]]
            return json.dumps({"facts": [{"surface": s, "heard": [re.sub(r"\W", "", s)] * k, "verdicts": ["ok"] * k, "missing": []}
                                          for s, k in zip(spans, n)]})
        if system.startswith("You transcribe spoken Indian number readings"):
            n = len(re.findall(r"^\d+\. ", user, re.MULTILINE))
            return json.dumps({"items": [{"n": k + 1, "parts": ["1"]} for k in range(n)]})
        if system.startswith("You review replies written for a hard test set"):
            return json.dumps({"agent": 5, "mixing": 5, "formats": 5, "clarity": 5, "problem": ""})
        if system.startswith("You read one message that an Indian voice agent"):
            return json.dumps({"why": "fake", "choice": 1})
        n = len(re.findall(r"^\d+\*? ", user, re.MULTILINE))            # tagging prompt v3e: one line per token
        return "\n".join(f"{i} PLAIN en" for i in range(1, n + 1))
