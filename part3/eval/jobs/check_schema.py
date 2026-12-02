"""Prove that the live vLLM server enforces a JSON schema before any judge call is cached: ask for a greeting under a schema
whose only valid answer is a nonsense string. A server that ignores the schema answers with prose and stops the job.
    python eval/jobs/check_schema.py http://127.0.0.1:PORT/v1 [served model name]"""
import json
import sys
import urllib.request

WANT = {"word": "zqxv-blorf-7"}
SCHEMA = {"type": "object", "properties": {"word": {"type": "string", "enum": [WANT["word"]]}}, "required": ["word"], "additionalProperties": False}
body = {"model": sys.argv[2] if len(sys.argv) > 2 else "google/gemma-4-31B-it", "temperature": 0, "max_tokens": 40,
            "messages": [{"role": "user", "content": "Say hello in one short sentence."}], "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "check", "schema": SCHEMA, "strict": True}}}
req = urllib.request.Request(sys.argv[1].rstrip("/") + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=300) as r: out = json.loads(r.read())["choices"][0]["message"]["content"]
print(f"schema check: {out!r}")
try: ok = json.loads(out) == WANT
except Exception: ok = False  # noqa: BLE001 - the failure is recorded and the run goes on
sys.exit(0 if ok else 1)
