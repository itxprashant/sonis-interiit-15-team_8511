"""shared/llm.py (the one chat client) and shared/jsonl.py (the repo's JSONL rule)."""
import json
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from shared import jsonl, llm


def _serve(script):
    """a local server answering with the next (status, body) of ``script``; the request bodies are collected"""
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(self.rfile.read(int(self.headers["Content-Length"])))
            status, body = script[min(len(seen), len(script)) - 1]
            out = json.dumps(body).encode()
            self.send_response(status); self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

        def log_message(self, *a): pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1", seen


OK = (200, {"choices": [{"message": {"content": "hi", "reasoning_content": None}}]})


def test_chat_body_is_greedy_thinking_off_in_a_fixed_key_order():
    body = llm.chat_body("m", [{"role": "user", "content": "x"}], max_tokens=7, seed=4)
    assert list(body) == ["model", "messages", "temperature", "seed", "max_tokens", "chat_template_kwargs"]
    assert body["temperature"] == 0 and body["chat_template_kwargs"] == {"enable_thinking": False}
    fmt = {"type": "json_object"}
    assert list(llm.chat_body("m", [], max_tokens=1, seed=0, response_format=fmt))[-1] == "response_format"


def test_post_chat_retries_then_returns_the_message():
    srv, url, seen = _serve([(500, {}), OK])
    try:
        msg, seconds = llm.post_chat(url, llm.chat_body("m", [], max_tokens=1, seed=0), timeout=5, wait=lambda a: 0)
    finally:
        srv.shutdown()
    assert msg["content"] == "hi" and seconds >= 0 and len(seen) == 2 and seen[0] == seen[1]


def test_post_chat_raises_the_last_error_after_the_attempts():
    srv, url, seen = _serve([(500, {})])
    try:
        with pytest.raises(urllib.error.HTTPError):
            llm.post_chat(url, {}, timeout=5, attempts=3, wait=lambda a: 0)
    finally:
        srv.shutdown()
    assert len(seen) == 3


def test_the_eval_generators_client_sends_the_same_body_as_before():
    from eval.generator.const import MODEL, SEED
    from eval.generator.llm import Client
    msgs, schema = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], {"type": "object"}
    srv, url, seen = _serve([OK])
    try:
        import pathlib
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            c = Client(url, pathlib.Path(d) / "cache.jsonl", workers=1)
            assert c.chat(msgs, max_tokens=9, json_mode=True) == "hi"
            c.chat(msgs, max_tokens=9, schema=schema)
    finally:
        srv.shutdown()
    old = {"model": MODEL, "messages": msgs, "temperature": 0, "seed": SEED, "max_tokens": 9, "chat_template_kwargs": {"enable_thinking": False}}
    assert seen[0] == json.dumps(dict(old, response_format={"type": "json_object"})).encode()
    assert seen[1] == json.dumps(dict(old, response_format={"type": "json_schema", "json_schema": {
        "name": "verdicts", "schema": schema, "strict": True}})).encode()


def test_jsonl_follows_the_repo_rule(tmp_path):
    rows = [{"b": "हिंदी", "a": 1}, {"z": [1, 2], "id": "x"}]
    p = tmp_path / "sub" / "r.jsonl"
    assert jsonl.write(p, iter(rows)) == 2
    old = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    assert p.read_text(encoding="utf-8") == old and "हिंदी" in old
    jsonl.append(p, {"k": 1})
    p.write_text(p.read_text(encoding="utf-8") + "\n   \n", encoding="utf-8")        # blank lines are skipped on reading
    assert jsonl.read(p) == rows + [{"k": 1}]
    jsonl.write(tmp_path / "t.jsonl", [{"d": object}], default=str)
    assert jsonl.dumps({"b": 1, "a": "é"}) == '{"a": "é", "b": 1}'
