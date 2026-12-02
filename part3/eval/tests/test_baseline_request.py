"""The baseline's HTTP request is the PS's Appendix C one: the prompt as the only user message, thinking off, greedy, 1024
tokens. This captures the request a local fake server receives, so a change to the client cannot alter it silently."""
import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from eval.runner import frontends, store
from eval.runner.frontends import Baseline, appendix_c_prompt

REPLY = "आपका balance Rs. 4,500 है"
ANSWER = {"choices": [{"message": {"content": "आपका balance चार हजार पाँच सौ रुपये है", "reasoning_content": None}}]}
GOLDEN_SHA1 = "eef000905dca356074ad03f48ff4427a6d200adf"      # the body the client sent before it moved to shared/llm.py (recorded from the old code)


def _serve(seen):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.path, self.headers.get("Content-Type"), self.rfile.read(int(self.headers["Content-Length"]))))
            out = json.dumps(ANSWER).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

        def log_message(self, *a): pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_baseline_request_is_appendix_c(tmp_path, monkeypatch):
    seen = []
    srv = _serve(seen)
    try:
        for mod in (frontends, store):
            monkeypatch.setattr(mod, "OUT", tmp_path)
        monkeypatch.setattr(frontends, "FAKE", False)
        monkeypatch.setattr(frontends, "LLM_URL", f"http://127.0.0.1:{srv.server_address[1]}/v1")
        monkeypatch.setattr(frontends, "BASELINE_MODEL", "sarvam-m")
        monkeypatch.setattr(frontends, "items", lambda level="e2e": [{"id": "a", "pair": "hi-en", "text": REPLY}])
        Baseline().run("e2e")
    finally:
        srv.shutdown()
    assert len(seen) == 1
    path, ctype, body = seen[0]
    assert (path, ctype) == ("/v1/chat/completions", "application/json")
    expected = json.dumps({"model": "sarvam-m", "messages": [{"role": "user", "content": appendix_c_prompt(REPLY)}], "temperature": 0,
                               "seed": 0, "max_tokens": 1024, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    assert body == expected
    assert hashlib.sha1(body).hexdigest() == GOLDEN_SHA1


def test_output_is_the_completion_unchanged_and_clean_is_the_extra_row(tmp_path, monkeypatch):
    """Appendix C: the voice gets the newly generated text unchanged (here a leading space and a trailing note stay);
    baseline_clean reads the same cached completion with the note cut."""
    from eval.runner.frontends import BaselineClean
    completion = " आपका balance चार हजार पाँच सौ रुपये है\n\nNote: I kept the meaning."
    seen = []
    srv = _serve(seen)
    ANSWER["choices"][0]["message"]["content"], old = completion, ANSWER["choices"][0]["message"]["content"]
    try:
        for mod in (frontends, store):
            monkeypatch.setattr(mod, "OUT", tmp_path)
        monkeypatch.setattr(frontends, "FAKE", False)
        monkeypatch.setattr(frontends, "LLM_URL", f"http://127.0.0.1:{srv.server_address[1]}/v1")
        monkeypatch.setattr(frontends, "BASELINE_MODEL", "sarvam-m")
        monkeypatch.setattr(frontends, "items", lambda level="e2e": [{"id": "a", "pair": "hi-en", "text": REPLY}])
        Baseline().run("e2e")
        BaselineClean().run("e2e")
    finally:
        srv.shutdown(); ANSWER["choices"][0]["message"]["content"] = old
    assert len(seen) == 1                                          # the clean row reuses the cache: one request in all
    exact = json.loads((tmp_path / "trace_baseline@e2e.jsonl").read_text(encoding="utf-8"))
    clean = json.loads((tmp_path / "trace_baseline_clean@e2e.jsonl").read_text(encoding="utf-8"))
    assert exact["output"] == completion and exact["dropped"] == ""
    assert clean["output"] == "आपका balance चार हजार पाँच सौ रुपये है" and clean["dropped"] == "Note: I kept the meaning."
