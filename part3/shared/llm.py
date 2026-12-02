"""One OpenAI-compatible chat client (stdlib HTTP, no SDK) for the local vLLM server: the bench's baseline, the LLM judge and the
eval generator all send their requests through here.

    body = chat_body(model, messages, max_tokens=1024, seed=0)      # greedy, thinking off through the chat template
    msg, seconds = post_chat(url, body, timeout=600)                # the answer's ``message`` dict and the successful try's seconds; raises after the last try

The body's key order is part of the contract (the baseline's request must stay byte-identical to the Appendix C one, see
``eval/tests/test_baseline_request.py``).
"""
from __future__ import annotations

import json
import time
import urllib.request
from collections.abc import Callable


def chat_body(model: str, messages: list, *, max_tokens: int, seed: int, response_format: dict | None = None) -> dict:
    """Greedy (temperature 0), thinking off, ``response_format`` only when given."""
    body = {"model": model, "messages": messages, "temperature": 0, "seed": seed, "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False}}
    if response_format is not None: body["response_format"] = response_format
    return body


def post_chat(url: str, body: dict, *, timeout: float, attempts: int = 5,
              wait: Callable[[int], float] = lambda attempt: 5 * (attempt + 1)) -> tuple[dict, float]:
    """POST ``body`` to ``<url>/chat/completions`` and return (``choices[0].message``, the successful try's seconds). Tries
    ``attempts`` times, sleeping ``wait(attempt)`` seconds after a failure; the last exception is re-raised."""
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            t = time.time()
            req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                msg = json.loads(r.read())["choices"][0]["message"]
            return msg, time.time() - t
        except Exception as e:  # noqa: BLE001 - kept and re-raised after the last attempt
            last = e
            time.sleep(wait(attempt))
    raise last
