"""`ours` in FAKE mode (no models) on four replies: the JSON has the documented shape."""
import json

from eval.experiments.latency import measure


def test_ours_fake_writes_the_documented_json(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE", "1")
    out = measure.ours(tmp_path, per_pair=2, warmup=1)
    got = json.loads((tmp_path / "latency_ours.json").read_text(encoding="utf-8"))
    assert got["mode"] == "ours" and got["n"] == 4 and got["fake"] is True
    assert got["same_as_scored"] is None                                  # no --run
    assert {r["pair"] for r in got["rows"]} == {"hi-en", "ta-en"}
    for r in got["rows"]:
        assert r["output"] and r["total_ms"] > 0
        for k in ("sanitize_ms", "tag_ms", "xlit_ms", "render_ms", "fallback_ms", "other_ms", "fallback_spans"):
            assert k in r
    s = got["summary"]["all"]["total_ms"]
    assert set(s) == {"mean", "median", "p90", "min", "max"}
    assert {"settings", "fallback"} <= set(got["meta"]) and "ms_per_span" in got["fallback"]
    assert out["n"] == 4


def test_sample_is_fixed_and_split_test():
    a, b = measure.sample(3, 2), measure.sample(3, 2)
    assert a == b and len(a[1]) == 6 and len(a[0]) == 4
    assert not {r["id"] for r in a[0]} & {r["id"] for r in a[1]}


def test_sarvam_request_is_the_bench_body_plus_stream():
    from eval.runner.config import BASELINE_MODEL
    from shared.llm import chat_body
    body = measure.request_body("p")
    base = chat_body(BASELINE_MODEL, [{"role": "user", "content": "p"}], max_tokens=1024, seed=0)
    assert {k: v for k, v in body.items() if k not in ("stream", "stream_options")} == base and body["stream"] is True
