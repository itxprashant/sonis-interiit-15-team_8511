"""frontend.renderer.safe: a reply never raises; each failure moves it down the ladder, and the record names no machine path."""
import pytest

import tagger
from frontend.renderer import safe as S
from frontend.renderer.pipeline import SpanFrontend

REPLY = "Aapka appointment kal 4:30 pm ko hai, fees ₹500."


class Boom:
    def decode(self, *a, **k):
        raise FileNotFoundError("/home/someone/models/x/tagger.pt not found")


class Raising(SpanFrontend):
    """the shipped frontend that fails on every reply, with optional models in place (so ``lite`` is a level)"""
    def __call__(self, raw, pair=None, trace=None):
        raise RuntimeError("CUDA out of memory at /flash/a/b/c")


def test_a_working_frontend_is_used_as_is():
    fe = S.SafeFrontend(SpanFrontend(tagger.load("rules")))
    out = fe(REPLY, "hi-en")
    assert fe.last == {"level": "full", "errors": []} and "500" not in out and out.strip()


def test_a_failing_frontend_falls_to_lite_with_the_same_tagger():
    full = Raising(tagger.load("rules"), reader=object(), sense=object())
    fe = S.SafeFrontend(full)
    out = fe(REPLY, "hi-en")
    assert fe.last["level"] == "lite" and out.strip() and "500" not in out
    assert fe.last["errors"] == ["full: RuntimeError: CUDA out of memory at <path>"]


def test_a_failing_tagger_falls_to_the_rules_tagger():
    fe = S.SafeFrontend(SpanFrontend(Boom()))
    out = fe(REPLY, "hi-en")
    assert fe.last["level"] == "rules" and "500" not in out
    assert all("/home" not in e for e in fe.last["errors"]) and "<path>" in fe.last["errors"][0]


def test_no_frontend_starts_at_the_rules_tagger():
    fe = S.SafeFrontend(None)
    assert fe(REPLY, "ta-en").strip() and fe.last["level"] == "rules"


@pytest.mark.parametrize("bad", ["", "   ", "x" * 5000, None])
def test_an_unusable_reading_is_not_spoken(bad):
    class Odd(SpanFrontend):
        def __call__(self, raw, pair=None, trace=None):
            return bad
    fe = S.SafeFrontend(Odd(tagger.load("rules")))
    assert fe(REPLY, "hi-en").strip() and fe.last["level"] == "rules" and "unusable output" in fe.last["errors"][0]


def test_when_everything_fails_the_reply_itself_is_spoken(monkeypatch):
    import frontend.common.sanitize as san
    monkeypatch.setattr(san, "sanitize", lambda raw: (_ for _ in ()).throw(ValueError("bad")))
    fe = S.SafeFrontend(SpanFrontend(Boom()), rules_tagger=Boom())
    assert fe(REPLY, "hi-en") == REPLY and fe.last["level"] == "raw"
    assert [e.split(":")[0] for e in fe.last["errors"]] == ["full", "rules", "sanitized"]
    assert fe.counts["raw"] == 1 and fe.meta()["levels"] == {"raw": 1}


def test_describe_error_has_no_path_and_is_short():
    d = S.describe_error(OSError("can't open /home/u/x/y.bin or /flash/p/q"))
    assert d.startswith("OSError: ") and "/home" not in d and "/flash" not in d and len(d) <= 160
    assert S.describe_error(KeyError()) == "KeyError"
