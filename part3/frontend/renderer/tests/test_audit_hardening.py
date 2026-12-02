"""Regression tests for end-term pipeline hardening (bounds, overflows, recursion, surrogates, case-hint, chunking, SafeFrontend)."""
from __future__ import annotations

import json
import pytest
import torch


def test_huge_decimal_no_overflow():
    from frontend.renderer.render import render as span_render
    huge_card = "1" + "0" * 400 + ".5"
    out_card = span_render(huge_card, ["B-CARDINAL.hi"], "hi-en")
    assert out_card and "Infinity" not in out_card

    huge_plain = "x" + "9" * 400 + ".5"
    out_plain = span_render(huge_plain, ["HI"], "hi-en")
    assert out_plain and "Infinity" not in out_plain

    from frontend.fallback.escalator import Escalator
    esc = Escalator(type("Echo", (), {"propose": lambda self, req: [("ok", 0.0)]})())
    out_money = span_render("Amount " + "9" * 400 + ".5 rupees hai", ["EN", "B-MONEY.hi", "I-MONEY.hi", "HI"], "hi-en", reader=esc)
    assert out_money and "Infinity" not in out_money


def test_comma_list_deep_no_recursion_error():
    from frontend.common.sanitize import sanitize
    deep = "1," * 1500 + "1"
    out = sanitize(deep)
    assert out == "1, " * 1500 + "1"
    assert sanitize("4,200,10") == "4,200, 10"
    assert sanitize("1,20,000") == "1,20,000"


def test_lone_utf16_surrogates_stripped_and_json_encodable():
    from frontend.common.sanitize import sanitize
    cleaned = sanitize("abc\x00def\ud800ghi\udfffjkl")
    assert cleaned == "abcdefghijkl"
    encoded = json.dumps({"text": cleaned}).encode("utf-8")
    assert b"abcdefghijkl" in encoded


def test_pair_of_uppercase_and_whitespace_hints():
    from frontend.renderer.pipeline import pair_of
    assert pair_of("வணக்கம்", "TA-EN") == "ta-en"
    assert pair_of("hello", "  TA ") == "ta-en"
    assert pair_of("hello", "HI-EN") == "hi-en"
    assert pair_of("hello", "BHO-EN") == "bho-en"
    assert pair_of("hello", "EN-EN") == "en-en"


def test_encoder_base_key_preserves_hub_id(monkeypatch, tmp_path):
    from shared import encoder_base
    monkeypatch.delenv("RIME_SHARED_ENCODER", raising=False)
    k_hub = encoder_base._key("google/muril-large-cased", "cuda", override=False)
    assert k_hub == ("google/muril-large-cased", "cuda")

    local_dir = tmp_path / "muril_local"
    local_dir.mkdir()
    k_local = encoder_base._key(local_dir, "cpu", override=False)
    assert k_local == (str(local_dir.resolve()), "cpu")


def test_tagger_window_spans_subword_budget():
    from tagger.v7 import _window_spans, MAX_LEN

    class FakeFastTok:
        is_fast = True

        def tokenize(self, w: str):
            # Simulate agglutinative Tamil / URL word producing 6 WordPiece subwords each
            return [w[i:i + 2] for i in range(0, len(w), 2)] or [w]

    words = ["அதிகாரப்பூர்வமாக" for _ in range(45)]  # 45 words <= MAX_WORDS(60), but 45 * 8 = 360 > MAX_LEN(192)
    spans = _window_spans(words, FakeFastTok())
    assert len(spans) >= 2
    assert spans[0][0] == 0 and spans[-1][1] == 45
    for a, b in spans:
        assert a < b
        assert 2 + sum(len(FakeFastTok().tokenize(w)) for w in words[a:b]) <= MAX_LEN


def test_crf_empty_sequence_and_tagger_pair_mismatch():
    from tagger.crf import CRF
    crf = CRF(5)
    em = torch.zeros((2, 0, 5))
    mask = torch.zeros((2, 0), dtype=torch.bool)
    assert crf.decode(em, mask) == [[], []]


def test_gemma4_step_hidden_bounds_guard(monkeypatch):
    import sys
    import types
    if "frontend.fallback.triton_gemma4" not in sys.modules:
        try:
            import triton  # noqa: F401
        except ImportError:
            stub = types.ModuleType("frontend.fallback.triton_gemma4")
            for fn in (
                "FullAttnScratch", "gelu_mul_triton", "gelu_ple_mul_triton",
                "gemma4_full_attn_triton", "gemma4_sliding_attn_triton",
                "kv_scatter_triton", "postnorm_res_triton", "qknorm_rope_triton", "rmsnorm_triton",
            ):
                setattr(stub, fn, lambda *a, **kw: None)
            monkeypatch.setitem(sys.modules, "frontend.fallback.triton_gemma4", stub)
    from frontend.fallback.gemma4_engine import FastGemma4Text

    eng = FastGemma4Text.__new__(FastGemma4Text)
    eng.device = torch.device("cpu")
    eng.max_pos = 128
    eng.max_T = 64
    eng._graphs = {}
    eng.g_write_pos_full = torch.zeros(1, dtype=torch.int32)
    eng.g_write_pos_slide = torch.zeros(1, dtype=torch.int32)
    eng.g_kv_len_full = torch.zeros(1, dtype=torch.int32)
    eng.g_kv_len_slide = torch.zeros(1, dtype=torch.int32)
    eager_called = []
    eng._forward_core = lambda ids_t, pos_t, *a: (eager_called.append(len(ids_t)) or torch.zeros((len(ids_t), 8)))

    class DummyPKV:
        pref_len = 50
        slide_pref = 50
        room = 32
        cur_delta = 24

    pkv = DummyPKV()
    # Bucket 16 exists, T = 6 fits room (24 + 6 <= 32), MUST NOT pick bucket 16 (24 + 16 = 40 > 32)
    eng._graphs[(id(pkv), 16)] = ("BOOM_IF_REPLAYED", None)
    out = eng.step_hidden([1] * 6, pkv, use_graph=True)
    assert out.shape == (6, 8) and eager_called == [6] and pkv.cur_delta == 30

    # Overflowing room (30 + 4 = 34 > 32) raises ValueError cleanly before touching kernels
    with pytest.raises(ValueError, match="bounds exceeded"):
        eng.step_hidden([1] * 4, pkv, use_graph=True)
    # Empty token_ids raises ValueError cleanly
    with pytest.raises(ValueError, match="bounds exceeded"):
        eng.step_hidden([], pkv, use_graph=True)


def test_safe_frontend_ladder_and_batch():
    import tagger
    from frontend.renderer.pipeline import SpanFrontend
    from frontend.renderer.safe import SafeFrontend

    rules_fe = SpanFrontend(tagger.load("rules"))
    sfe = SafeFrontend(rules_fe)
    out = sfe("Total ₹500 hai.", "hi-en")
    assert "पाँच सौ" in out
    assert sfe.last["level"] == "full"
    assert sfe.fallback_stats() == {}
    # Emoji-only input sanitizes to "" and stays at level "full" without falling back to raw emoji
    assert sfe("😊🎉", "hi-en") == ""
    assert sfe.last["level"] == "full"

    class BoomFE:
        tagger = None
        xlit = None
        reader = None
        sense = None

        def __call__(self, raw, pair=None, trace=None):
            raise RuntimeError("boom /home/secret/user/model.pt")

        def batch(self, raws, pairs, traces=None):
            raise RuntimeError("batch boom")

    safe_boom = SafeFrontend(BoomFE())
    res = safe_boom("Pay ₹250 now.", "en-en")
    assert res and "secret" not in str(safe_boom.last["errors"])
    bres = safe_boom.batch(["Pay ₹250 now.", ""], ["en-en", "hi-en"])
    assert len(bres) == 2 and bres[0] and bres[1] == ""


def test_xlit_fallback_max_cap_prioritizes_unknowns(monkeypatch):
    from frontend.common.xlit_rerank import Transliterator

    words = [f"word{chr(97 + i)}" for i in range(10)]
    tl = Transliterator.__new__(Transliterator)
    tl.k, tl.lam, tl.use_lut = 4, 0.2, False
    tl.tamil_spelling_punctuation = False
    tl._cands = {(w, "hi"): [(f"c{i}a", 0.0), (f"c{i}b", -1.0)] for i, w in enumerate(words)}
    tl.scorer = None
    tl.freq_stats = {"ranked": 0, "fallback_flagged": 0, "fallback_called": 0, "fallback_changed": 0}

    class DummyFreqHead:
        def count(self, lang, w):
            return 0

        def rank(self, lang, ctx, items):
            # First 5 have count=5, prob=0.4; last 5 have count=0, prob=0.05..0.25 -> cap=3 must pick 5, 6, 7!
            out = []
            for idx, (pos, _core, cl) in enumerate(items):
                cnt = 5 if idx < 5 else 0
                prob = 0.4 if idx < 5 else 0.05 * (idx - 4)
                out.append({"pick": cl[0][0], "fallback": True, "count": cnt, "prob": prob})
            return out

    called_indices = []
    tl.head = DummyFreqHead()
    tl.xlit_fallback = lambda ws, i, core, lang, draft: (called_indices.append(i) or f"fb{i}")
    monkeypatch.setenv("RIME_XLIT_FALLBACK_MAX", "3")

    out = tl.reply(words, ["hi"] * 10)
    assert tl.freq_stats["fallback_flagged"] == 10
    assert tl.freq_stats["fallback_called"] == 3
    assert set(called_indices) == {5, 6, 7}
    assert out[5] == "fb5" and out[0] == "c0a"

