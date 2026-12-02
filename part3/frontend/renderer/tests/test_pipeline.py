"""frontend/renderer/pipeline.SpanFrontend gives the bench's spans@e2e text: labels + `~attr` suffixes + attr_p into render()."""
from frontend.planner import render
from frontend.renderer.pipeline import SpanFrontend

RAW = "aapka 3rd installment ₹2,500 ka 5 tarikh ko due hai"
LABELS = ["HI", "B-ORDINAL.hi", "HI", "B-MONEY.hi", "HI", "B-DATETIME.hi", "I-DATETIME.hi", "HI", "EN", "HI"]
ATTRS = [None, "obl", None, None, None, None, None, None, None, None]
ATTR_P = [None, 0.9, None, None, None, None, None, None, None, None]


class FakeTagger:
    def __init__(self): self.calls = 0
    def decode(self, words_list, pairs, ids=None):
        self.calls += 1
        return [{"labels": LABELS, "attrs": ATTRS, "attr_p": ATTR_P, "conf": [1.0] * len(LABELS)} for _ in words_list]


def test_same_text_as_bench_path():
    want = render(RAW, [f"{l}~{a}" if a else l for l, a in zip(LABELS, ATTRS)], "hi-en", None, None, attr_p=ATTR_P, v14=False)
    fe = SpanFrontend(FakeTagger(), attrs=True)
    assert fe(RAW, "hi-en") == want and "2,500" not in want


def test_attrs_off_drops_values():
    want = render(RAW, LABELS, "hi-en", None, None, v14=False)
    assert SpanFrontend(FakeTagger(), attrs=False)(RAW, "hi-en") == want


def test_batch_one_tagger_call_and_empty_rows():
    tg = FakeTagger()
    out = SpanFrontend(tg, attrs=True).batch([RAW, "  ", RAW], ["hi-en", "hi-en", None])
    assert tg.calls == 1 and out[1] == "" and out[0] == out[2]


# ---------------------------------------------------------------------------------------------- the fallback seam
class BadSpanTagger:
    """one MONEY span no rule can parse ("2x3y"): the only span the fallback may be sent"""
    def decode(self, words_list, pairs, ids=None):
        return [{"labels": ["HI", "B-MONEY.hi", "HI"]} for _ in words_list]


def test_reader_gets_only_the_span_no_rule_parses():
    from frontend.fallback import build_reader
    reader = build_reader(fake=True)
    fe = SpanFrontend(FakeTagger(), attrs=True, reader=reader)
    assert fe(RAW, "hi-en") == SpanFrontend(FakeTagger(), attrs=True)(RAW, "hi-en")      # everything parses: nothing sent
    assert fe.fallback_stats()["spans_sent"] == 0
    bad = SpanFrontend(BadSpanTagger(), attrs=True, reader=reader)
    trace = {}
    out = bad("bhai 2x3y kal", "hi-en", trace=trace)
    rec = next(r for r in trace["rendered"] if r["leaf"] == "MONEY")
    assert rec["link"] == "llm" and rec["llm_reason"] == "parse" and rec["llm_reading"] in out and rec["llm_ms"] >= 0
    stats = bad.fallback_stats()
    assert stats["spans_sent"] == 1 and stats["spans_read"] == 1 and stats["reader"] == "fake" and stats["ms_per_span"] >= 0
    assert SpanFrontend(BadSpanTagger(), attrs=True).fallback_stats() == {}


def test_fallback_on_without_a_model_folder_fails_clearly(monkeypatch):
    import pytest

    from frontend.renderer.pipeline import build_frontend
    monkeypatch.delenv("FB_LLM", raising=False)
    monkeypatch.delenv("RIME_FALLBACK", raising=False)
    monkeypatch.setenv("RIME_SENSE", "0")                          # the sense folder fails first otherwise (its test: test_sense_pair)
    with pytest.raises(ValueError, match="FB_LLM"):
        build_frontend("ckpt.pt", None)
    monkeypatch.setenv("RIME_FALLBACK", "off")                     # off: reaches the tagger load (which fails on the fake path)
    with pytest.raises(Exception) as e:
        build_frontend("/nonexistent/ckpt.pt", None)
    assert "FB_LLM" not in str(e.value)


# ------------------------------------------------------------------------------------------------ the stored adapters
class UpperTranslit:
    """a stand-in Transliterator: converts every word it is asked to, names are upper-cased"""
    def reply(self, words, need): return [w.upper() if n else None for w, n in zip(words, need)]
    def name(self, text, lang): return text.upper()


def test_stored_adapters_give_the_live_text():
    from frontend.renderer.pipeline import LiveXlit, StoredTags, StoredXlit
    from frontend.renderer.render import render as plain_render
    words, pair = RAW.split(), "hi-en"
    want = SpanFrontend(FakeTagger(), translit=UpperTranslit(), attrs=True)(RAW, pair)
    x = LiveXlit(UpperTranslit()).for_reply(words, LABELS, pair)
    assert set(x) == {"words", "expanded", "names"} and x["words"][0] == "AAPKA"
    stored = SpanFrontend(StoredTags({"r1": LABELS}, {"r1": ATTRS}, {"r1": ATTR_P}), xlit=StoredXlit({"r1": x}), attrs=True)
    assert stored.render_item("r1", RAW, pair) == want
    assert stored.render_item("r1", RAW, pair, trace={}) == want
    noplan = SpanFrontend(StoredTags({"r1": LABELS}, {"r1": ATTRS}, {"r1": ATTR_P}), xlit=StoredXlit({"r1": x}), attrs=True,
                          render=plain_render)
    assert noplan.render_item("r1", RAW, pair) == SpanFrontend(FakeTagger(), translit=UpperTranslit(), attrs=True, render=plain_render)(RAW, pair)


def test_xlit_for_batch_is_for_reply_per_reply():
    from frontend.renderer.pipeline import LiveXlit, StoredXlit
    words, other = RAW.split(), ["Kal", "Ravi", "aayega"]
    live = LiveXlit(UpperTranslit())
    got = live.for_batch([words, other], [LABELS, ["HI", "B-NAME.hi", "HI"]], ["hi-en", "hi-en"], ["a", "b"])
    assert got == [live.for_reply(words, LABELS, "hi-en"), live.for_reply(other, ["HI", "B-NAME.hi", "HI"], "hi-en")]
    assert StoredXlit({"a": got[0], "b": got[1]}).for_batch([[], []], [[], []], ["hi-en", "hi-en"], ["b", "a"]) == got[::-1]


def test_call_is_a_batch_of_one_with_its_trace():
    fe = SpanFrontend(FakeTagger(), translit=UpperTranslit(), attrs=True)
    one, many = {}, [{}, None, {}]
    want = fe(RAW, "hi-en", trace=one)
    assert fe.batch([RAW, "  ", RAW], ["hi-en", None, "hi-en"], many) == [want, "", want]
    assert many[0] == many[2] == one and one.get("rendered")
    assert fe("   ", "hi-en", trace=(empty := {})) == "" and empty == {}


def test_stored_gold_labels_at_decode_are_14_class():
    from frontend.renderer.pipeline import StoredTags
    t = StoredTags({"a": ["HI", "HI"]}, v14=True).decode([["x", "y"]], ["hi-en"], ["a"])[0]
    assert t["labels"] == ["HI", "HI"] and t["v14"] is True and t["attrs"] is None


class EchoTagger:
    """labels from the words it is given: shows which text the tagger saw"""
    def __init__(self): self.seen = []
    def decode(self, words_list, pairs, ids=None):
        self.seen += [" ".join(w) for w in words_list]
        return [{"labels": ["HI"] * len(w), "attrs": [None] * len(w), "attr_p": [None] * len(w), "conf": [1.0] * len(w)} for w in words_list]


def test_sanitizer_on_by_default():
    tg = EchoTagger()
    SpanFrontend(tg, attrs=False)("Aapka bill **₹२,५००** hai 😊", "hi-en")
    assert tg.seen == ["Aapka bill ₹2,500 hai"]


def test_sanitizer_off_for_the_ablation(monkeypatch):
    tg = EchoTagger()
    SpanFrontend(tg, attrs=False, sanitize=False)("Aapka bill **₹२,५००** hai", "hi-en")
    monkeypatch.setenv("RIME_SANITIZE", "0")
    SpanFrontend(tg, attrs=False).batch(["Aapka bill **₹२,५००** hai"], ["hi-en"])
    assert tg.seen == ["Aapka bill **₹२,५००** hai"] * 2
