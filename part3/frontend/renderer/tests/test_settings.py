"""frontend/settings.py: same env names, defaults and parsing as the scattered reads it replaced."""
import dataclasses

import pytest

from frontend import settings
from frontend.settings import RenderConfig

NAMES = ("RIME_ATTRS", "RIME_PLAIN_SHORT", "RIME_SOURCE_READER", "RIME_BRIDGE", "RIME_FALLBACK", "RIME_XLIT",
         "RIME_XLIT_FALLBACK", "RIME_FB_RETRIEVAL", "RIME_SANITIZE", "VOICE_GUARD", "RIME_CODES", "RIME_SENSE",
         "RIME_E4B_ENGINE", "RIME_E4B_PLE_INT8", "RIME_NAMES")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for n in NAMES:
        monkeypatch.delenv(n, raising=False)


def test_defaults():
    c = RenderConfig.from_env()
    assert c == RenderConfig() and c.attrs and c.plain_short and c.bridge and c.fallback and c.sanitize
    assert not c.source_reader and not c.voice_guard and c.xlit == "rerank" and c.codes == "en" and c.sense == "lora"
    assert c.e4b_engine == "auto" and c.e4b_ple_int8 == "auto" and c.names == "reader"


def test_each_switch(monkeypatch):
    for name, field, off, on in (("RIME_ATTRS", "attrs", "0", "1"), ("RIME_PLAIN_SHORT", "plain_short", "0", "1")):
        monkeypatch.setenv(name, off)
        assert getattr(RenderConfig.from_env(), field) is False
        monkeypatch.setenv(name, on)
        assert getattr(RenderConfig.from_env(), field) is True
    monkeypatch.setenv("RIME_SOURCE_READER", "1")
    monkeypatch.setenv("RIME_SANITIZE", "0")
    monkeypatch.setenv("VOICE_GUARD", "1")
    c = RenderConfig.from_env()
    assert c.source_reader and not c.sanitize and c.voice_guard
    monkeypatch.setenv("RIME_ATTRS", "yes")                    # attrs is on only for "1", as the bench and SpanFrontend read it
    assert RenderConfig.from_env().attrs is False


@pytest.mark.parametrize("value, on", [("0", False), ("off", False), ("OFF", False), ("false", False), ("no", False), ("", False),
                                       (" off ", False), ("1", True), ("on", True), ("yes", True)])
def test_bridge_and_fallback_words(monkeypatch, value, on):
    monkeypatch.setenv("RIME_BRIDGE", value)
    monkeypatch.setenv("RIME_FALLBACK", value)
    c = RenderConfig.from_env()
    assert c.bridge is on and c.fallback is on


def test_bridge_field_matches_the_bridge_own_read(monkeypatch):
    from frontend.bridge import is_enabled
    for v in ("0", "off", "false", "no", "", "1", "on", "x"):
        monkeypatch.setenv("RIME_BRIDGE", v)
        assert RenderConfig.from_env().bridge is is_enabled()
    monkeypatch.delenv("RIME_BRIDGE")
    assert RenderConfig.from_env().bridge is is_enabled()


def test_xlit_placeholder(monkeypatch):
    for mode in ("rerank", "top1", "none", "head", "freq"):
        monkeypatch.setenv("RIME_XLIT", mode)
        assert RenderConfig.from_env().xlit == mode
    monkeypatch.setenv("RIME_XLIT", "bogus")
    with pytest.raises(ValueError, match="RIME_XLIT"):
        RenderConfig.from_env()


def test_xlit_fallback_and_fb_retrieval(monkeypatch):
    assert RenderConfig.from_env().xlit_fallback is False
    assert RenderConfig.from_env().fb_retrieval == "off"
    for raw, want in (("1", True), ("on", True), ("yes", True), ("0", False), ("off", False), ("", False)):
        monkeypatch.setenv("RIME_XLIT_FALLBACK", raw)
        assert RenderConfig.from_env().xlit_fallback is want
    for raw, want in (("fuzzy", "fuzzy"), ("on", "fuzzy"), ("1", "fuzzy"), ("off", "off"), ("0", "off"), ("", "off")):
        monkeypatch.setenv("RIME_FB_RETRIEVAL", raw)
        assert RenderConfig.from_env().fb_retrieval == want
    monkeypatch.setenv("RIME_FB_RETRIEVAL", "semantic")
    with pytest.raises(ValueError, match="RIME_FB_RETRIEVAL"):
        RenderConfig.from_env()


def test_codes(monkeypatch):
    for mode in ("native", "en", " EN "):
        monkeypatch.setenv("RIME_CODES", mode)
        assert RenderConfig.from_env().codes == mode.strip().lower()
    monkeypatch.setenv("RIME_CODES", "ta")
    with pytest.raises(ValueError, match="RIME_CODES"):
        RenderConfig.from_env()


def test_sense(monkeypatch):
    for value, mode in (("lora", "lora"), ("on", "lora"), ("1", "lora"), ("pair", "pair"), (" L2R ", "l2r"), ("0", "off"),
                        ("off", "off"), ("", "off")):
        monkeypatch.setenv("RIME_SENSE", value)
        assert RenderConfig.from_env().sense == mode
    monkeypatch.setenv("RIME_SENSE", "mlm")
    with pytest.raises(ValueError, match="RIME_SENSE"):
        RenderConfig.from_env()


def test_e4b_switches(monkeypatch):
    for mode in ("auto", "fast", "hf", " HF "):
        monkeypatch.setenv("RIME_E4B_ENGINE", mode)
        assert RenderConfig.from_env().e4b_engine == mode.strip().lower()
    monkeypatch.setenv("RIME_E4B_ENGINE", "vllm")
    with pytest.raises(ValueError, match="RIME_E4B_ENGINE"):
        RenderConfig.from_env()
    monkeypatch.delenv("RIME_E4B_ENGINE")
    for raw, want in (("auto", "auto"), ("", "auto"), ("1", "1"), ("on", "1"), ("0", "0"), ("off", "0")):
        monkeypatch.setenv("RIME_E4B_PLE_INT8", raw)
        assert RenderConfig.from_env().e4b_ple_int8 == want
    monkeypatch.setenv("RIME_E4B_PLE_INT8", "int4")
    with pytest.raises(ValueError, match="RIME_E4B_PLE_INT8"):
        RenderConfig.from_env()


def test_names(monkeypatch):
    monkeypatch.setenv("RIME_NAMES", "Table")
    assert RenderConfig.from_env().names == "table"
    monkeypatch.setenv("RIME_NAMES", "llm")
    with pytest.raises(ValueError, match="RIME_NAMES"):
        RenderConfig.from_env()


def test_frozen_and_meta():
    c = RenderConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.attrs = False
    m = c.as_meta()
    assert m == {"attrs": True, "plain_short": True, "source_reader": False, "bridge": True, "fallback": True, "xlit": "rerank",
                 "xlit_fallback": False, "fb_retrieval": "off", "sanitize": True, "voice_guard": False, "codes": "en",
                 "sense": "lora", "e4b_engine": "auto", "e4b_ple_int8": "auto", "shape_repairs": True, "names": "reader"}


def test_shape_repairs_switch_is_recorded(monkeypatch):
    """a run's meta says whether the planner's shape repairs D19-D27 were on (plan.py reads the same variable)"""
    monkeypatch.setenv("RIME_SHAPE_REPAIRS", "0")
    assert settings.current().shape_repairs is False
    monkeypatch.delenv("RIME_SHAPE_REPAIRS")
    assert settings.current().shape_repairs is True


def test_current_follows_the_environment(monkeypatch):
    assert settings.current().attrs is True and settings.current() is settings.current()
    monkeypatch.setenv("RIME_ATTRS", "0")
    assert settings.current().attrs is False
    monkeypatch.delenv("RIME_ATTRS")
    assert settings.current().attrs is True


def test_renderer_reads_go_through_current(monkeypatch):
    from frontend.renderer import plain
    assert plain._plain_short_on() is True
    monkeypatch.setenv("RIME_PLAIN_SHORT", "0")
    assert plain._plain_short_on() is False
    from frontend.renderer.pipeline import SpanFrontend
    assert SpanFrontend(None).attrs is True
    monkeypatch.setenv("RIME_ATTRS", "0")
    assert SpanFrontend(None).attrs is False and SpanFrontend(None, attrs=True).attrs is True
