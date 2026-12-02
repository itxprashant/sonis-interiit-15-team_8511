"""RIME_XLIT=rerank|top1|none: which constructor arguments build_frontend gives the transliterator (stubs, no model loads), what the
bench's xlit stage writes for each mode, and that `run` refuses a file made under another mode."""
import json
import os
import subprocess
import sys
from typing import ClassVar

import pytest

import frontend.common.xlit_rerank as xr
from frontend.renderer import pipeline
from tagger import v7


class StubTagger:
    def __init__(self, *a, **k): pass


class StubXlit:
    calls: ClassVar[list] = []

    def __init__(self, xlit_dir, mlm=None, device=None): StubXlit.calls.append((xlit_dir, mlm))


@pytest.fixture
def stubs(monkeypatch):
    StubXlit.calls = []
    monkeypatch.setattr(xr, "Transliterator", StubXlit)
    monkeypatch.setattr(v7, "V7Tagger", StubTagger)
    monkeypatch.delenv("RIME_XLIT", raising=False)


def build(**kw):
    return pipeline.build_frontend("ckpt.pt", "xdir", mlm="muril", fallback=False, sense=False, **kw)   # sense: test_sense_mlm


@pytest.mark.parametrize("mode, calls", [("rerank", [("xdir", "muril")]), ("top1", [("xdir", None)]), ("none", [])])
def test_mode_reaches_the_constructor(stubs, monkeypatch, mode, calls):
    monkeypatch.setenv("RIME_XLIT", mode)
    fe = build()
    assert StubXlit.calls == calls
    assert (fe.xlit is None) == (mode == "none")
    assert fe.meta()["settings"]["xlit"] == mode


def test_default_is_rerank_and_an_argument_wins(stubs, monkeypatch):
    build()
    assert StubXlit.calls == [("xdir", "muril")]
    StubXlit.calls.clear()
    monkeypatch.setenv("RIME_XLIT", "none")
    build(xlit="top1")
    assert StubXlit.calls == [("xdir", None)]


def test_unknown_mode_is_an_error(stubs):
    with pytest.raises(ValueError):
        build(xlit="best")


def test_bench_none_leaves_words_and_names_roman(monkeypatch):
    from eval.runner import prep
    its = [{"id": "a", "words": ["kal", "Ravi", "aayega"], "pair": "hi-en"}]
    L = {"a": ["HI", "B-NAME.en", "HI"]}
    monkeypatch.setattr(prep, "FAKE", True)
    monkeypatch.setenv("RIME_XLIT", "none")
    assert prep.transliterator() is None
    assert prep.xlit_for(its, L, prep.transliterator()) == {"a": {"words": [None] * 3, "expanded": [None] * 3, "names": {}}}
    monkeypatch.setenv("RIME_XLIT", "top1")
    assert prep.transliterator() is not None            # FAKE keeps its identity transliterator


def test_run_refuses_an_xlit_file_of_another_mode(tmp_path):
    env = dict(os.environ, FAKE="1", N_ITEMS="1", OUT_DIR=str(tmp_path), PYTHONPATH=".", RIME_XLIT="top1")
    for st in ("items", "xlit decode", "run spans decode"):
        p = subprocess.run([sys.executable, "-m", "eval.runner.bench", *st.split()], env=env, capture_output=True, text=True, timeout=300, check=False)
        assert p.returncode == 0, p.stderr
    assert json.loads((tmp_path / "xlit_decode.json").read_text())["mode"] == "top1"
    assert json.loads((tmp_path / "meta_spans@decode.json").read_text())["settings"]["xlit"] == "top1"
    p = subprocess.run([sys.executable, "-m", "eval.runner.bench", "run", "spans", "decode"], env=dict(env, RIME_XLIT="none"),
                       capture_output=True, text=True, timeout=300, check=False)
    assert p.returncode != 0 and "RIME_XLIT=top1" in (p.stderr + p.stdout)
