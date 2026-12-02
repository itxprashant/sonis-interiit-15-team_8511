"""Every example shot of the unparsed-span prompt (26 invented spans, ``prompt.SHOTS_ODD``) is cut into parts by code and
is a reading its own grammar allows, in both prompt layouts (plain answer and "kind line first").

Ported from ``eval/experiments/fallback_interp/check_examples.py`` (removed with the rest of that study; its prompt-size
printout needs a tokenizer and went with it)."""
import pytest

from frontend.fallback.choices import Template, options
from frontend.fallback.grammar import ebnf_for
from frontend.fallback.prompt import KINDS, SHOTS_ODD


def request(shot):
    pair, marked, tag, lang, _reading, _kind = shot
    w = marked.replace("<<", " << ").replace(">>", " >> ").split()
    a, b = w.index("<<"), w.index(">>") - 1
    w = [x for x in w if x not in ("<<", ">>")]
    req = {"words": w, "start": a, "end": b, "pair": pair, "tag": tag, "lang": lang, "reason": "parse"}
    got = options(req)
    if isinstance(got, Template):
        req.update(template=got.parts, template_src=got.src)
    elif got:
        req["choices"] = got
    return req, got


def test_there_are_26_shots():
    assert len(SHOTS_ODD) == 26


IDS = [s[1][:40] for s in SHOTS_ODD]


@pytest.mark.parametrize("shot", SHOTS_ODD, ids=IDS)
def test_shot_is_cut_into_parts(shot):
    """Code cuts the span into parts, or (the 16:9 shot) lists whole readings; never "no options" (None, [])."""
    _req, got = request(shot)
    assert isinstance(got, Template) or got, f"no parts or readings: {shot[1]} -> {got}"


@pytest.mark.parametrize("shot", SHOTS_ODD, ids=IDS)
def test_shot_fits_its_grammar(shot):
    xgr = pytest.importorskip("xgrammar", reason="xgrammar not installed")
    req, _ = request(shot)
    for kinds, answer in ((None, shot[4]), (KINDS, shot[5] + "\n" + shot[4])):
        grammar = xgr.Grammar.from_ebnf(ebnf_for(req, kinds))
        assert xgr.testing._is_grammar_accept_string(grammar, answer), (shot[1], answer)
