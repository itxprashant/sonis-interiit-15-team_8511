"""CPU checks: the bank, fuzzy retrieval, and that the retrieval reader changes only the last turn of a prompt."""
import json
import re

import pytest

from fallback_retrieval.retrieve import BANK_DIR, HEAD, HEAD_WORDS, Retriever, block

BANK = [json.loads(line) for f in sorted(BANK_DIR.glob("bank_*.jsonl")) for line in open(f, encoding="utf-8")]  # noqa: SIM115
GOLDEN = [json.loads(line) for f in sorted(BANK_DIR.glob("golden_*.jsonl")) for line in open(f, encoding="utf-8")]  # noqa: SIM115


def test_bank_is_langgen_answers_only():
    assert {r["pair"] for r in BANK} == {"hi-en", "ta-en"}
    for r in BANK:
        assert r["key"].startswith(("lg.hi|", "lg.ta|")), r["key"]            # never an eval-set question (gold|, held|, pool|)
        assert r["votes"] >= 2 and not re.search(r"\d", r["reading"]), r
        assert r["kind"] in ("form", "word") and r["family"] != "code" and r["source"] == "langgen"


def test_no_bank_row_is_an_eval_fact():
    from fallback_retrieval.build_bank import eval_surfaces
    from fallback_retrieval.quality import surface
    seen = eval_surfaces()
    assert seen and not [r["written"] for r in BANK + GOLDEN if surface(r["written"]) in seen]


def test_quality_review_survives_rebuild():
    from fallback_retrieval.quality import clean, surface
    assert surface(' ( ₹ १२३ ). ') == surface('₹123')
    assert len({surface(s) for s in ('−5', '.5', '5', '5%')}) == 4
    for source in (BANK, GOLDEN):
        kept, exclusions = clean(source, set())
        assert not exclusions and kept == source
    assert not {'hi:CD004', 'ta:C059'} & {r['id'] for r in BANK}
    assert not {'4k', '4 7 in'} & {r['written'] for r in GOLDEN}
    assert any(r['written'] == '90/60mmHg' and r['tag'] == 'MEASURE' for r in GOLDEN)


def test_golden_rows_are_fact_tags_with_readings():
    assert GOLDEN and {r["lang"] for r in GOLDEN} == {"hi", "ta", "en"}
    for r in GOLDEN:
        assert r["source"] == "golden" and r["tag"] in ("MONEY", "MEASURE", "DATETIME", "RANGE", "CARDINAL", "ORDINAL", "FRACTION", "SCORE")
        assert r["reading"] and not re.search(r"\d", r["reading"])


@pytest.fixture(scope="module")
def fuzzy():
    return Retriever.load(None)


def test_sources_and_reading_language():
    lg = Retriever.load(None, sources=("langgen",))
    assert all(r["source"] == "langgen" for rs in lg.index.values() for r in rs)
    both = Retriever.load(None)
    got = both.top("5 days", "hi-en", "MEASURE", k=4, lang="en")
    assert got and all(r["lang"] == "en" and r["source"] == "golden" for r, _ in got)   # English readings: our bank only
    assert not lg.top("5 days", "hi-en", "MEASURE", k=4, lang="en")
    shared = {(r["pair"], r["lang"], r["written"].strip()) for r in GOLDEN} & {(r["pair"], r["lang"], r["written"].strip()) for r in BANK}
    for pair, lang, written in shared:                                               # golden wins a form both banks have
        assert [r["source"] for r in both.index[(pair, lang)] if r["written"].strip() == written] == ["golden"]


def test_fuzzy_finds_the_same_written_form(fuzzy):
    for form in (next(r for r in BANK if r["pair"] == "hi-en" and r["kind"] == "form"), next(r for r in GOLDEN if r["lang"] == "ta")):
        assert fuzzy.top(form["written"], form["pair"], form["tag"], k=3, lang=form["lang"])[0][0]["written"] == form["written"]


def test_word_span_gets_word_rows_only(fuzzy):
    got = fuzzy.top("minutes", "hi-en", "MEASURE", k=4)
    assert got and all(r["kind"] == "word" for r, _ in got)
    assert got[0][0]["written"] == "minutes"
    assert fuzzy.top("5 minutes", "ta-en", "MEASURE", k=6)                 # a digit: every kind


def test_block_closest_last(fuzzy):
    got = fuzzy.top("₹750", "hi-en", "MONEY", k=3)
    text = block(got)
    assert text.startswith(HEAD) and text.splitlines()[-1] == f"{got[0][0]['written']} = {got[0][0]['reading']}"
    assert block(fuzzy.top("minutes", "hi-en", "MEASURE", k=2)).startswith(HEAD_WORDS)
    assert block([]) == ""


def _proposer(retriever):
    """A RetrievalFastProposer without a model: only what the prompt code reads."""
    pytest.importorskip("torch")
    from fallback_retrieval.proposer import RetrievalFastProposer
    p = object.__new__(RetrievalFastProposer)
    p.retriever, p.ret_k, p.shown = retriever, 6, {}
    p.n_shots, p.odd_shots, p.odd_style = 14, 26, "system"
    return p


def _req(text, start, end, pair, tag, lang):
    from frontend.fallback.choices import options
    from frontend.fallback.escalator import _with_options
    r = {"words": text.split(), "start": start, "end": end, "pair": pair, "tag": tag, "lang": lang, "reason": "parse",
         "hint": tag, "lang_hint": lang}
    return _with_options(r, options(r))


def test_only_the_last_turn_changes(fuzzy):
    from frontend.fallback.fast import FastProposer
    p = _proposer(fuzzy)
    for req in (_req("salary mein 5000+HRA alag se milega", 2, 3, "hi-en", "MONEY", "hi"),    # ODD prompt (parts)
                _req("aapko 2 din mein minutes milenge", 4, 5, "hi-en", "MEASURE", "hi")):     # ordinary prompt (no digit)
        base, ours = FastProposer._msgs(p, req), p._msgs(req)
        assert ours[:-1] == base[:-1]                                  # system turn and every example shot: the cached prefix
        assert ours[-1]["role"] == "user" and ours[-1]["content"].endswith(base[-1]["content"])
        assert ours[-1]["content"] != base[-1]["content"]


def test_letters_get_nothing_english_gets_english_rows(fuzzy):
    from frontend.fallback.fast import FastProposer
    p = _proposer(fuzzy)
    for req in (_req("JBL ka speaker", 0, 1, "hi-en", "LETTERS", "hi"), _req("it takes two hours only", 2, 3, "ta-en", "MEASURE", "en")):
        assert p._msgs(req) == FastProposer._msgs(p, req)
    req = _req("you pay 5000+HRA every month", 2, 3, "hi-en", "MONEY", "en")
    assert p._msgs(req) != FastProposer._msgs(p, req) and all(r["lang"] == "en" for r, _ in p.rows_for(req))
