"""The regression suite's own tests: the cases are valid, the dry taggers behave, the gate arithmetic is right. No torch."""
import json

import pytest

from tagger.tests.regress import build, run

CASES = run.load_cases()
VOCAB = run.load_vocab()
FAKE_GOOD = ("bho_words_not_name", "homograph_lang", "spoken_lang")   # an all-PLAIN reply (every word native) passes their targets by construction; contrasts catch it


def test_cases_validate():
    assert run.validate(CASES, VOCAB) == []


def test_every_family_has_all_kinds_and_enough_rows():
    for f in run.FAMILIES:
        kinds = {k: sum(1 for r in CASES if r["family"] == f and r["kind"] == k) for k in run.KINDS}
        if f in run.CONTRAST_ONLY:
            assert kinds["contrast"] >= (30 if f == "control" else 15), (f, kinds)
        else:
            assert all(kinds[k] >= 5 for k in run.KINDS), (f, kinds)
            assert sum(kinds.values()) >= 25, (f, kinds)


def test_cases_jsonl_is_what_build_writes():
    build.apply_says()
    want = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in build.ROWS)
    assert run.CASES.read_text(encoding="utf-8") == want, "cases.jsonl edited by hand: edit build.py and rerun python -m tagger.tests.regress.build"


def test_vocab_keys_for_augmentation():
    for k in ("count_nouns", "units", "time_cues", "names", "places", "brands"):
        assert VOCAB[k], k


def test_gold_tagger_passes_everything():
    res = run.run_cases(CASES, run.FakeTagger("gold", CASES))
    assert [r["id"] for r in res if not r["tag_pass"]] == []


def test_all_plain_fails_targets():
    res = run.run_cases(CASES, run.FakeTagger("plain", CASES))
    t = run.table(res)
    for f in run.FAMILIES:
        if f in (*run.CONTRAST_ONLY, *FAKE_GOOD): continue
        assert t[(f, "target")]["tag"] <= (30 if f == "bho_and" else 10), f   # bho_and: three rows only forbid a RANGE
        assert t[(f, "heldout")]["tag"] <= (60 if f in FAKE_GOOD else 10), f
    assert t[("homograph_lang", "contrast")]["tag"] == 0                   # every English-reading row fails an all-native tagger
    assert t[("spoken_lang", "contrast")]["tag"] == 0                      # and every English word in spoken_lang
    assert t[("control", "contrast")]["tag"] < 30
    for f in run.CONTRAST_ONLY[:-1]:                                       # a tagger that finds no span loses most guard rows
        assert t[(f, "contrast")]["tag"] < 50, f


def test_check_tags_edges():
    row = {"text": "a 3 1/2 b", "expect": [{"i": 1, "j": 3, "leaf": "FRACTION"}]}
    assert run.check_tags(row, ["HI", "B-FRACTION.hi", "I-FRACTION.hi", "HI"]) == []
    assert run.check_tags(row, ["HI", "B-CARDINAL.hi", "B-FRACTION.hi", "HI"])            # the miss: CARDINAL + FRACTION
    assert run.check_tags(row, ["HI", "B-FRACTION.hi", "B-FRACTION.hi", "HI"])            # two spans, not one
    row = {"text": "5 आ 7", "expect": [{"i": 1, "j": 2, "leaf": "PLAIN"}], "forbid": [{"i": 0, "j": 3, "leaf": "RANGE"}]}
    assert run.check_tags(row, ["B-CARDINAL.hi", "HI", "B-CARDINAL.hi"]) == []
    assert run.check_tags(row, ["B-RANGE.hi", "I-RANGE.hi", "I-RANGE.hi"])


def test_gate_arithmetic():
    def rows(f, kind, passes, n=10):
        return [{"id": f"{f}{kind}{i}", "family": f, "kind": kind, "tag_pass": i < passes, "e2e_pass": None} for i in range(n)]
    base = rows("count_vs_id", "target", 3) + rows("count_vs_id", "contrast", 10)
    ok = rows("count_vs_id", "target", 9) + rows("count_vs_id", "contrast", 10)
    assert run.gate(ok, base)[1]
    low = rows("count_vs_id", "target", 8) + rows("count_vs_id", "contrast", 10)               # < 90
    assert not run.gate(low, base)[1]
    broke = rows("count_vs_id", "target", 10) + rows("count_vs_id", "contrast", 8)            # contrast -20
    assert not run.gate(broke, base)[1]


def test_gate_requirement_is_reachable_and_real():
    assert run.need_gain(0) == 90 and run.need_gain(60) == 90 and run.need_gain(84) == 92 and run.need_gain(89) == 94.5
    assert run.need_gain(90) == 90 and run.need_gain(100) == 90
    assert all(90 <= run.need_gain(b) <= 95 for b in range(101))        # never above 100, always at least 90
    assert all(run.need_gain(b) > b for b in range(90))                 # a baseline below 90 must improve


def test_alternative_leaves_and_forbidden_set():
    row = {"text": "Dolo 650 ki", "expect": [{"i": 0, "j": 1, "leaf": "NAME"}, {"i": 1, "j": 2, "leaf": "CARDINAL|ID"}]}
    assert run.check_tags(row, ["B-NAME.en", "B-ID.hi", "HI"]) == []
    assert run.check_tags(row, ["B-NAME.en", "B-CARDINAL.hi", "HI"]) == []
    for bad in ("B-MONEY.hi", "B-MEASURE.hi", "HI"):
        assert run.check_tags(row, ["B-NAME.en", bad, "HI"])


def test_expect_lang_reads_plain_and_span_labels():
    row = {"text": "mera samsung tab kal", "expect": [], "expect_lang": [{"i": 2, "lang": "en"}]}
    assert run.check_tags(row, ["HI", "EN", "EN", "HI"]) == []
    assert run.check_tags(row, ["HI", "EN", "B-LETTERS.en", "HI"]) == []
    assert run.check_tags(row, ["HI", "EN", "HI", "HI"]) == ["2 lang want en got hi"]
    assert run.check_tags(row, ["HI", "EN", "B-SHORT.hi", "HI"])
    assert run.lang_of("TA") == "ta" and run.lang_of("B-NAME.en") == "en" and run.lang_of("I-FRACTION") is None


def test_rescore_matches_old_results_by_text():
    cases = run.load_cases()
    old = run.run_cases(cases, run.FakeTagger("gold", cases))
    res, missing = run.rescore([dict(x, id="stale-" + x["id"]) for x in old[:50]], cases)
    assert len(res) == 50 and not [r for r in res if not r["tag_pass"]] and len(missing) == len(cases) - 50


def test_frontend_with_gold_tags_runs():
    fe = pytest.importorskip("frontend.renderer.pipeline")
    res = run.run_cases(CASES[:30], run.FakeTagger("gold", CASES), fe.SpanFrontend(run.FakeTagger("gold", CASES)))
    assert all(isinstance(r["output"], str) and r["output"] for r in res)


def test_heldout_words_are_rare_in_training_file():
    """REGRESS_TRAIN=<train_v7.jsonl>: every held-out word occurs in fewer than run.MAX_TRAIN_HITS rows"""
    import os
    path = os.environ.get("REGRESS_TRAIN")
    if not path: pytest.skip("REGRESS_TRAIN not set")
    hits = run.train_hits(path, VOCAB)
    bad = {w: n for ws in hits.values() for w, n in ws.items() if n >= run.MAX_TRAIN_HITS}
    assert not bad, bad
