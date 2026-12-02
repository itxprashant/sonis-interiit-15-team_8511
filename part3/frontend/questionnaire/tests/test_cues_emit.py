"""WP8 offline: round 13 questions, the learner's thresholds and collision checks, the emitted rule files and data overlay, and a
made-up language ("xx", tests/fixtures/xx_fixture.py: TEST FIXTURE answers written by hand) run end to end: answers -> emitted files
-> the engine loads them -> the planner and the readers behave as the designed positive and negative replies say. No model, no network."""
import collections
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from eval.experiments.questionnaire.langgen import ask
from eval.experiments.questionnaire.langgen import seeds as SD
from eval.experiments.questionnaire.langgen.spec import LANGS
from frontend.questionnaire.tests.fixtures import xx_fixture as X
from frontend.questionnaire.tests.fixtures.xx_words import xl, xw

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("xx_time")
    root, data, learned = X.build_root(tmp, style="time")
    return tmp, root, data, learned


@pytest.fixture(scope="module")
def built_measure(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("xx_measure")
    return (tmp,) + X.build_root(tmp, style="measure", corpus=True)


def probes(root, data, lang="xx", extra=()):
    env = dict(os.environ, RIME_RENDERER_RULES=str(root), RIME_LANG_DATA=str(data), PYTHONPATH=str(REPO), RIME_CODES="native")   # the code-letter probe is the native-codes path (default en since 30 Nov)
    p = subprocess.run([sys.executable, "-m", "eval.experiments.questionnaire.langgen.cue_probes", "--lang", lang, "--json", *extra],
                       env=env, capture_output=True, text=True, cwd=REPO, check=False)
    assert p.stdout.strip(), p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1]), p.returncode


# ------------------------------------------------------------------------------------------------------------ the questions
def test_round_13_questions_counts_and_shapes():
    qs = ask.questions13(LANGS["te"])
    first = [q for q in qs if q["n"] == 1]
    assert len(first) == 229 and len(qs) == 2 * len(first)
    assert collections.Counter(q["fmt"] for q in first) == {"KB": 63, "KL": 6, "LN": 26, "L": 124, "W": 5, "C": 5}
    assert len({q["key"] for q in qs}) == len(qs)
    for q in first:                                           # the same prompt carries 3 samples at T = 0.8
        s = next(x for x in qs if x["key"] == q["key"] + "|s")
        assert s["n"] == 3 and s["temperature"] == 0.8 and s["prompt"] == q["prompt"]
    for q in first:
        if q["fmt"] == "KB":
            assert 1 <= len(q["seeds"]) <= 15 and all(w in q["prompt"] for w in q["seeds"])
            assert '"script"' in q["prompt"] and '"latin"' in q["prompt"]
    assert [q["surface"] for q in first if q["fmt"] == "LN"] == list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert {q["set"] for q in qs} == {"lg13.te"}
    ck = [q["item"] for q in first if q["fmt"] == "C"]
    assert ck == [f"CK{i:03d}" for i in range(5)]                  # no clash with round 12's CB / CD / CM items
    r12 = {q["item"] for q in ask.questions12(LANGS["kn"])}
    assert not r12 & {q["item"] for q in qs}


def test_every_family_lands_in_a_lexicon_the_book_knows():
    from frontend.renderer.engine import engine
    E = engine()
    new = {"range_closed_by"}
    for fam in SD.FAMILIES:
        for name, file, _value in fam.lexicons:
            assert name in new or name in E.lexicons, (fam.key, name)
            assert file in ("planner", "words", "text")
    assert not set(SD.LETTERS) - set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def test_seeds_are_plain_vocabulary():
    for fam in SD.FAMILIES:
        for s in fam.seeds:
            assert not re.search(r"\d", re.sub(r"\(.*?\)", "", s)) or s in SD.DURATION_SENTENCES, (fam.key, s)       # digits only inside a hint


# ------------------------------------------------------------------------------------------------------------ learning
def test_votes_thresholds(built):
    _, _, _, L = built
    rows = lambda name: {r.surface: r for r in L["lexicons"][name]["rows"]}
    addr = rows("cue_address")
    assert xl("address:street") in addr and addr[xl("address:street")].votes == 5            # 5 models
    assert not any(r.startswith("ಪತ") for r in addr)                                           # the digit form (2 votes) is dropped
    assert not any(r.isascii() and r == "address" for r in addr)                              # the Latin word in the script list is dropped
    assert not any(" " in r for r in addr)                                                    # two words in a word family
    assert not any(r.surface == xw("noise:address:street") for r in L["lexicons"]["cue_address"]["rows"])      # one vote
    assert rows("cue_total")[xw("total:extra")].votes == 2                                    # exactly two votes: kept
    assert rows("cue_duration")[xw("dur:verb")].votes == 2
    assert L["report"]["lowvotes"] > 100
    assert ("address", "ಪತ12", "digit", 2) in L["report"]["invalid"]
    assert ("address", "address", "not in the script", 2) in L["report"]["invalid"]


def test_collisions_are_flagged_not_emitted(built):
    _tmp, root, _, L = built
    flagged = {(n, r) for n, r, why, v in L["report"]["collisions"]}
    assert ("cue_product", "balance") in flagged                                             # a row of cue_bank (en)
    assert ("cue_head_count", "ghar") in flagged                                             # a row of cue_address (hi)
    assert ("cue_head_count", "the") in flagged                                              # a function word
    assert ("cue_id", X.FUNC["postposition"][0]) in flagged                                  # one of the language's own function words
    assert L["report"]["redundant"] >= 1                                                     # 'address' is en's cue_address row already
    text = (root / "xx" / "planner.star").read_text(encoding="utf-8")
    assert "'balance'" not in text and "'ghar'" not in text and "'the'" not in text
    ids = {r.surface for r in L["lexicons"]["cue_id"]["rows"]}
    assert X.FUNC["postposition"][0] not in ids
    assert "'address'" not in text.split('lexicon("cue_bank"')[0]


def test_hours_minutes_stems_phrases_and_endings(built):
    _, _, _, L = built
    hour = {r.surface: r for r in L["lexicons"]["duration_hour"]["rows"]}
    assert hour[f"{X.CLOCK} {X.NEREM}"].value == {"lang": "xx"} and hour[X.CLOCK].value == {}        # a phrase row names the language
    assert [r.surface for r in L["lexicons"]["duration_hour"]["stems"]] == [X.CLOCK]                  # forms with endings: one stem
    assert L["terms"]["minute_word"].surface == X.MIN                                                 # 4 : 1
    ends = [r.surface for r in L["lexicons"]["ending_at_cs"]["stems"]]
    assert ends and not any(e.startswith("-") for e in ends)
    assert any(r.surface == "chaave" or r.surface.isascii() for r in L["lexicons"]["glued_ending"]["rows"])


def test_duration_style_is_decided_by_the_readings(built, built_measure):
    assert built[3]["language"]["duration_style"] == "time" and built[3]["language"]["_duration_ratio"] == (38, 40)
    assert built_measure[3]["language"]["duration_style"] == "measure"           # the readings use a separate hours-unit word


def test_function_words_need_models_and_text(built, built_measure):
    rows = lambda L: {r.surface for r in L["lexicons"]["cue_function_extra"]["rows"]}
    no_text, with_text = rows(built[3]), rows(built_measure[3])
    cat = X.FUNC["pronoun"]
    assert cat[0] in no_text and cat[5] in no_text and cat[6] in no_text and cat[7] not in no_text and cat[8] not in no_text   # 3 models without text
    assert cat[6] in with_text and cat[7] not in with_text and cat[8] not in with_text            # 2 models + 20 occurrences; 5 occurrences: out
    cont = {r.surface for r in built[3]["lexicons"]["sentence_continuer"]["rows"]}
    assert cont == {w for c in X.FUNC.values() for w in c[:2]} and not {c[8] for c in X.FUNC.values()} & cont


def test_single_valued_decisions(built):
    _, _, _, L = built
    names = L["language"]["letter_names"]
    assert len(names) == 23 and "Q" not in names and "Z" not in names and "X" not in names       # no majority, 2:2:1, one model
    assert names["J"] == xw("letter:J") and names["A"] == xw("letter:A")                         # 3 : 1 : 1
    assert "x" not in L["language"]["symbols"] and L["language"]["symbols"]["/"] == xw("sym:slash")
    assert L["language"]["reads_codes"] is True and L["language"]["ussd_native"] is False
    titles = {r["short"] for r in L["data_rows"]["name_titles"]}
    assert xw("short:dr", 2) in titles and xw("short:mr", 2) not in titles                         # one model: undecided
    sf = {r["short"]: r for r in L["data_rows"]["short_forms"]}
    assert sf[xl("abbr:please", 2)]["when"] == "always" and sf["ok"]["when"] == "cue_or_num"
    assert xl("abbr:tomorrow", 2) not in sf                                                       # two models: needs three
    assert len(L["data_rows"]["measure_units"]) == 40 and len(L["data_rows"]["currencies"]) == 20


# ------------------------------------------------------------------------------------------------------------ the emitted files
def test_emitted_file_shapes_and_provenance(built):
    _tmp, root, data, _L = built
    assert sorted(p.name for p in (root / "xx").glob("*.star")) == ["codes.star", "language.star", "planner.star", "tables.star", "text.star", "words.star"]
    assert sorted(p.name for p in (data / "xx").glob("*.tsv")) == ["currencies.tsv", "function_words.tsv", "measure_units.tsv", "name_titles.tsv", "short_forms.tsv"]
    for f in ("planner", "words", "text"):                                    # every learned row sits on its own line with its provenance
        lines = (root / "xx" / f"{f}.star").read_text(encoding="utf-8").splitlines()
        rows = [l for l in lines if l.lstrip().startswith(("'", '"'))]
        assert rows and all("# r13:" in l and "votes" in l for l in rows), f
    for t in data.glob("xx/*.tsv"):                                           # every data row is preceded by its comment
        lines = t.read_text(encoding="utf-8").splitlines()
        body = [i for i, l in enumerate(lines) if i > 1 and not l.startswith("#")]
        assert body and all(lines[i - 1].startswith("# r13:") for i in body), t.name
    assert (root / "xx" / "planner.star").read_text(encoding="utf-8").rstrip().endswith('duration_style = "time")')
    assert 'letter_names' in (root / "xx" / "text.star").read_text(encoding="utf-8")
    assert re.search(r'^index|languages\(.*"xx"', (root / "index.star").read_text(encoding="utf-8"), re.MULTILINE)


def test_the_engine_loads_the_emitted_book(built):
    from frontend.renderer.book import build
    from frontend.renderer.engine import Engine
    _tmp, root, _data, _L = built
    E = Engine(build(root))
    assert "xx" in E.languages and E.policy("xx", "duration_style") == "time" and E.policy("xx", "translit") is False
    assert E.policy("xx", "letter_names")["B"] == xw("letter:B") and E.term("xx", "minute_word") == X.MIN
    assert E.table("xx", "day_parts")["12"] == "afternoon"
    assert E.cue("cue_address", xw("address:street"), langs=E.cue_langs("xx-en"))
    assert not E.cue("cue_address", xw("address:street"), langs=E.cue_langs("hi-en"))         # visible only in its own pair
    assert E.phrase("duration_hour", [X.CLOCK.lower(), X.NEREM, "x"], 0, langs={"xx"})[1] == 2


# ------------------------------------------------------------------------------------------------------------ end to end
def test_probes_pass_in_time_style(built):
    _tmp, root, data, _L = built
    res, code = probes(root, data)
    bad = [r for r in res if r["status"] != "pass"]
    assert code == 0 and not bad, bad
    by = collections.defaultdict(set)
    for r in res:
        if r["decision"] != "reader":
            by[r["decision"]].add(r["polarity"])
    assert dict(by) == {d: {"+", "-"} for d in ("D13", "D12", "D7", "D17", "D18", "D16")}        # a positive and a negative per decision
    ids = {r["id"] for r in res}
    assert {"D7-phrase+", "R-code-letter-names+", "R-code-unnamed-letter-", "R-continuer+", "R-continuer-", "R-glued-ending+",
            "R-hours-word-cs+", "R-titles+", "R-units+", "R-currencies+", "R-short-form+", "R-symbols+"} <= ids


def test_probes_pass_in_measure_style_and_the_phrase_branch_is_off(built_measure):
    _tmp, root, data, _L = built_measure
    res, code = probes(root, data)
    assert code == 0, [r for r in res if r["status"] != "pass"]
    assert "D7-phrase+" not in {r["id"] for r in res}                                           # a measure-style language has no clock-style branch


def test_a_probe_without_its_cue_row_is_missing_not_passed(built, tmp_path):
    """take a cue family away: its probes turn into ``missing`` and the run fails (an empty lexicon is a gap, not a pass)"""
    import shutil
    _tmp, root, data, _L = built
    r2 = tmp_path / "rules"
    shutil.copytree(root, r2)
    p = r2 / "xx" / "planner.star"
    p.write_text(re.sub(r'lexicon\("cue_head_count", \[.*?\n\]\)', 'lexicon("cue_head_count", [])', p.read_text(encoding="utf-8"), flags=re.DOTALL), encoding="utf-8")
    res, code = probes(r2, data)
    miss = {r["id"] for r in res if r["status"] == "missing"}
    assert code == 1 and {"D17-head+", "D17-idcue-"} <= miss and not [r for r in res if r["status"] == "FAIL"]


def test_cue_check_gate(built, tmp_path):
    """the fixture lacks rounds 1-10, so the gate must fail on a lexicon that hi and ta fill; it never fails on a round-13 lexicon"""
    import shutil
    _tmp, root, _data, _L = built
    v = tmp_path / "variants"
    shutil.copytree(root, v / "rules_xx")
    p = subprocess.run([sys.executable, "-m", "eval.experiments.questionnaire.langgen.cue_check", "--langs", "hi,ta,xx", "--variants", str(v)],
                       capture_output=True, text=True, cwd=REPO, env=dict(os.environ, PYTHONPATH=str(REPO)), check=False)
    assert p.returncode == 1, p.stdout[-1500:] + p.stderr[-1500:]
    fail = p.stdout.split("FAIL:")[1]
    assert "xx: and_word" in fail and "cue_address" not in fail and "cue_head_count" not in fail
    assert "rules root: hi = hand rule book, ta = hand rule book, xx = generated" in p.stdout
    assert re.search(r"^cue_address\s+9\s+9\s+\d+", p.stdout, re.MULTILINE) or "cue_address" in p.stdout


def test_generated_range_reader_asks_range_closed_by(built, tmp_path):
    """the range reader the emitter writes drops its closing word when the next word is a ``range_closed_by`` row; the book compiles"""
    import shutil

    from eval.experiments.questionnaire.langgen import emit as EM
    from frontend.renderer.book import build
    _tmp, root, _data, _L = built
    r2 = tmp_path / "rules"
    shutil.copytree(root, r2)
    c = collections.Counter({("{LO}", "ಜೆ", "{HI}", "ವರೆ"): 3})
    dec = {"range": {"date": ({}, c), "time": ({}, c), "amount": ({}, c)}}
    lines, _ = EM.readers("xx", dec, {}, {}, False, named_codes=True)
    text = "\n".join(lines)
    assert "next_in('range_closed_by')" in text
    base = (root / "xx" / "language.star").read_text(encoding="utf-8").split('reader("number"')[0]
    (r2 / "xx" / "language.star").write_text(base + text + "\n" + EM.missing_lexicons(r2, "xx", base + text), encoding="utf-8")
    E = build(r2)
    assert "xx" in [l["code"] for l in E["languages"]]
