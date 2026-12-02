"""Offline tests of the holy bench: gold labels, tag helpers, LLM output repair, and a FAKE run of the torch-env stages."""
import json
import os
import subprocess
import sys

import pytest

from eval.runner.data import gold_labels, tag_ok, tag_types
from eval.runner.frontends import FRONTENDS, clean_reply, detokenize, systems
from frontend.common.labels import span_runs


def row(text, tags, langs, facts=(), others=(), names=()):
    return {"text": text, "tags": tags, "langs": langs, "facts": list(facts), "others": list(others), "names": list(names)}


def test_gold_labels_take_the_span_class_over_the_v3e_tag():
    r = row("kal 2-3 lakh aayega Dr. ji", ["PLAIN", "MONEY", "MONEY", "PLAIN", "PLAIN", "PLAIN"], ["hi"] * 6,
            facts=[{"surface": "2-3 lakh", "cls": "RANGE"}], others=[{"surface": "Dr.", "kind": "ABBREVIATION"}])
    assert gold_labels(r) == ["HI", "B-RANGE.hi", "I-RANGE.hi", "HI", "B-ABBREVIATION.hi", "HI"]


def test_adjacent_spans_of_one_class_stay_separate_runs():
    r = row("10 am 2 pm", ["DATETIME"] * 4, ["en"] * 4, facts=[{"surface": "10 am", "cls": "DATETIME"}, {"surface": "2 pm", "cls": "DATETIME"}])
    assert span_runs(gold_labels(r)) == [(0, 2, "DATETIME"), (2, 4, "DATETIME")]


def test_tag_helpers():
    it = {"text": "pay ₹500 now", "words": ["pay", "₹500", "now"]}
    labels = ["EN", "B-MONEY.en", "EN"]
    assert tag_types(it, labels, "₹500") == ["MONEY"] and tag_types(it, labels, "absent") is None
    assert tag_ok("MONEY", ["MONEY"]) and tag_ok("PHONE", ["ID"]) and not tag_ok("MONEY", ["CARDINAL"])
    assert tag_ok("PLAIN", []) is None


def test_llm_output_repair():
    assert detokenize("ĠHereĠisĊà¤¦à¥ĭ") == " Here is\nदो"
    assert detokenize("आपका hello") == "आपका hello"
    assert clean_reply('Here is the rewritten reply following all the rules:\n\n"दो सौ रुपये"') == ("दो सौ रुपये", "")
    assert clean_reply("Here’s the rewritten reply following your rules:  \n\n**\"दो सौ\"**")[0] == "दो सौ"
    assert clean_reply("हाँ, ठीक है") == ("हाँ, ठीक है", "")
    # trailing changelogs (real sarvam-m outputs, shortened)
    assert clean_reply('कल रात को ग्यारह बजे।"\n\nNote: I\'ve maintained the original meaning.') == ("कल रात को ग्यारह बजे।", "Note: I've maintained the original meaning.")
    assert clean_reply("K L K, zero nine.\n\nThis version:\n1. Maintains original meaning")[0] == "K L K, zero nine."
    assert clean_reply("दो लाख।\n\n(Note: The ID \"7464274609\" is read character by character)")[0] == "दो लाख।"
    assert clean_reply("एक।\n\nKey adjustments made:\n1. Numbers converted")[0] == "एक।"
    assert clean_reply("एक।\n\nThe rules have been strictly followed:\n1. Meaning preserved")[0] == "एक।"
    # a multi-line reply and an English reply line are kept
    assert clean_reply("फ्लाइट डिले  \nबोर्डिंग पास थर्टी वन")[0] == "फ्लाइट डिले  \nबोर्डिंग पास थर्टी वन"
    assert clean_reply("Balance two thousand.\nThe amount is due tomorrow.")[1] == ""


def test_registry_levels():
    assert set(systems()) == {"spans@decode", "spans@e2e", "spans_noplan@decode", "spans_noplan@e2e", "rules@e2e", "baseline@e2e",
                              "baseline_clean@e2e"}
    assert "baseline@decode" not in systems() and "rules@decode" not in systems() and FRONTENDS["spans"].uses_tags


def test_rules_system_fake_run(tmp_path):
    """tag rules -> labels_rules.json, xlit e2e rules -> xlit_e2e_rules.json, run rules -> trace_rules@e2e (no model needed)"""
    env = dict(os.environ, FAKE="1", N_ITEMS="1", OUT_DIR=str(tmp_path), PYTHONPATH=".")
    for st in ("items", "tag rules", "xlit e2e rules", "run rules"):
        p = subprocess.run([sys.executable, "-m", "eval.runner.bench", *st.split()], env=env, capture_output=True, text=True, timeout=300, check=False)
        assert p.returncode == 0, (st, p.stderr[-1500:])
    labs = json.loads((tmp_path / "labels_rules.json").read_text(encoding="utf-8"))
    assert labs["model"] == "tagger/rule_tagger.py" and labs["labels"]
    assert not (tmp_path / "labels_tagger.json").exists() and (tmp_path / "xlit_e2e_rules.json").exists()
    with open(tmp_path / "trace_rules@e2e.jsonl", encoding="utf-8") as opened:
        rows = [json.loads(l) for l in opened]
    assert rows and all(r["labels"] == labs["labels"][r["id"]] and "error" not in r for r in rows)


@pytest.mark.parametrize("judge_version", ["v1", "v2"])
def test_fake_run_torch_stages(tmp_path, judge_version):
    env = dict(os.environ, FAKE="1", N_ITEMS="1", OUT_DIR=str(tmp_path), AUDIO="spans@e2e+oracle", PYTHONPATH=".", JUDGE_VERSION=judge_version)
    for st in ("items", "tag", "xlit decode", "xlit e2e", "run spans decode", "run spans e2e", "run baseline e2e", "tts", "asr core", "judge", "score"):
        p = subprocess.run([sys.executable, "-m", "eval.runner.bench", *st.split()], env=env, capture_output=True, text=True, timeout=300, check=False)
        assert p.returncode == 0, (st, p.stderr[-1500:])
    report = (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    assert "spans@decode" in report and "spans@oracle" in report and "| oracle |" in report
    oracle = next(l for l in report.splitlines() if l.startswith("| oracle |")).split("|")
    assert float(oracle[2]) >= 95                                 # the gold text must score near the ceiling: the scorer's sanity check
    assert "## 10. LLM judge" in report and "| oracle | 100.0 | 100.0 | 100.0 |" in report    # the fake judge accepts the gold text
    if judge_version == "v2": assert "Judge v2:" in report and "replies misread" in report
    else: assert "Judge v2:" not in report
    with open(tmp_path / "joined.jsonl", encoding="utf-8") as handle:
        first = json.loads(handle.readline())
    assert {"system", "input", "output", "trace", "spans"} <= set(first)


@pytest.mark.parametrize("bridge", ["1", "0"])
def test_fake_tts_runs_with_the_bridge_on_and_off(tmp_path, bridge):
    """RIME_BRIDGE=1 (the default) and 0 both run the tts stage; tts.json records the setting; on adds each clip's plan."""
    env = dict(os.environ, FAKE="1", N_ITEMS="2", OUT_DIR=str(tmp_path), AUDIO="spans@e2e+oracle", PYTHONPATH=".", TTS_VOICE="omnivoice", RIME_BRIDGE=bridge)
    for st in ("items", "tag", "xlit e2e", "run spans e2e", "tts", "asr core", "score"):
        p = subprocess.run([sys.executable, "-m", "eval.runner.bench", *st.split()], env=env, capture_output=True, text=True, timeout=300, check=False)
        assert p.returncode == 0, (st, p.stderr[-1500:])
    tts = json.loads((tmp_path / "tts.json").read_text(encoding="utf-8"))
    assert tts["bridge"] is (bridge == "1") and tts["clips"]
    planned = [c for c in tts["clips"].values() if "arrangement" in c]
    assert bool(planned) == (bridge == "1") and all(c["arrangement"] in ("S4X42p", "Pj") and c["phrases"] >= 1 for c in planned)
    report = (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    assert f"voice bridge {'on' if bridge == '1' else 'off'}" in report
    other = dict(env, RIME_BRIDGE="0" if bridge == "1" else "1")           # the same OUT_DIR under the other setting is refused
    p = subprocess.run([sys.executable, "-m", "eval.runner.bench", "tts"], env=other, capture_output=True, text=True, timeout=300, check=False)
    assert p.returncode != 0 and "another OUT_DIR" in (p.stderr + p.stdout)


def test_a_judge_copy_of_an_arm_scores_what_the_arm_spoke(tmp_path):
    """An ablation arm speaks a non-default system (spans@decode for the gold arms). judge.sh copies the run into a new folder and
    scores it without AUDIO: the score stage reads the spoken list from tts.json, so the copy keeps that system's heard columns."""
    run, copy = tmp_path / "run", tmp_path / "copy"
    env = dict(os.environ, FAKE="1", N_ITEMS="1", OUT_DIR=str(run), AUDIO="spans@decode", PYTHONPATH=".")
    for st in ("items", "tag", "xlit decode", "run spans decode", "tts", "asr core", "score"):
        p = subprocess.run([sys.executable, "-m", "eval.runner.bench", *st.split()], env=env, capture_output=True, text=True, timeout=300, check=False)
        assert p.returncode == 0, (st, p.stderr[-1500:])
    assert json.loads((run / "tts.json").read_text(encoding="utf-8"))["audio"] == ["spans@decode"]
    copy.mkdir()
    for f in run.iterdir():
        if f.is_file() and (f.suffix == ".json" or f.name.startswith("trace_")): (copy / f.name).write_bytes(f.read_bytes())
    env = {k: v for k, v in env.items() if k != "AUDIO"} | {"OUT_DIR": str(copy)}
    p = subprocess.run([sys.executable, "-m", "eval.runner.bench", "score"], env=env, capture_output=True, text=True, timeout=300, check=False)
    assert p.returncode == 0, p.stderr[-1500:]
    import pandas as pd
    a, b = (pd.read_csv(d / "rows" / "spans.csv") for d in (run, copy))
    heard = [c for c in a.columns if c.startswith("heard_")]
    assert heard and heard == [c for c in b.columns if c.startswith("heard_")]
    assert a[heard].equals(b[heard]) and b[b.system == "spans@decode"][heard].notna().any().all()
