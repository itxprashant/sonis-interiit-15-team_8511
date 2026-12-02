"""The bench's system registry (eval/runner/systems.py): one declaration per system, read by the frontends, config, audio, report
and the results CSV."""
from eval.runner import results_csv
from eval.runner.frontends import FRONTENDS
from eval.runner.systems import BY_NAME, FINAL, PS_BASELINE, default_audio, is_baseline


def test_every_frontend_is_declared_once():
    assert list(FRONTENDS) == list(BY_NAME)
    assert all(FRONTENDS[n].spec is s and FRONTENDS[n].levels() == s.levels() for n, s in BY_NAME.items())


def test_the_declarations_give_the_old_lists():
    assert default_audio() == ["spans@e2e", "baseline@e2e", "oracle"]
    assert (FINAL.name, PS_BASELINE.name) == ("spans", "baseline")
    assert results_csv.SYSTEMS == {"baseline@e2e": "baseline", "spans@e2e": "current", "spans@decode": "control_gold_tags",
                                   "oracle": "control_gold_text"}
    assert BY_NAME["baseline"].levels() == ("e2e",) and BY_NAME["spans"].levels() == ("decode", "e2e")
    assert BY_NAME["rules"].levels() == ("e2e",) and BY_NAME["rules"].tags == "rules" and BY_NAME["rules"].group == "variant"


def test_only_the_baseline_text_skips_the_voice_guard():
    assert is_baseline("baseline@e2e") and not is_baseline("spans@e2e") and not is_baseline("oracle") and not is_baseline("raw")
    assert is_baseline("baseline_clean@e2e") and not is_baseline("rules@e2e")
