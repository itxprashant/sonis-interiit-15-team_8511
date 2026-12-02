"""Per-language routing (Hindi option C, Tamil P6 or option C) with fake engines: no model is loaded."""
import csv
from pathlib import Path

import numpy as np
import pytest

import pronunciation.p6_tamil as P
import pronunciation.score as S
from pronunciation.tests.check_p6_tamil_cached import DEFAULT_DIR, run as cached_run


class Fake:
    def __init__(self, tag, value):
        self.tag, self.value, self.prepared = tag, value, None

    def prepare(self, paths, log=print):
        self.prepared = list(paths)

    def logp(self, path):
        return path

    def score(self, path, text, how="worst1", explain=False):
        return self.value, 3, []

    def decide(self, lp, tt, tc):
        return 1.0


@pytest.fixture
def fakes(monkeypatch):
    made = {}

    def get(self, lang):
        key = (lang, self.tamil_method if lang == "Tamil" else self.hindi_model)
        if key not in made:
            made[key] = Fake(key, 0.9 if lang == "Hindi" else {"p6": 0.2, "optionc": 0.7}[self.tamil_method])
        return made[key], f"{lang}_{key[1]}"

    monkeypatch.setattr(S.Engines, "get", get)
    return made


def run(tmp_path, extra=()):
    man = tmp_path / "m.csv"
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "audio_path", "language", "text", "target_word", "contrast"])
        w.writerow(["h", "h.wav", "Hindi", "मुझे एक फल दो", "फल", "पल"])
        w.writerow(["t", "t.wav", "Tamil", "அவன் பள்ளிக்கு போனான்", "பள்ளி", "பல்லி"])
    out = tmp_path / "s.csv"
    S.main(["--input_manifest", str(man), "--output_scores", str(out), "--details", str(tmp_path / "d.csv"), *extra])
    sc = {r["clip_id"]: r for r in csv.DictReader(open(out, encoding="utf-8"))}
    det = {r["clip_id"]: r for r in csv.DictReader(open(tmp_path / "d.csv", encoding="utf-8"))}
    return sc, det


def test_default_routes_hindi_optionc_tamil_p6(tmp_path, fakes):
    sc, det = run(tmp_path)
    assert float(sc["h"]["score"]) == pytest.approx(0.9) and float(sc["t"]["score"]) == pytest.approx(0.2)
    assert det["h"]["route"] == "hindi:optionc" and det["h"]["engine"] == "Hindi_ic"
    assert det["t"]["route"] == "tamil:p6" and det["t"]["engine"] == "Tamil_p6"
    assert [Path(p).name for p in fakes[("Tamil", "p6")].prepared] == ["t.wav"]   # Tamil models see Tamil clips only
    assert sc["t"]["predicted_word"] == "பள்ளி"                                     # word rule unchanged


def test_tamil_method_optionc_restores_old_tamil(tmp_path, fakes):
    sc, det = run(tmp_path, ["--tamil_method", "optionc"])
    assert float(sc["t"]["score"]) == pytest.approx(0.7) and det["t"]["route"] == "tamil:optionc"
    assert float(sc["h"]["score"]) == pytest.approx(0.9) and det["h"]["route"] == "hindi:optionc"


def test_hindi_never_loads_tamil_p6(tmp_path, monkeypatch):
    """A Hindi-only run must not construct the P6 engine (three Tamil models)."""
    monkeypatch.setattr(P, "TamilP6Engine", lambda *a, **k: pytest.fail("P6 engine built for a Hindi-only run"))
    monkeypatch.setattr(S.Engines, "get", lambda self, lang: (Fake("h", 0.5), "Hindi_ic"))
    man = tmp_path / "m.csv"
    man.write_text("clip_id,audio_path,language,text\nc1,a.wav,Hindi,फल\n", encoding="utf-8")
    S.main(["--input_manifest", str(man), "--output_scores", str(tmp_path / "s.csv")])


# ------------------------------------------------------------------ P6 arithmetic
def test_frozen_constants():
    assert P.MODELS == ["mms_tam", "cdac_ta", "conf_ta"]
    assert P.CFG["T"] == 2.0 and P.CFG["frac"] == 0.03 and P.CFG["kmin"] == 1 and P.CFG["agg"] == "sumlog"
    assert P.CFG["shift"] == {"gemination": 6.0, "length": 4.0, "place": 4.0}


def test_combine_and_clip_by_hand():
    unit = np.mean(list(P.SCALES.values()))
    s = P.SCALES
    tables = {"mms_tam": [(0, "a", "length", 8.0), (3, "b", "place", 2.0), (3, "c", "place", 5.0)],
              "cdac_ta": [(0, "a", "length", 10.0)],                  # cdac does not see edits b, c
              "conf_ta": [(0, "a", "length", 12.0), (3, "b", "place", 4.0)]}
    e = P.combine(tables)
    assert e[(0, "a", "length")] == pytest.approx(np.mean([8 * unit / s["mms_tam"], 10 * unit / s["cdac_ta"],
                                                           12 * unit / s["conf_ta"]]))
    assert e[(3, "c", "place")] == pytest.approx(5 * unit / s["mms_tam"])          # only mms sees it
    pos = P.positions(e)
    assert pos[3][0] == pytest.approx(min(e[(3, "b", "place")], e[(3, "c", "place")]) + 4.0)   # min rival, + shift
    lq = P.clip_log_q([0.0, 10.0, 10.0])                                           # N = 3: k = 1 -> worst only
    assert lq == pytest.approx(np.log(0.5))
    assert P.clip_log_q([]) is None
    assert P.clip_log_q([2.0] * 40) == pytest.approx(np.log(1 / (1 + np.exp(-1.0))))   # k = ceil(1.2) = 2


def test_ic_missing_gives_clear_message(monkeypatch):
    import huggingface_hub

    def absent(*a, **k):
        raise FileNotFoundError("not cached")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", absent)
    monkeypatch.delenv(P.IC_ENV, raising=False)
    with pytest.raises(P.ModelUnavailable, match="gated"):
        P.ic_assets_dir()


@pytest.mark.skipif(not (DEFAULT_DIR / "results" / "p6_final_ta_rows.csv").exists(),
                    reason="P6 study folder with cached posteriors not found")
def test_regression_against_stored_p6_scores():
    """Kathbath Tamil rows (random 40 of 900 here; all 900 via check_p6_tamil_cached): same score as P6's own."""
    r = cached_run(n=40)
    assert r["max_abs_diff"] < 1e-6 and r["spearman"] > 0.999999
