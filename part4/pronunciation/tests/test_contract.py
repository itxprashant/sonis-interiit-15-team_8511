"""Output contract of the CLI, with a fake engine (no model download): every row present, in order,
a numeric score on every row, a valid predicted_word on every minimal-pair row, neutral fallbacks."""
import csv
import json

import pytest

import pronunciation.score as S


class FakeEngine:
    """Scores by text length; fails on audio named 'bad'; no checkable sound on text 'xyz'."""

    def __init__(self, language):
        self.language = language

    def logp(self, path):
        return path

    def score(self, path, text, how="worst10", explain=False):
        if "bad" in str(path):
            raise RuntimeError("unreadable audio")
        if text == "xyz":
            return None, 0, []
        return 0.5 + len(text) / 1000, len(text), []

    def decide(self, lp, tt, tc):
        if "same" in str(lp):
            return None
        return -1.0 if "contrast_wins" in str(lp) else 2.0


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(S.Engines, "get", lambda self, lang: (FakeEngine(lang), f"{lang}_fake"))


def run(tmp_path, rows, extra=()):
    man = tmp_path / "manifest.csv"
    cols = ["clip_id", "audio_path", "language", "text", "reference_audio_path", "target_word", "contrast"]
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    out = tmp_path / "scores.csv"
    S.main(["--input_manifest", str(man), "--output_scores", str(out), "--details", str(tmp_path / "d.csv"), *extra])
    with open(out, encoding="utf-8") as f:
        got = list(csv.DictReader(f))
    info = json.loads(out.with_suffix(".run_info.json").read_text())
    return got, info


def test_contract(tmp_path, fake):
    rows = [
        ["c1", "a.wav", "Hindi", "मुझे एक फल दो", "", "फल", "पल"],
        ["c2", "bad.wav", "Hindi", "मुझे एक फल दो", "", "फल", "पल"],          # audio fails
        ["c3", "a.wav", "Tamil", "xyz", "", "", ""],                         # nothing checkable
        ["c4", "contrast_wins.wav", "ta", "அவன் பள்ளிக்கு போனான்", "", "பள்ளி", "பல்லி"],
        ["c5", "a.wav", "English", "hello", "", "", ""],                     # unsupported language
        ["c6", "same.wav", "Hindi", "मुझे एक पल दो", "", "फल", "पल"],          # indistinguishable
        ["c7", "a.wav", "hi", "कुछ और", "", "फल", "पल"],                      # word not in text
        ["c8", "a.wav", "Hindi", "कुछ और", "", "फल", ""],                     # only one word given
    ]
    got, info = run(tmp_path, rows)
    assert [r["clip_id"] for r in got] == [r[0] for r in rows]
    assert all(r["criterion"] == "pronunciation" for r in got)
    for r in got:
        float(r["score"])                                          # never empty, never NaN
        assert r["score"].lower() != "nan"
    pw = {r["clip_id"]: r["predicted_word"] for r in got}
    assert pw["c1"] == "फल"                                        # margin > 0 -> target
    assert pw["c2"] == "फल"                                        # failure -> target word
    assert pw["c3"] == "" and pw["c5"] == ""                       # not minimal-pair rows
    assert pw["c4"] == "பல்லி"                                      # margin < 0 -> contrast
    assert pw["c6"] == "पल"                                        # cannot tell -> word in the text
    assert pw["c7"] == "फल"                                        # not found -> target
    assert pw["c8"] == "फल"
    assert {f["clip_id"] for f in info["fallbacks"]} == {"c2", "c3", "c5"}
    # neutral score = 0.5 (NEUTRAL_DEFAULT) on errors/fallbacks
    c2 = float(next(r["score"] for r in got if r["clip_id"] == "c2"))
    assert c2 == S.NEUTRAL_DEFAULT
    c5 = float(next(r["score"] for r in got if r["clip_id"] == "c5"))
    assert c5 == S.NEUTRAL_DEFAULT


def test_predicted_word_is_raw_manifest_value(tmp_path, fake):
    got, _ = run(tmp_path, [["c1", "a.wav", "Hindi", "मुझे एक फल दो", "", "फल ", "पल"]])
    assert got[0]["predicted_word"] == "फल "


def test_missing_optional_columns(tmp_path, fake):
    man = tmp_path / "m.csv"
    man.write_text("clip_id,audio_path,language,text\nc1,a.wav,Hindi,फल\n", encoding="utf-8")
    out = tmp_path / "s.csv"
    S.main(["--input_manifest", str(man), "--output_scores", str(out)])
    got = list(csv.DictReader(open(out, encoding="utf-8")))
    assert got[0]["predicted_word"] == "" and float(got[0]["score"]) > 0
