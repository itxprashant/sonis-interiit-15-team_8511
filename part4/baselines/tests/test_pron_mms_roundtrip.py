"""The fixed baseline writes the actual word, one row per clip, and never an empty score."""
import csv
import json

import baselines.pron_mms_roundtrip as B


class FakeRec:
    def __init__(self, device):
        pass

    def transcribe(self, path, language):
        if "bad" in str(path):
            raise RuntimeError("unreadable")
        return {"a.wav": "मुझे एक फलों दो", "b.wav": "मुझे एक पल दो", "c.wav": "कुछ नहीं"}[path.name]


def test_baseline_contract(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "Recogniser", FakeRec)
    man = tmp_path / "manifest.csv"
    rows = [["t1", "a.wav", "Hindi", "मुझे एक फल दो", "", "फल", "पल"],
            ["t2", "b.wav", "hi", "मुझे एक फल दो", "", "फल", "पल"],
            ["t3", "c.wav", "Hindi", "मुझे एक फल दो", "", "फल", "पल"],
            ["t4", "bad.wav", "Hindi", "मुझे एक फल दो", "", "फल", "पल"],
            ["t5", "a.wav", "English", "hello", "", "", ""]]
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "audio_path", "language", "text", "reference_audio_path", "target_word", "contrast"])
        w.writerows(rows)
    out = tmp_path / "s.csv"
    B.main(["--input_manifest", str(man), "--output_scores", str(out)])
    got = {r["clip_id"]: r for r in csv.DictReader(open(out, encoding="utf-8"))}
    assert list(got) == ["t1", "t2", "t3", "t4", "t5"]
    assert got["t1"]["predicted_word"] == "फल"          # the word itself, not "target_word"
    assert got["t2"]["predicted_word"] == "पल"
    assert got["t3"]["predicted_word"] == "unclear"
    assert got["t4"]["predicted_word"] == "unclear"
    assert all(float(r["score"]) >= 0 for r in got.values())
    info = json.loads(out.with_suffix(".run_info.json").read_text())
    assert {f["clip_id"] for f in info["fallbacks"]} == {"t4", "t5"}
