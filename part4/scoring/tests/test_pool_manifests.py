"""scoring.pool_manifests on hand-built released layouts: other teams pooled as team_id/clip_id, our own team left out,
paths rewritten so they resolve from the pooled manifest's folder, answers/ never read. No models."""
import csv
import json
from pathlib import Path

import pytest

from scoring import pool_manifests as PM
from scoring.run_part4 import read_manifest

HEAD = ["clip_id", "audio_path", "language", "text", "reference_audio_path", "target_word", "contrast"]


def make_set(folder: Path, n: int, lang: str = "Hindi", sub: str = "inputs", with_answers: bool = True):
    inp = folder / sub if sub else folder
    (inp / "audio").mkdir(parents=True)
    (inp / "refs").mkdir()
    (inp / "refs" / "spk.wav").write_bytes(b"ref")
    rows = []
    for i in range(n):
        (inp / "audio" / f"c{i}.wav").write_bytes(b"wav")
        rows.append([f"c{i}", f"audio/c{i}.wav", lang, "मुझे एक फल दो", "refs/spk.wav", "फल" if i == 0 else "", "पल" if i == 0 else ""])
    with open(inp / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([HEAD] + rows)
    if with_answers:                                    # a CSV that also has clip_id + audio_path: must never be read
        (folder / "answers").mkdir()
        with open(folder / "answers" / "clip_metadata.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["clip_id", "audio_path", "system_id"], ["c0", "secret.wav", "human"]])


def released(tmp_path: Path) -> Path:
    r = tmp_path / "released" / "part4"
    make_set(r / "T200", 3, "Tamil")
    make_set(r / "8511", 4)                             # our own set
    make_set(r / "T100", 2)
    (r / "notes").mkdir()                               # a folder without a manifest is skipped
    return r


def test_pools_other_teams_and_leaves_ours_out(tmp_path):
    r = released(tmp_path)
    out = tmp_path / "scratch" / "part4" / "manifest.csv"
    assert PM.main(["--inputs", str(r), "--own_team", "8511", "--out", str(out),
                    "--report", str(tmp_path / "scratch" / "part4" / "report.json")]) == 0
    rows = read_manifest(out)                                       # run_part4 accepts it (non-empty unique ids)
    assert [x["clip_id"] for x in rows] == ["T100/c0", "T100/c1", "T200/c0", "T200/c1", "T200/c2"]
    assert list(rows[0]) == HEAD
    for x in rows:                                                  # every path resolves from the manifest's folder
        assert (out.parent / x["audio_path"]).read_bytes() == b"wav"
        assert (out.parent / x["reference_audio_path"]).read_bytes() == b"ref"
        assert not Path(x["audio_path"]).is_absolute() and "secret" not in x["audio_path"]
    assert rows[0]["target_word"] == "फल" and rows[2]["language"] == "Tamil"
    rep = json.loads((tmp_path / "scratch" / "part4" / "report.json").read_text(encoding="utf-8"))
    assert rep["own_team_in_release"] and rep["own_clips_left_out"] == 4 and rep["clips"] == 5
    assert rep["teams"]["T200"]["by_language"] == {"Tamil": 3} and not rep["missing_audio"]
    assert str(tmp_path) not in json.dumps(rep)                     # no absolute path in the report


def test_own_team_absent_and_subfolder_layout(tmp_path, capsys):
    r = tmp_path / "rel"
    make_set(r / "T1" / "part4", 2, sub="inputs")                   # <team>/part4/inputs/manifest.csv
    make_set(r / "T2", 1, sub="")                                   # <team>/manifest.csv
    out = tmp_path / "m.csv"
    assert PM.main(["--inputs", str(r), "--own_team", "8511", "--out", str(out)]) == 0
    assert [x["clip_id"] for x in read_manifest(out)] == ["T1/c0", "T1/c1", "T2/c0"]
    assert "is not in the release" in capsys.readouterr().out


def test_one_team_set_needs_team_id(tmp_path):
    make_set(tmp_path / "set", 2)
    out = tmp_path / "m.csv"
    with pytest.raises(SystemExit, match="ONE team's set"):
        PM.main(["--inputs", str(tmp_path / "set"), "--own_team", "8511", "--out", str(out)])
    assert PM.main(["--inputs", str(tmp_path / "set"), "--team_id", "T9", "--own_team", "8511", "--out", str(out)]) == 0
    assert [x["clip_id"] for x in read_manifest(out)] == ["T9/c0", "T9/c1"]


def test_pooled_table_with_team_id(tmp_path):
    (tmp_path / "a.wav").write_bytes(b"wav")
    t = tmp_path / "pooled.csv"
    with open(t, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["team_id"] + HEAD, ["T2", "x", "a.wav", "Hindi", "t", "", "", ""],
                                 ["8511", "y", "a.wav", "Hindi", "t", "", "", ""], ["T1", "T1/z", "a.wav", "Tamil", "t", "", "", ""]])
    out = tmp_path / "o" / "m.csv"
    PM.main(["--inputs", str(t), "--own_team", "8511", "--out", str(out)])
    rows = read_manifest(out)
    assert [x["clip_id"] for x in rows] == ["T1/z", "T2/x"] and rows[0]["audio_path"] == "../a.wav"


def test_missing_audio_is_kept_and_reported(tmp_path, capsys):
    r = released(tmp_path)
    (r / "T100" / "inputs" / "audio" / "c1.wav").unlink()
    out = tmp_path / "m.csv"
    assert PM.main(["--inputs", str(r), "--own_team", "8511", "--out", str(out)]) == 0
    assert "T100/c1" in [x["clip_id"] for x in read_manifest(out)]
    assert '"T100/c1"' in capsys.readouterr().out


def test_refusals(tmp_path):
    r = tmp_path / "rel"
    make_set(r / "T1", 1)
    with open(r / "T1" / "inputs" / "manifest.csv", "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["c0", "audio/c0.wav", "Hindi", "t", "", "", ""])          # repeated clip_id
    with pytest.raises(SystemExit, match="appears twice"):
        PM.main(["--inputs", str(r), "--own_team", "8511", "--out", str(tmp_path / "m.csv")])
    only_ours = tmp_path / "ours"
    make_set(only_ours / "8511", 1)
    with pytest.raises(SystemExit, match="no clip left"):
        PM.main(["--inputs", str(only_ours), "--own_team", "8511", "--out", str(tmp_path / "m.csv")])
