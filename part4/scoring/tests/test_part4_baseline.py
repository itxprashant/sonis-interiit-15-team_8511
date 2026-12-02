"""Tests for the baseline runner and the one-command outputs.zip. No models, no network: the stages are replaced by
fakes that write the per-criterion CSVs the real CLIs write."""
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from scoring import make_part4_outputs as mk
from scoring import run_part4
from scoring import run_part4_baseline as rb

ROOT = Path(__file__).resolve().parents[2]


def _manifest(tmp_path):
    p = tmp_path / "manifest.csv"
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "audio_path", "language", "text", "reference_audio_path", "target_word", "contrast"])
        w.writerow(["c1", "a.wav", "Hindi", "पल", "", "पल", "फल"])
        w.writerow(["c2", "b.wav", "Tamil", "கடை", "r.wav", "", ""])
    return p


def _fake_stage(label, cmd, log_path, env):
    """Write what the real CLI writes for `label` (its --output_scores CSV), then succeed."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("started 12:00:01\n")
    out = Path(cmd[cmd.index("--output_scores") + 1])
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if label == "pronunciation":
            w.writerow(["clip_id", "criterion", "score", "predicted_word"])
            w.writerows([["c1", "pronunciation", "0.9", "पल"], ["c2", "pronunciation", "0.4", ""]])
        else:
            w.writerow(["clip_id", "criterion", "score"])
            w.writerows([["c1", label, "3.1"], ["c2", label, "2.7"]])
    return 0, []


def test_pins_equal_the_modules_constants():
    from naturalness import models as nm
    from speaker_similarity import wavlm_sv
    from baselines import pron_indicconformer_gop as ic
    assert rb.UTMOS22_URL == nm.UTMOS_URL
    assert rb.WAVLM_SV == (wavlm_sv.MODEL_ID, wavlm_sv.REVISION)
    assert rb.INDICCONFORMER == (ic.MODEL_ID, ic.MODEL_REV) and rb.IC_TOKENIZER_COMMIT == ic.TOK_COMMIT
    assert len(rb.UTMOS22_SHA256) == 64


def test_torch_hub_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "th"))
    assert rb.torch_hub_dir() == tmp_path / "th" / "hub"
    monkeypatch.delenv("TORCH_HOME")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "x"))
    assert rb.utmos_checkpoint() == tmp_path / "x" / "torch" / "hub" / "checkpoints" / "utmos22_strong_step7459_v1.pt"


def _fake_ckpt(monkeypatch, tmp_path, body=b"weights"):
    ck = tmp_path / "ckpt.pt"
    ck.write_bytes(body)
    monkeypatch.setattr(rb, "utmos_checkpoint", lambda: ck)
    monkeypatch.setattr(rb, "UTMOS22_SHA256", hashlib.sha256(b"weights").hexdigest())


def test_baseline_run_combines_validates_and_records(monkeypatch, tmp_path):
    monkeypatch.setattr(rb, "run_stage", _fake_stage)
    _fake_ckpt(monkeypatch, tmp_path)
    man = _manifest(tmp_path)
    out = tmp_path / "base"
    assert rb.main(["--input_manifest", str(man), "--output_dir", str(out), "--seed", "7", "--no_lock"]) == 0
    rows = list(csv.reader(open(out / rb.OUTPUT_CSV, encoding="utf-8")))
    assert rows[0] == ["clip_id", "criterion", "score", "predicted_word"]
    assert [r[:2] for r in rows[1:]] == [["c1", "naturalness"], ["c1", "pronunciation"], ["c1", "speaker_similarity"],
                                        ["c2", "naturalness"], ["c2", "pronunciation"], ["c2", "speaker_similarity"]]
    assert rows[2][3] == "पल" and rows[1][3] == "" and rows[3][3] == ""
    info = json.loads((out / "run_info.json").read_text(encoding="utf-8"))
    assert info["seed"] == 7 and info["output_csv_sha256"] == run_part4.sha256_file(out / rb.OUTPUT_CSV)
    assert info["baselines"]["naturalness"]["checkpoint_sha256"] == rb.UTMOS22_SHA256
    assert info["baselines"]["speaker_similarity"]["revision"] == rb.WAVLM_SV[1]
    assert "seconds" not in json.dumps(info)  # no wall-clock time in run_info


def test_baseline_run_refuses_a_different_utmos_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(rb, "run_stage", _fake_stage)
    _fake_ckpt(monkeypatch, tmp_path, body=b"other weights")
    out = tmp_path / "base"
    assert rb.main(["--input_manifest", str(_manifest(tmp_path)), "--output_dir", str(out), "--no_lock"]) == 1
    assert not (out / rb.OUTPUT_CSV).exists()


def _fake_driver(name):
    def main(argv):
        out = Path(argv[argv.index("--output_dir") + 1])
        (out / "logs").mkdir(parents=True, exist_ok=True)
        (out / "logs" / "naturalness.log").write_text("time-dependent\n")
        (out / "pronunciation.run_info.json").write_text('{"seconds": 1}\n')
        (out / "run_info.json").write_text('{"seed": 1}\n')
        with open(out / name, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["clip_id", "criterion", "score", "predicted_word"])
            for cid, pw in (("c1", "पल"), ("c2", "")):
                for crit in run_part4.CRITERIA:
                    w.writerow([cid, crit, "1.0", pw if crit == "pronunciation" else ""])
        return 0
    return main


def test_outputs_zip_layout_hash_and_determinism(monkeypatch, tmp_path):
    monkeypatch.setattr(mk.run_part4, "main", _fake_driver("part4_scores.csv"))
    monkeypatch.setattr(mk.run_part4_baseline, "main", _fake_driver(rb.OUTPUT_CSV))
    man = _manifest(tmp_path)
    digests = []
    for i in (1, 2):
        z = tmp_path / f"z{i}" / "outputs.zip"
        assert mk.main(["--input_manifest", str(man), "--seed", "3", "--output_dir", str(tmp_path / f"o{i}"),
                        "--zip", str(z), "--no_lock"]) == 0
        names = zipfile.ZipFile(z).namelist()
        assert names == ["part4/baseline/part4_baseline_scores.csv", "part4/baseline/run_info.json",
                         "part4/system/part4_scores.csv", "part4/system/run_info.json"]
        digests.append((z.parent / "outputs_hash.txt").read_text().strip())
        assert digests[-1] == hashlib.sha256(z.read_bytes()).hexdigest()
    assert digests[0] == digests[1]


def test_outputs_refuses_old_files_unless_overwrite(monkeypatch, tmp_path):
    monkeypatch.setattr(mk.run_part4, "main", _fake_driver("part4_scores.csv"))
    monkeypatch.setattr(mk.run_part4_baseline, "main", _fake_driver(rb.OUTPUT_CSV))
    man, out = _manifest(tmp_path), tmp_path / "o"
    (out / "system").mkdir(parents=True)
    (out / "system" / "old.csv").write_text("x")
    args = ["--input_manifest", str(man), "--seed", "3", "--output_dir", str(out), "--no_lock"]
    assert mk.main(args) == 1
    assert mk.main(args + ["--overwrite"]) == 0 and not (out / "system" / "old.csv").exists()


def test_outputs_stops_when_a_run_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(mk.run_part4, "main", lambda argv: 1)
    called = []
    monkeypatch.setattr(mk.run_part4_baseline, "main", lambda argv: called.append(1) or 0)
    z = tmp_path / "outputs.zip"
    assert mk.main(["--input_manifest", str(_manifest(tmp_path)), "--seed", "3", "--output_dir", str(tmp_path / "o"),
                    "--zip", str(z), "--no_lock"]) == 1
    assert not called and not z.exists()


def _scores(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["clip_id", "criterion", "score", "predicted_word"])
        w.writerows(rows)
    return path


def test_compare_scores_tolerance_words_and_rows(tmp_path):
    from scoring import compare_scores as cs
    ref = _scores(tmp_path / "ref.csv", [["c1", "naturalness", "4.0", ""], ["c1", "pronunciation", "0.5", "पल"]])
    same = _scores(tmp_path / "a.csv", [["c1", "naturalness", "4.07", ""], ["c1", "pronunciation", "0.50005", "पल"]])
    assert cs.main(["--scores", str(same), "--reference", str(ref)]) == 0          # 1.75% and 5e-5: within tolerance
    far = _scores(tmp_path / "b.csv", [["c1", "naturalness", "4.2", ""], ["c1", "pronunciation", "0.5", "पल"]])
    assert cs.main(["--scores", str(far), "--reference", str(ref)]) == 1           # 5% off
    word = _scores(tmp_path / "c.csv", [["c1", "naturalness", "4.0", ""], ["c1", "pronunciation", "0.5", "फल"]])
    assert cs.main(["--scores", str(word), "--reference", str(ref)]) == 1
    short = _scores(tmp_path / "d.csv", [["c1", "naturalness", "4.0", ""]])
    assert cs.main(["--scores", str(short), "--reference", str(ref)]) == 1
