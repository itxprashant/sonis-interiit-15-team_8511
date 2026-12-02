"""The code commit recorded in run_info.json (no models, no network): --code_commit or $P4_CODE_COMMIT wins; otherwise
git is asked about the Part 4 folder, which also works when that folder sits inside a larger repository and has no .git
of its own; outside any git repository the commit is null."""
import csv
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from scoring import make_part4_outputs as mo
from scoring import run_part4
from scoring import run_part4_baseline as rb

ROOT = Path(__file__).resolve().parents[2]
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def _git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
                           *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def no_env(monkeypatch):
    monkeypatch.delenv(run_part4.CODE_COMMIT_ENV, raising=False)


def test_override_wins(monkeypatch, tmp_path, no_env):
    got = run_part4.git_info("abc1234", root=tmp_path)
    assert got["commit"] == "abc1234" and "--code_commit" in got["note"]
    monkeypatch.setenv(run_part4.CODE_COMMIT_ENV, " def5678 \n")
    got = run_part4.git_info(root=ROOT)                         # inside a git checkout too: the given commit wins
    assert got["commit"] == "def5678" and "$P4_CODE_COMMIT" in got["note"]
    assert run_part4.git_info("abc1234", root=ROOT)["commit"] == "abc1234"   # the flag beats the variable


@needs_git
def test_outside_any_git_repository_gives_null(monkeypatch, tmp_path, no_env):
    folder = tmp_path / "part4"
    folder.mkdir()
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))   # git must not look above tmp_path
    got = run_part4.git_info(root=folder)
    assert got["commit"] is None and "P4_CODE_COMMIT" in got["note"]


@needs_git
def test_inside_a_parent_repository_gives_its_head(monkeypatch, tmp_path, no_env):
    repo = tmp_path / "team"
    (repo / "part4").mkdir(parents=True)
    (repo / "part4" / "a.py").write_text("x = 1\n")
    (repo / "other.txt").write_text("y\n")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "c")
    assert not (repo / "part4" / ".git").exists()
    head = _git(repo, "rev-parse", "HEAD")
    got = run_part4.git_info(root=repo / "part4")
    assert got["commit"] == head and got["folder_in_repository"] == "part4/" and got["tracked_files_modified"] is False
    (repo / "other.txt").write_text("changed\n")                  # outside part4/: not counted
    assert run_part4.git_info(root=repo / "part4")["tracked_files_modified"] is False
    (repo / "part4" / "a.py").write_text("x = 2\n")
    assert run_part4.git_info(root=repo / "part4")["tracked_files_modified"] is True


def test_make_part4_outputs_passes_the_commit_to_both_runners(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(mo.run_part4, "main", lambda argv: seen.append(("system", argv)) or 0)
    monkeypatch.setattr(mo.run_part4_baseline, "main", lambda argv: seen.append(("baseline", argv)) or 0)
    monkeypatch.setattr(mo.check_part4_output, "main", lambda argv: 0)
    base = ["--input_manifest", str(tmp_path / "m.csv"), "--seed", "7", "--output_dir", str(tmp_path / "out")]
    assert mo.main(base + ["--code_commit", "abc1234"]) == 0
    assert [w for w, _ in seen] == ["system", "baseline"]
    for _, argv in seen:
        assert argv[argv.index("--code_commit") + 1] == "abc1234"
    seen.clear()
    assert mo.main(base + ["--overwrite"]) == 0
    assert all("--code_commit" not in argv for _, argv in seen)   # not given: each runner reads $P4_CODE_COMMIT itself


def test_run_outputs_sh_passes_the_variable():
    sh = (ROOT / "jobs" / "run_outputs.sh").read_text(encoding="utf-8")
    assert '${P4_CODE_COMMIT:+--code_commit "$P4_CODE_COMMIT"}' in sh


def test_baseline_run_info_records_the_given_commit(monkeypatch, tmp_path, no_env):
    man = tmp_path / "manifest.csv"
    rows = [{"clip_id": f"h{i}", "audio_path": "a.wav", "language": "Hindi", "text": "पल", "reference_audio_path": "r.wav",
             "target_word": "", "contrast": ""} for i in range(3)]
    with open(man, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def fake_stage(label, cmd, log_path, env):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cmd[cmd.index("--output_scores") + 1], "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["clip_id", "criterion", "score", "predicted_word"])
            w.writerows([r["clip_id"], label, "3.0", ""] for r in rows)
        return 0, []

    ckpt = tmp_path / "utmos.pt"
    ckpt.write_bytes(b"")
    monkeypatch.setattr(rb, "run_stage", fake_stage)
    monkeypatch.setattr(rb, "utmos_checkpoint", lambda: ckpt)
    monkeypatch.setattr(rb, "sha256_file", lambda p: rb.UTMOS22_SHA256 if str(p).endswith(".pt") else "x" * 64)
    out = tmp_path / "base"
    assert rb.main(["--input_manifest", str(man), "--output_dir", str(out), "--no_lock", "--skip_validate",
                    "--code_commit", "abc1234"]) == 0
    code = json.loads((out / "run_info.json").read_text(encoding="utf-8"))["code"]
    assert code == {"commit": "abc1234", "note": "given with --code_commit, not read from git"}
