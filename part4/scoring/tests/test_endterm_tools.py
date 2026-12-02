"""Tests for the end-term tooling: contract validator, packager checks, identity scan. No models, no network."""
import importlib.util
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from scoring import check_part4_output as chk
from scoring import run_part4

ROOT = Path(__file__).resolve().parents[2]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pack = _load("package_endterm", "tools/package_endterm.py")
scan = _load("scan_for_identity", "tools/scan_for_identity.py")

MANIFEST = [
    {"clip_id": "a", "target_word": "w1", "contrast": "w2"},
    {"clip_id": "b", "target_word": "", "contrast": ""},
]


def _rows(pw_a="w1", pw_b=""):
    out = []
    for cid, pw in (("a", pw_a), ("b", pw_b)):
        for crit in chk.CRITERIA:
            out.append({"clip_id": cid, "criterion": crit, "score": "0.5",
                        "predicted_word": pw if crit == "pronunciation" else ""})
    return out


def test_validator_passes_good_output():
    errors, warnings = chk.check(MANIFEST, _rows(), chk.COLS)
    assert errors == [] and warnings == []


def test_validator_header_and_missing_and_duplicate():
    rows = _rows()
    errors, _ = chk.check(MANIFEST, rows[:-1] + [rows[0]], ["clip_id", "criterion", "score"])
    text = " ".join(errors)
    assert "header" in text and "missing row for speaker_similarity" in text and "2 rows for naturalness" in text


@pytest.mark.parametrize("bad", ["nan", "inf", "", "abc"])
def test_validator_rejects_non_finite_scores(bad):
    rows = _rows()
    rows[0]["score"] = bad
    errors, _ = chk.check(MANIFEST, rows, chk.COLS)
    assert any("finite" in e for e in errors)


def test_validator_predicted_word_rules():
    assert chk.check(MANIFEST, _rows(pw_a="w2"), chk.COLS)[0] == []
    assert any("not target_word" in e for e in chk.check(MANIFEST, _rows(pw_a="zzz"), chk.COLS)[0])
    assert any("without a minimal pair" in e for e in chk.check(MANIFEST, _rows(pw_b="w1"), chk.COLS)[0])
    errors, warnings = chk.check(MANIFEST, _rows(pw_a="unclear"), chk.COLS)
    assert errors == [] and warnings
    rows = _rows()
    rows[0]["predicted_word"] = "w1"  # naturalness row must stay empty
    assert any("must be empty for naturalness" in e for e in chk.check(MANIFEST, rows, chk.COLS)[0])


def test_validator_unknown_clip_and_criterion():
    rows = _rows() + [{"clip_id": "zz", "criterion": "naturalness", "score": "1", "predicted_word": ""},
                      {"clip_id": "a", "criterion": "bogus", "score": "1", "predicted_word": ""}]
    errors, _ = chk.check(MANIFEST, rows, chk.COLS)
    assert any("not in the manifest" in e for e in errors) and any("criterion must be" in e for e in errors)


def test_combine_order_and_empty_predicted_word(tmp_path):
    per = {c: {cid: {"clip_id": cid, "criterion": c, "score": "0.25", "predicted_word": "x"} for cid in ("a", "b")}
           for c in chk.CRITERIA}
    out = tmp_path / "c.csv"
    run_part4.combine(["b", "a"], per, out)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "clip_id,criterion,score,predicted_word"
    assert [ln.split(",")[:2] for ln in lines[1:]] == [[c, k] for c in ("b", "a") for k in chk.CRITERIA]
    assert [ln.split(",")[3] for ln in lines[1:4]] == ["", "x", ""]


def _final(tmp_path, names):
    d = tmp_path / "final"
    d.mkdir()
    for n in names:
        if n.endswith(".zip"):
            with zipfile.ZipFile(d / n, "w") as z:
                z.writestr("README.md", "r")
                z.writestr("requirements.txt", "x")
        else:
            (d / n).write_text("x")
    return d


def test_final_dir_complete(tmp_path):
    res = pack.check_final_dir(_final(tmp_path, pack.ALLOWED))
    assert res == {"missing": [], "extras": [], "problems": []}


def test_final_dir_missing_and_extra(tmp_path):
    res = pack.check_final_dir(_final(tmp_path, ["code.zip", "outputs.zip", "notes.txt"]))
    assert "report.pdf" in res["missing"] and "demo.mp4" in res["missing"] and res["extras"] == ["notes.txt"]


def test_code_zip_needs_readme_and_requirements(tmp_path):
    z = tmp_path / "code.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("README.md", "x")
    assert pack.check_code_zip(z) == ["code.zip lacks requirements.txt at its top level"]


def test_team_code_zip_needs_manifests_and_prompt(tmp_path):
    z = tmp_path / "code.zip"
    with zipfile.ZipFile(z, "w") as f:
        for n in ("README.md", "requirements.txt", "part1/x.py", "pipeline_manifest.csv"):
            f.writestr(n, "x")
    assert pack.check_code_zip(z) == ["code.zip lacks baseline_pipeline_manifest.csv at its top level",
                                      "code.zip lacks part3_baseline_prompt.txt at its top level"]


def test_outputs_zip_refuses_nested_zip_and_hash(tmp_path):
    out = tmp_path / "o"
    (out / "part4").mkdir(parents=True)
    (out / "part4" / "a.csv").write_text("1")
    pack.build_outputs_zip(out, tmp_path / "ok.zip")
    for bad in ("outputs.zip", "outputs_hash.txt", "part4/outputs.zip"):
        (out / bad).write_text("x")
        with pytest.raises(SystemExit, match="would end up inside"):
            pack.build_outputs_zip(out, tmp_path / "no.zip")
        (out / bad).unlink()


def test_build_outputs_only(tmp_path, capsys):
    out = tmp_path / "o" / "part1"
    out.mkdir(parents=True)
    (out / "a.wav").write_bytes(b"w")
    assert pack.main(["build", "--no_code_zip", "--outputs_dir", str(tmp_path / "o"), "--work_dir", str(tmp_path / "w")]) == 0
    assert sorted(p.name for p in (tmp_path / "w" / "final").iterdir()) == ["outputs.zip"]
    assert (tmp_path / "w" / "outputs_hash.txt").read_text().strip() == pack.sha256_bytes(tmp_path / "w" / "final" / "outputs.zip")
    with pytest.raises(SystemExit):
        pack.main(["build", "--outputs_dir", str(tmp_path / "o"), "--work_dir", str(tmp_path / "w2")])   # needs --commit


def test_hash_mismatch_detected(tmp_path):
    d = _final(tmp_path, pack.ALLOWED)
    h = tmp_path / "outputs_hash.txt"
    h.write_text("0" * 64 + "\n")
    assert any("does not match" in p for p in pack.check_final_dir(d, h)["problems"])
    h.write_text(pack.sha256_bytes(d / "outputs.zip") + "\n")
    assert pack.check_final_dir(d, h)["problems"] == []


def test_exclusion_rules():
    mb = 1 << 20
    assert pack.excluded_reason(".venv/x.py", 1, 25 * mb)
    assert pack.excluded_reason("outputs/a.csv", 1, 25 * mb)
    assert pack.excluded_reason("pronunciation/appendixA/data/x.csv", 1, 25 * mb) is None  # nested data/ is code input
    assert pack.excluded_reason("pkg/__pycache__/a.pyc", 1, 25 * mb)
    assert pack.excluded_reason("a/model.safetensors", 1, 25 * mb)
    assert pack.excluded_reason("a/big.npz", 30 * mb, 25 * mb)
    assert pack.excluded_reason("PART_FOUR_DATASET/x.wav", 1, 25 * mb)
    assert pack.excluded_reason("PART_FOUR_DATASET/x.wav", 1, 25 * mb, keep_dev=True) is None
    assert pack.excluded_reason("scoring/run_part4.py", 1000, 25 * mb) is None
    assert pack.excluded_reason("models/naturalness_e52.npz", 900_000, 25 * mb) is None


def test_outputs_zip_is_deterministic_and_skips_volatile(tmp_path):
    out = tmp_path / "o"
    (out / "logs").mkdir(parents=True)
    (out / "b.csv").write_text("2")
    (out / "a.csv").write_text("1")
    (out / "logs" / "x.log").write_text("t")
    (out / "pronunciation.run_info.json").write_text("t")
    (out / "run_info.json").write_text("{}")
    n1 = pack.build_outputs_zip(out, tmp_path / "1.zip")
    import os, time
    os.utime(out / "a.csv", (time.time() + 99, time.time() + 99))
    n2 = pack.build_outputs_zip(out, tmp_path / "2.zip")
    assert n1 == n2 == ["a.csv", "b.csv", "run_info.json"]
    assert pack.sha256_bytes(tmp_path / "1.zip") == pack.sha256_bytes(tmp_path / "2.zip")


def test_code_zip_from_git_commit(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    def git(*a):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *a], cwd=repo, check=True,
                       capture_output=True)
    git("init", "-q")
    for name, body in (("README.md", "r"), ("requirements.txt", "x"), ("outputs/a.csv", "1"), ("src/m.py", "print(1)")):
        p = repo / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    git("add", "-A")
    git("commit", "-q", "-m", "c")
    kept, skipped = pack.build_code_zip("HEAD", tmp_path / "code.zip", repo)
    assert kept == ["README.md", "requirements.txt", "src/m.py"] and [s[0] for s in skipped] == ["outputs/a.csv"]
    assert pack.check_code_zip(tmp_path / "code.zip") == []
    h1 = pack.sha256_bytes(tmp_path / "code.zip")
    pack.build_code_zip("HEAD", tmp_path / "code2.zip", repo)
    assert h1 == pack.sha256_bytes(tmp_path / "code2.zip")


def test_scan_finds_hits_redacts_and_skips_binary(tmp_path):
    pats = tmp_path / "pats.txt"
    pats.write_text("# c\nsecr[e]tword\nbad[n]ame\n")
    d = tmp_path / "d"
    d.mkdir()
    (d / "a.txt").write_text("fine\nhas SecretWord inside\n")
    (d / "badname_file.txt").write_text("ok")
    (d / "bin.dat").write_bytes(b"\0\1\2 secretword")
    with zipfile.ZipFile(d / "z.zip", "w") as z:
        z.writestr("in/sec.txt", "x\nsecretword\n")
    (d / "pats.txt").write_text("secretword")  # the pattern file itself is skipped by name
    scan.DEFAULT_NAME_HOLDER[0] = "pats.txt"
    p = scan.load_patterns(pats)
    hits, skipped, _ = scan.scan_path(d, p)
    found = {(h[0], h[1]) for h in hits}
    assert ("a.txt", 2) in found and ("z.zip!in/sec.txt", 2) in found and ("badname_file.txt", 0) in found
    assert skipped == ["bin.dat"]
    assert not any(h[0] == "pats.txt" for h in hits)


def test_team_patterns_are_never_committed():
    # the team's identity patterns live in a git-ignored local file; only generic credential patterns are in the code
    assert not (ROOT / "tools" / "identity_denylist.txt").exists()
    assert scan.LOCAL_PATTERNS.name in (ROOT / ".gitignore").read_text(encoding="utf-8")
    if (ROOT / ".git").exists():
        tracked = subprocess.run(["git", "ls-files", "tools"], cwd=ROOT, capture_output=True, text=True).stdout
        assert scan.LOCAL_PATTERNS.name not in tracked
    pats = scan.builtin_patterns()
    windows_home = "C:" + "\\" + "Us" + "ers" + "\\x"  # built from parts so this file does not match the scan itself
    assert any(p.search("hf_" + "a" * 30) for p in pats) and any(p.search(windows_home) for p in pats)


def test_pattern_file_adds_to_builtins(tmp_path, monkeypatch):
    team = tmp_path / "team.txt"
    team.write_text("# c\nsome[t]eam\n")
    monkeypatch.delenv("TTS_IDENTITY_PATTERNS", raising=False)
    assert scan.pattern_file(team) == team
    monkeypatch.setenv("TTS_IDENTITY_PATTERNS", str(team))
    assert scan.pattern_file(None) == team
    d = tmp_path / "d"
    d.mkdir()
    (d / "a.txt").write_text("someteam here\n")
    assert scan.main([str(d), "--patterns", str(team)]) == 1
    (d / "a.txt").write_text("nothing here\n")
    assert scan.main([str(d), "--patterns", str(team)]) == 0
