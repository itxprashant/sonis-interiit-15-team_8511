"""The frozen prompt files are the files in this tree: every "prompt file: <path>, sha256 <hex>" line of
docs/release/freeze_part3.txt names the SHA-256 of that file, and the fallback reader's README quotes the same value.
A reformat of a prompt file (as the lint pass did to frontend/fallback/prompt.py) fails here until the record is updated."""
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FREEZE = ROOT / "docs" / "release" / "freeze_part3.txt"
LINE = re.compile(r"prompt file: (\S+), sha256 ([0-9a-f]{64})")


def _sha256(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def _pins():
    return LINE.findall(FREEZE.read_text(encoding="utf-8"))


def test_freeze_names_both_prompt_files():
    assert {p for p, _ in _pins()} == {"eval/runner/appendix_c.txt", "frontend/fallback/prompt.py"}


def test_prompt_file_hashes_match_the_tree():
    for rel, want in _pins():
        assert _sha256(rel) == want, f"{rel}: sha256 {_sha256(rel)}, freeze_part3.txt says {want}"


def test_fallback_readme_quotes_the_frozen_hash():
    want = dict(_pins())["frontend/fallback/prompt.py"]
    assert want in (ROOT / "frontend" / "fallback" / "README.md").read_text(encoding="utf-8")
