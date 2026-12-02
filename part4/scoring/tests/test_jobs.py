"""Tests for the Linux run scripts (jobs/) and tools/prefetch_models.py. No models, no network."""
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("prefetch_models", ROOT / "tools" / "prefetch_models.py")
pf = importlib.util.module_from_spec(spec)
sys.modules["prefetch_models"] = pf
spec.loader.exec_module(pf)


@pytest.mark.parametrize("script", ["setup_envs.sh", "run_outputs.sh"])
def test_scripts_parse(script):
    assert subprocess.run(["bash", "-n", str(ROOT / "jobs" / script)]).returncode == 0


def test_list_needs_no_models(capsys):
    assert pf.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert "core:" in out and "pron:" in out and "facebook/mms-300m" in out


def test_prefetch_items_are_the_scorers_pins():
    from naturalness.models import ENCODERS
    from pronunciation.models import IC_ID, IC_REV, MMS_ID, MMS_REV, XNPX_ID
    from pronunciation.p6_tamil import CDAC_ID, CDAC_REV
    from speaker_similarity.wavlm_sv import MODEL_ID, REVISION
    core = {(r, v) for _, r, v, _ in pf.hf_items("core", False)}
    assert ENCODERS["mms-300m"] in core and (MODEL_ID, REVISION) in core
    pron = {r: (v, f) for _, r, v, f in pf.hf_items("pron", False)}
    assert pron[IC_ID][0] == IC_REV and pron[MMS_ID][0] == MMS_REV and pron[CDAC_ID][0] == CDAC_REV
    assert "adapter.tam.safetensors" in pron[MMS_ID][1] and "model.safetensors" in pron[MMS_ID][1]
    assert XNPX_ID not in pron and XNPX_ID in {r for _, r, _, _ in pf.hf_items("pron", True)}


def test_setup_reads_its_pins_from_the_requirement_files():
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    pron = (ROOT / "pronunciation" / "requirements.txt").read_text(encoding="utf-8")
    assert re.search(r"(?m)^torch==\S+", req) and re.search(r"(?m)^torch==\S+", pron)
    setup = (ROOT / "jobs" / "setup_envs.sh").read_text(encoding="utf-8")
    for pinned in re.findall(r"((?:torchaudio|speechbrain)==[0-9][0-9.]*[0-9])", setup):
        assert pinned in req, f"{pinned} is installed by jobs/setup_envs.sh but not named in requirements.txt"


def test_readme_links_every_prefetched_checkpoint():
    """README section 1.5 has a download link at the pinned revision for every checkpoint tools/prefetch_models.py fetches."""
    from scoring.run_part4_baseline import UTMOS22_SHA256, UTMOS22_URL
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    table = readme.split("### 1.5 Public checkpoints (download links)")[1].split("\n---\n")[0]
    for group in ("core", "pron"):
        for _, repo, rev, _ in pf.hf_items(group, True):
            assert f"https://huggingface.co/{repo}/tree/{rev}" in table, f"{repo}@{rev} has no link in README 1.5"
    assert UTMOS22_URL in table and UTMOS22_SHA256 in table


def test_tokenizer_check_reads_the_caches(tmp_path, monkeypatch):
    """--check finds each tokenizer in its cache (pronunciation/.cache/tok/, baselines/.cache/tok/) and fails if one is missing."""
    import hashlib
    from baselines import pron_indicconformer_gop as base
    from pronunciation import models as pm
    fake = {lang: f"tokenizer {lang}".encode() for lang in ("hi", "ta")}
    sha = {lang: hashlib.sha256(b).hexdigest() for lang, b in fake.items()}
    monkeypatch.setattr(pm, "IC_TOK_SHA", sha)
    monkeypatch.setattr(base, "TOK_SHA", sha)
    monkeypatch.setattr(pf, "ROOT", tmp_path)
    monkeypatch.setattr(base, "CACHE", tmp_path / "baselines" / ".cache" / "tok")
    for folder in ("pronunciation/.cache/tok", "baselines/.cache/tok"):
        for lang in ("hi", "ta"):
            (tmp_path / folder).mkdir(parents=True, exist_ok=True)
            (tmp_path / folder / f"{lang}.model").write_bytes(fake[lang])
    assert pf.tokenizers(check=True) == "4 files"
    (tmp_path / "pronunciation/.cache/tok/hi.model").unlink()
    with pytest.raises(FileNotFoundError, match="hi.model"):
        pf.tokenizers(check=True)
