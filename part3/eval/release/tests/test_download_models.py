"""eval.release.download_models without the network: the files a model must have, the check, and the cluster.env block."""
import hashlib

from eval.release import download_models as D


def test_recorded_files_leave_out_notes_and_the_tarball():
    xlit = D.recorded("indicxlit")
    assert "transformer/indicxlit.pt" in xlit and "indicxlit-en-indic-v1.0.zip" in xlit
    assert not set(xlit) & D.NOT_DOWNLOADED and "REVISION" not in D.recorded("muril-base-cased")
    assert set(D.MODELS) >= set(D.CORE + D.BASELINE + D.MEASURES)


def test_no_repository_document_is_recorded_or_fetched():
    from eval.release.hash_models import is_doc
    import csv
    with open(D.HASHES, encoding="utf-8", newline="") as f:
        docs = [(r["model"], r["relpath"]) for r in csv.DictReader(f, delimiter="\t") if is_doc(r["relpath"])]
    assert docs == []
    assert is_doc("README.md") and is_doc("sub/LICENSE.txt") and is_doc(".gitattributes") and not is_doc("tokenizer.json")


def test_check_finds_missing_and_wrong_files(tmp_path, monkeypatch):
    data = b"x" * 10
    monkeypatch.setattr(D, "recorded", lambda name: {"a.bin": (10, hashlib.sha256(data).hexdigest()), "b.txt": (3, "0" * 64)})
    (tmp_path / "a.bin").write_bytes(data)
    (tmp_path / "b.txt").write_bytes(b"abc")
    assert D.check("m", tmp_path) == ["m: b.txt differs from its recorded SHA-256"]
    (tmp_path / "a.bin").unlink()
    assert "m: missing a.bin" in D.check("m", tmp_path)


def test_check_only_on_an_empty_folder_fails_and_downloads_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "_hf", lambda *a: (_ for _ in ()).throw(AssertionError("no download under --check")))
    monkeypatch.setattr(D, "_xlit", lambda *a: (_ for _ in ()).throw(AssertionError("no download under --check")))
    assert D.main(["--dest", str(tmp_path), "--check"]) == 1


def test_env_out_writes_one_block_and_a_rerun_replaces_it(tmp_path):
    env = tmp_path / "cluster.env"
    env.write_text("W=/sandbox\nTORCH_PY=/env/bin/python\n", encoding="utf-8")
    D.write_env(env, D.env_lines(tmp_path / "m1", D.CORE))
    D.write_env(env, D.env_lines(tmp_path / "m2", D.CORE + D.BASELINE))
    text = env.read_text(encoding="utf-8")
    assert text.startswith("W=/sandbox\nTORCH_PY=/env/bin/python\n") and text.count(D.BEGIN) == 1 and text.count(D.END) == 1
    assert f"M={(tmp_path / 'm2').resolve()}" in text and "m1" not in text and "SARVAM=" in text and "FB_LLM=" in text
