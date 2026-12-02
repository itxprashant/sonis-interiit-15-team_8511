import hashlib

import pytest

from eval.release import hash_models as H


def make(tmp_path):
    d = tmp_path / "m"
    (d / "sub").mkdir(parents=True)
    (d / "b.txt").write_bytes(b"bb")
    (d / "a.txt").write_bytes(b"a")
    (d / "sub" / "c.bin").write_bytes(b"\x00\x01")
    (d / ".cache").mkdir(); (d / ".cache" / "junk").write_bytes(b"x")
    (d / ".git").mkdir(); (d / ".git" / "HEAD").write_bytes(b"x")
    return d


def test_tree_sorted_and_skips(tmp_path):
    rows = H.hash_tree(make(tmp_path))
    assert [r[0] for r in rows] == ["a.txt", "b.txt", "sub/c.bin"]
    assert rows[0] == ("a.txt", 1, hashlib.sha256(b"a").hexdigest())


def test_digest_is_sha_of_sorted_lines(tmp_path):
    rows = H.hash_tree(make(tmp_path))
    want = "".join(f"{r}\t{hashlib.sha256(c).hexdigest()}\n" for r, c in [("a.txt", b"a"), ("b.txt", b"bb"), ("sub/c.bin", b"\x00\x01")])
    assert H.digest(rows) == hashlib.sha256(want.encode()).hexdigest()
    assert H.digest(rows[::-1]) == H.digest(rows)


def test_single_file(tmp_path):
    f = tmp_path / "ckpt.pt"; f.write_bytes(b"w")
    assert H.hash_tree(f) == [("ckpt.pt", 1, hashlib.sha256(b"w").hexdigest())]


def test_cli_hash_merge_resume(tmp_path, capsys):
    d, out = make(tmp_path), tmp_path / "out"
    assert H.main(["hash", "--out", str(out), f"one={d}", f"two={d / 'a.txt'}", f"gone={tmp_path / 'nope'}"]) == 1
    assert (out / "parts" / "one.tsv").exists() and not (out / "parts" / "gone.tsv").exists()
    capsys.readouterr()
    assert H.main(["hash", "--out", str(out), f"one={d}"]) == 0
    assert "skipped" in capsys.readouterr().out
    assert H.main(["merge", "--out", str(out), "one", "two"]) == 0
    lines = (out / "model_hashes.tsv").read_text().splitlines()
    assert lines[0] == "model\trelpath\tbytes\tsha256" and len(lines) == 1 + 3 + 1
    row = (out / "model_digests.tsv").read_text().splitlines()[1].split("\t")
    assert row[:3] == ["one", "3", "5"] and row[3] == H.digest(H.hash_tree(d))


def test_dangling_link(tmp_path):
    d = tmp_path / "m"; d.mkdir()
    (d / "l").symlink_to(tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        H.hash_tree(d)


REV = "0123456789abcdef0123456789abcdef01234567"


def hf_cache(tmp_path):
    """models--org--name: refs/main -> snapshots/<rev>/ with links into blobs/, as huggingface_hub lays it out"""
    root = tmp_path / "models--org--name"
    (root / "blobs").mkdir(parents=True); (root / "refs").mkdir(); (root / "snapshots" / REV).mkdir(parents=True)
    (root / "blobs" / "x").write_bytes(b"weights")
    (root / "snapshots" / REV / "model.bin").symlink_to(root / "blobs" / "x")
    (root / "refs" / "main").write_text(REV + "\n")
    return root


def test_cache_root_hashes_its_snapshot_and_records_the_revision(tmp_path):
    root = hf_cache(tmp_path)
    assert H.resolve_model(root) == (root / "snapshots" / REV, REV)
    assert H.resolve_model(root / "snapshots" / REV) == (root / "snapshots" / REV, REV)
    assert H.resolve_model(make(tmp_path)) == (tmp_path / "m", None)
    out = tmp_path / "out"
    assert H.main(["hash", "--out", str(out), f"q={root}", f"plain={tmp_path / 'm'}"]) == 0
    assert [r[0] for r in H.read_part(out / "parts" / "q.tsv")] == ["model.bin"]
    H.main(["merge", "--out", str(out), "q", "plain"])
    assert (out / "model_revisions.tsv").read_text().splitlines() == ["model\trevision", f"q\t{REV}", "plain\t-"]


def test_check_against_a_revision_table(tmp_path, capsys):
    d, out = make(tmp_path), tmp_path / "out"
    H.main(["hash", "--out", str(out), f"m={d}"])
    rows = H.read_part(out / "parts" / "m.tsv")
    table = tmp_path / "rev.tsv"
    good = "# a comment\n" + "".join(f"{r}\t{n}\t{s}\n" for r, n, s in rows) + "README.md\t3\tabc\n"
    table.write_text(good)
    assert H.check(rows, H.read_table(table)) == {"match": ["a.txt", "b.txt", "sub/c.bin"], "differ": [], "extra": [], "absent": []}
    assert H.main(["check", "--out", str(out), f"m={table}"]) == 0          # a doc file of the revision may be missing
    table.write_text(good.replace(rows[0][2], "0" * 64) + "z.json\t1\tdef\n")
    res = H.check(rows, H.read_table(table))
    assert res["differ"] == ["a.txt"] and res["absent"] == ["z.json"]
    assert H.main(["check", "--out", str(out), f"m={table}"]) == 1
    table.write_text("".join(f"{r}\t{n}\t{s}\n" for r, n, s in rows[1:]))
    assert H.check(rows, H.read_table(table))["extra"] == ["a.txt"]


def test_pinned_sarvam_table_is_the_ps_revision():
    from pathlib import Path
    t = Path(H.__file__).with_name("revisions") / "sarvam-m_01534a53.tsv"
    assert "01534a53c46f2788e392dbb3d994e0fa8f04d3fd" in t.read_text().splitlines()[0]
    rows = H.read_table(t)
    assert len(rows) == 19 and sum(r.endswith(".safetensors") for r in rows) == 10
    assert all(len(sha) == 64 for _n, sha in rows.values())


def test_check_a_partial_copy_with_a_local_note(tmp_path, capsys):
    d, out = make(tmp_path), tmp_path / "out"
    (d / "REVISION").write_text("abc")
    H.main(["hash", "--out", str(out), f"m={d}"])
    rows = [r for r in H.read_part(out / "parts" / "m.tsv") if r[0] != "REVISION"]
    table = tmp_path / "rev.tsv"
    table.write_text("".join(f"{r}\t{n}\t{s}\n" for r, n, s in rows) + "tf_model.h5\t9\tff\n")
    assert H.main(["check", "--out", str(out), f"m={table}"]) == 1                       # extra note, absent weights
    assert H.main(["check", "--out", str(out), f"m={table}", "--allow-absent", "--ignore", "REVISION"]) == 0
    assert "1 files of the revision not in the copy" in capsys.readouterr().out
    assert H.check(rows, H.read_table(table), ignore=["a.txt"])["match"] == ["b.txt", "sub/c.bin"]
