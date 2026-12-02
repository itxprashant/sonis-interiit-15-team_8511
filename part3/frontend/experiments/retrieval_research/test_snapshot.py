import hashlib
import io
import tarfile

import pytest

from .run_job import verify_snapshot


def snapshot(tmp_path):
    code = tmp_path / "code"
    code.mkdir()
    (code / "task.py").write_text("version = 1\n")
    path = tmp_path / "code.tar"
    with tarfile.open(path, "w") as archive:
        archive.add(code / "task.py", arcname="task.py")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_allocated_snapshot_binds_archive_and_actual_extracted_source(tmp_path):
    expected = snapshot(tmp_path)
    assert verify_snapshot(tmp_path, expected) == {"snapshot_verified": True,
        "archive_sha256": expected, "verified_source_files": 1}
    # A same-size changed file must not pass a metadata-only quick check.
    (tmp_path / "code/task.py").write_text("version = 2\n")
    with pytest.raises(ValueError, match="extracted source differs"):
        verify_snapshot(tmp_path, expected)


def test_changed_archive_is_rejected_before_source_execution(tmp_path):
    expected = snapshot(tmp_path)
    path = tmp_path / "code.tar"
    value = bytearray(path.read_bytes())
    value[-1] ^= 1
    path.write_bytes(value)
    with pytest.raises(ValueError, match="archive differs"):
        verify_snapshot(tmp_path, expected)


def test_archive_path_escape_is_rejected(tmp_path):
    (tmp_path / "code").mkdir()
    path = tmp_path / "code.tar"
    with tarfile.open(path, "w") as archive:
        member = tarfile.TarInfo("../outside.py")
        member.size = 1
        archive.addfile(member, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="escapes"):
        verify_snapshot(tmp_path, hashlib.sha256(path.read_bytes()).hexdigest())
