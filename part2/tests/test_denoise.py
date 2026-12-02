"""Unit test of the DeepFilterNet pin of step 0 (src.inference.denoise.check_model_dir). CPU only, no model.

    python -m tests.test_denoise      or      pytest tests/test_denoise.py
"""
import hashlib
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from include import config as C  # noqa: E402
from src.inference import denoise as D  # noqa: E402


def test_pinned_files_only():
    pinned = dict(C.DF_CHECKPOINT_SHA256)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / 'checkpoints').mkdir()
        (d / 'checkpoints' / 'model_120.ckpt.best').write_bytes(b'weights')
        (d / 'config.ini').write_bytes(b'[df]\n')
        try:
            C.DF_CHECKPOINT_SHA256 = {rel: hashlib.sha256((d / rel).read_bytes()).hexdigest() for rel in pinned}
            D.check_model_dir(d)                                       # the pinned files: passes
            (d / 'config.ini').write_bytes(b'[df]\nother\n')
            for bad in (d, d / 'nothing'):
                try:
                    D.check_model_dir(bad)
                except SystemExit as e:
                    assert 'not the pinned' in str(e)
                else:
                    raise AssertionError('a changed or missing file was accepted')
        finally:
            C.DF_CHECKPOINT_SHA256 = pinned
    assert set(pinned) == {'checkpoints/model_120.ckpt.best', 'config.ini'}


def _run_all():
    fails = 0
    tests = [(k, v) for k, v in globals().items() if k.startswith('test_') and callable(v)]
    for name, fn in tests:
        try:
            fn()
            print(f'ok   {name}')
        except Exception as e:                                       # report every failure, then exit non-zero
            fails += 1
            print(f'FAIL {name}: {e!r}')
    print(f'{len(tests) - fails} passed, {fails} failed')
    return fails


if __name__ == '__main__':
    sys.exit(1 if _run_all() else 0)
