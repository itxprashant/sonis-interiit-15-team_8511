"""Unit tests of include/: the PS text normalisation and CER, keys and seeds, seed_everything, the audio helpers and
the configuration (systems, pinned revisions, locations from the environment).

    python -m tests.test_include
"""
import importlib
import os
import random
import re
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

import tests  # noqa: F401
from include import audio as A
from include import config as C
from include.cer import cer, edit_distance
from include.seeding import seed_everything
from include.text import norm_text, safe, seed_for

REV = re.compile(r'^[0-9a-f]{40}$')


def test_ps_normalisation():
    assert norm_text('  Hello,  WORLD!! ') == 'hello world'
    assert norm_text('नमस्ते। आप कैसे हैं?') == 'नमस्ते आप कैसे हैं'
    assert norm_text('é') == 'é'                                   # NFC
    assert norm_text('a\t\n b') == 'a b'


def test_cer():
    assert edit_distance('kitten', 'sitting') == 3
    assert cer('abc', 'abc') == 0.0
    assert cer('Hello, world', 'hello world') == 0.0                        # normalised before scoring
    assert abs(cer('abcd', 'abxd') - 0.25) < 1e-12
    assert cer('', '') == 0.0 and cer('...', 'x') == 1.0
    assert cer('ab', 'abcd') == 1.0                                         # insertions count


def test_keys_and_seeds():
    assert safe('hi|longest|02|a:b c') == 'hi_longest_02_a_b_c'
    assert safe('x/y\\z') == 'x_y_z'
    assert seed_for('k') == seed_for('k') and seed_for('k') != seed_for('k2')
    import hashlib
    assert seed_for('abc') == int(hashlib.sha1(b'42|abc').hexdigest()[:8], 16)
    assert 0 <= seed_for('abc') < 2 ** 32


def test_seed_everything_repeatable():
    import torch
    seed_everything(123)
    a = (random.random(), np.random.rand(3), torch.rand(3))
    seed_everything(123)
    b = (random.random(), np.random.rand(3), torch.rand(3))
    assert a[0] == b[0] and np.array_equal(a[1], b[1]) and torch.equal(a[2], b[2])
    seed_everything(124)
    assert random.random() != a[0]
    assert os.environ['PYTHONHASHSEED'] == '124'


def test_audio_helpers():
    x = 0.3 * np.sin(np.linspace(0, 200 * np.pi, C.SR)).astype(np.float32)
    assert abs(np.abs(A.peak(x)).max() - C.PEAK) < 1e-5
    assert len(A.GAP) == int(0.3 * C.SR) and not A.GAP.any()
    j = A.concat_with_gaps([x, x])
    assert len(j) == 2 * len(x) + len(A.GAP)
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / 'x.wav'
        A.write_pcm16(p, x)
        y, sr = sf.read(str(p), dtype='float32')
        assert sr == C.SR and np.array_equal(y, A.pcm16(x))                # in-memory = file round trip
        z = A.load24(p)
        assert abs(np.abs(z).max() - C.PEAK) < 1e-4 and len(z) == len(x)
        st = np.stack([x, x], 1)
        sf.write(str(Path(t) / 's.wav'), st, 16000)
        m, sr2 = A.read_mono(Path(t) / 's.wav')
        assert sr2 == 16000 and m.ndim == 1
    assert np.abs(A.pcm16(x) - x).max() < 1 / 32767 + 1e-6


def test_config():
    assert set(C.SYSTEMS) == {'final', 'voice_gain_baseline'}
    for s in C.SYSTEMS.values():
        assert set(s) == {'omnivoice', 'seedvc', 'bank'}
    assert C.SYSTEMS['final']['seedvc'] != C.SYSTEMS['voice_gain_baseline']['seedvc']
    assert C.SYSTEMS['final']['bank'] == C.BANK_DIR and C.SYSTEMS['voice_gain_baseline']['bank'] == C.VG_BANK_DIR
    assert C.BANK_DIR != C.VG_BANK_DIR                                     # each system has its own donor bank
    for name, (repo, rev, _files, _lic) in C.HF.items():
        assert REV.match(rev), name
    assert REV.match(C.SEEDVC_CODE_COMMIT)
    assert C.PAUSE == {'major': 0.25, 'minor': 0.15, 'word': 0.075} and C.MAX_SEC == 10.0
    assert C.PART_MAX_S == 7.5 and C.GAP_S == 0.3 and C.ADAPTER_BETA == 0.75 and C.NUM_STEP == 32
    assert C.JOIN_HEAD_S == 0.06 and C.JOIN_TAIL_S == 0.1 and C.JOIN_MAX_PAUSE_S == 0.3
    assert C.ALIGN_MAX_GAIN_DB == 4.0 and C.ALIGN_MAX_EQ_DB == 3.0
    old = {k: os.environ.get(k) for k in ('P2_LARGE_DIR', 'P2_SEED')}
    try:
        os.environ['P2_LARGE_DIR'], os.environ['P2_SEED'] = '/tmp/large_x', '7'
        c2 = importlib.reload(C)
        assert c2.BANK_DIR == Path('/tmp/large_x/bank') and c2.SEED == 7
        assert c2.SYSTEMS['voice_gain_baseline']['bank'] == Path('/tmp/large_x/bank_voice_gain_baseline')
        assert c2.SYSTEMS['final']['omnivoice'] == Path('/tmp/large_x/weights/omnivoice_lora')
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        importlib.reload(C)


if __name__ == '__main__':
    tests_ = [(n, f) for n, f in list(globals().items()) if n.startswith('test_') and callable(f)]
    for n, f in tests_:
        f()
        print('ok', n)
    print(f'ALL PASS ({len(tests_)} tests)')
