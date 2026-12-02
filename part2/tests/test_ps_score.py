"""Unit tests of the PS Part 2 scorer's inputs (src.evaluation.part2_score): measured slices, unmeasured items,
command-line paths. CPU only, synthetic data, no models.

    python -m tests.test_ps_score      or      pytest tests/test_ps_score.py
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.evaluation import part2_score as P  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
IDS = ['t1/a', 't1/b', 't2/c', 't2/d']


def _part(d, source, j, nj, ids, missing=0):
    f = P.part_file(d, source, j, nj)
    f.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'source': source, 'item_id': ids, 'lang': 'hi', 'path': 'x.wav', 'missing': missing, 'hyp': 'h',
                  'cer': 0.1, 'sim': 0.8, 'dur': 2.0}).to_csv(f, index=False)
    return f


def _raises(fn, text):
    try:
        fn()
    except SystemExit as e:
        assert text in str(e), str(e)
        return
    raise AssertionError(f'no SystemExit ({text!r} expected)')


def test_slices_exact_names():
    with tempfile.TemporaryDirectory() as d:
        _part(d, 'final', 0, 1, IDS)
        _part(d, 'final_submitted', 0, 1, IDS)                     # a source whose name starts with "final"
        assert list(P.slice_files(d, 'final')) == [(0, 1)]
        assert len(P.load_details(d, 'final', IDS)) == 4
        assert P.load_details(d, 'zero_shot', IDS) is None          # nothing measured: the caller stops


def test_stale_and_missing_slices_stop():
    with tempfile.TemporaryDirectory() as d:
        _part(d, 'final', 0, 1, IDS)                               # an old single slice ...
        _part(d, 'final', 0, 2, IDS[0::2])                         # ... next to a new set of two
        _part(d, 'final', 1, 2, IDS[1::2])
        _raises(lambda: P.load_details(d, 'final', IDS), 'different slicings')
        P.part_file(d, 'final', 0, 1).unlink()
        assert len(P.load_details(d, 'final', IDS)) == 4            # the complete new set alone is read
        P.part_file(d, 'final', 1, 2).unlink()
        _raises(lambda: P.load_details(d, 'final', IDS), 'slices [1] of 2 are missing')


def test_unmeasured_items_stop_but_missing_outputs_count():
    with tempfile.TemporaryDirectory() as d:
        _part(d, 'final', 0, 1, IDS[:3])                           # measure ran without one item (e.g. other --exclude-team)
        _raises(lambda: P.load_details(d, 'final', IDS), '1 of 4 items were never measured')
        _part(d, 'final', 0, 1, IDS, missing=[0, 0, 1, 0])        # a missing OUTPUT is a measured row with missing = 1
        det = P.load_details(d, 'final', IDS)
        assert det.missing.tolist() == [0, 0, 1, 0]
        _part(d, 'final', 0, 1, IDS + IDS[:1])
        _raises(lambda: P.load_details(d, 'final', IDS), 'measured twice')


def test_user_paths_relative_to_the_callers_folder():
    old = os.environ.get('P2_CALLER_PWD')
    try:
        os.environ['P2_CALLER_PWD'] = '/some/where'
        assert P.user_path('ps') == str(Path('/some/where/ps').resolve())
        assert P.user_path('/abs/items.csv') == '/abs/items.csv'
        del os.environ['P2_CALLER_PWD']
        assert P.user_path('ps') == str((Path.cwd() / 'ps').resolve())
    finally:
        if old is not None:
            os.environ['P2_CALLER_PWD'] = old


def test_aggregate_from_another_folder():
    """aggregate with relative --items / --out, run from the repository root as scripts/run_evaluation.sh does."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        rows = ['item_id,lang,text,enrollment,reference'] + [f'{i},hi,text,e.wav,r.wav' for i in IDS]
        (d / 'items.csv').write_text('\n'.join(rows) + '\n', encoding='utf-8')
        for s in ('real', 'final', 'zero_shot'):
            _part(d / 'ps', s, 0, 1, IDS)
        env = dict(os.environ, P2_CALLER_PWD=str(d))
        r = subprocess.run([sys.executable, '-m', 'src.evaluation.part2_score', 'aggregate', '--items', 'items.csv',
                            '--out', 'ps', '--seed', '0'], cwd=str(REPO), env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-500:]
        pts = pd.read_csv(d / 'ps' / 'points.csv')
        assert set(pts.system) == {'final', 'zero_shot'} and (pts.points > 0).all()
        assert (pts.languages == 1).all() and (pts.languages_missing == 'ta,en').all()   # hi items only: flagged
        assert 'nothing measured in ta,en' in (d / 'ps' / 'REPORT.md').read_text(encoding='utf-8')


def test_answers_join_and_output_lock_layout():
    """The output lock's items CSV (prepare_inputs, local item ids) + released answers -> ITEMS rows keyed by the
    pooled id with the real recording; outputs found as <out-dir>/<team>/<item>.wav and as <safe(id)>.wav."""
    from tests.test_inference import _mock_set
    from src.inference.prepare_inputs import prepare, write_items
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        _mock_set(t / 'released')
        rows, _ = prepare(t / 'released', '8511', team_id='T0001')
        write_items(rows, t / 'outputs' / 'items.csv', t / 'released')
        for ans in (t / 'released', t / 'released' / 'answers'):               # the set, or its answers/ folder
            items = P.read_items(t / 'outputs' / 'items.csv', answers=ans)
            assert [i['item_id'] for i in items] == ['T0001/spkA_E01', 'T0001/spkA_T01', 'T0001/spkB_H01']
            assert items[0]['reference'] == str((t / 'released' / 'answers' / 'spkA_E01.wav').resolve())
            assert Path(items[0]['enrollment']).is_file() and items[2]['lang'] == 'hi'
        P.write_items(items, t / 'ps' / 'items.csv')                            # the `items` stage: relative paths
        assert str(t) not in (t / 'ps' / 'items.csv').read_text(encoding='utf-8')
        back = P.read_items(t / 'ps' / 'items.csv')
        assert [b['reference'] for b in back] == [i['reference'] for i in items]
        out = t / 'outputs' / 'final'
        (out / 'T0001').mkdir(parents=True)
        (out / 'T0001' / 'spkA_E01.wav').write_bytes(b'x')                     # the cli's output-lock layout
        (out / 'T0001_spkA_T01.wav').write_bytes(b'x')                         # the cli's default naming
        paths = P.output_paths(str(out), items)
        assert paths['T0001/spkA_E01'] == str(out / 'T0001' / 'spkA_E01.wav')
        assert paths['T0001/spkA_T01'] == str(out / 'T0001_spkA_T01.wav')
        assert paths['T0001/spkB_H01'] == str(out / 'T0001' / 'spkB_H01.wav')  # missing: its out path
        env = dict(os.environ, P2_CALLER_PWD=str(t))                           # the command line of the stage
        r = subprocess.run([sys.executable, '-m', 'src.evaluation.part2_score', 'items', '--items',
                            'outputs/items.csv', '--answers', 'released', '--out', 'ps/items2.csv'],
                           cwd=str(REPO), env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-500:]
        assert len(P.read_items(t / 'ps' / 'items2.csv')) == 3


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
