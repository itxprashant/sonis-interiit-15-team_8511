"""Unit tests of src.evaluation (CPU only, synthetic data, no models).

    python -m tests.test_evaluation      or      pytest tests/test_evaluation.py
"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from include.cer import cer  # noqa: E402
from include.text import norm_text  # noqa: E402
from src.evaluation import bootstrap as B  # noqa: E402
from src.evaluation import settings as S  # noqa: E402
from src.evaluation.asr import pick_best  # noqa: E402
from src.evaluation.evalset import join_until, ok_sentence, pick_bho_sentences  # noqa: E402
from src.evaluation import part4_metrics as P4  # noqa: E402
from src.evaluation.merge import combine  # noqa: E402
from src.evaluation.report import means_table, paired_table, verdict, voice_gain_table  # noqa: E402
from src.evaluation.score import reference  # noqa: E402
from src.evaluation.segment import cut_spans  # noqa: E402
from src.evaluation.testsets import digit_recall, latin_share  # noqa: E402


# ------------------------------------------------------------------ CER and normalisation
def test_norm_text():
    assert norm_text('  Hello,   WORLD! ') == 'hello world'
    assert norm_text('नमस्ते।  दुनिया') == 'नमस्ते दुनिया'          # danda is punctuation
    assert norm_text('é') == 'é'                         # NFC


def test_cer_values():
    assert cer('abc', 'abc') == 0.0
    assert cer('abcd', 'abed') == 0.25
    assert cer('ab', '') == 1.0
    assert cer('', '') == 0.0 and cer('', 'x') == 1.0
    assert cer('Hello, World', 'hello world') == 0.0                # normalised before CER
    assert abs(cer('abc', 'abcdef') - 1.0) < 1e-12                  # insertions count


def test_reference_bhojpuri_uses_devanagari():
    assert reference({'tgt': 'bho', 'text': 'aaj market', 'text_alt': 'आज मार्केट'}) == 'आज मार्केट'
    assert reference({'tgt': 'bho', 'text': 'आज', 'text_alt': ''}) == 'आज'
    assert reference({'tgt': 'hi', 'text': 'x', 'text_alt': 'y'}) == 'x'


# ------------------------------------------------------------------ bootstrap (PS Appendix A)
def test_worked_example():
    """PS Appendix A worked example: seed 123, facts_and_names, r = 1, n = 10 -> positions 0, 8, 1."""
    d = B.draws(10, 'facts_and_names', seed=123, reps=1)
    assert list(d[0, :3]) == [0, 8, 1]


def test_draw_formula():
    h = int(hashlib.sha256(b'0|bootstrap|m|3|5').hexdigest(), 16) % 7
    assert B.draws(7, 'm', seed=0, reps=3)[2, 5] == h


def test_bootstrap_known_distribution():
    rng = np.random.default_rng(1)
    x = rng.normal(0.5, 1.0, 400)
    mu, lo, hi, n = B.ps_bootstrap({f'k{i:03d}': v for i, v in enumerate(x)}, 'toy', seed=0, reps=1000)
    se = x.std(ddof=1) / np.sqrt(len(x))
    assert n == 400 and abs(mu - x.mean()) < 1e-12
    assert lo < mu < hi
    assert abs((hi - lo) - 2 * 1.96 * se) < 0.25 * 2 * 1.96 * se    # width close to the normal-theory width


def test_bootstrap_deterministic_and_seeded():
    v = {f'i{i}': float(i % 7) for i in range(50)}
    a, b = B.ps_bootstrap(v, 'k', seed=0, reps=200), B.ps_bootstrap(v, 'k', seed=0, reps=200)
    c = B.ps_bootstrap(v, 'k', seed=1, reps=200)
    assert a == b and a[1:3] != c[1:3]
    shuffled = dict(reversed(list(v.items())))                    # input order does not matter (sorted by ID)
    assert B.ps_bootstrap(shuffled, 'k', seed=0, reps=200) == a


def test_paired_vs_unpaired():
    """Paired differences under one key cancel the shared item effect: their CI is much narrower than the
    difference of two independent CIs."""
    rng = np.random.default_rng(2)
    item = rng.normal(0, 1.0, 200)
    a = {f'k{i:03d}': item[i] + 0.1 + rng.normal(0, 0.05) for i in range(200)}
    b = {f'k{i:03d}': item[i] + rng.normal(0, 0.05) for i in range(200)}
    mu, lo, hi, _ = B.ps_bootstrap({k: a[k] - b[k] for k in a}, 'p', seed=0, reps=300)
    assert lo > 0 and abs(mu - 0.1) < 0.02
    _, alo, ahi, _ = B.ps_bootstrap(a, 'p', seed=0, reps=300)
    assert (hi - lo) < 0.2 * (ahi - alo)


def test_lang_mean_bootstrap():
    vals = {'hi': {f'h{i}': 1.0 for i in range(10)}, 'ta': {f't{i}': 2.0 for i in range(10)},
            'en': {f'e{i}': 3.0 for i in range(20)}}
    mu, lo, hi, n = B.ps_bootstrap_lang_mean(vals, lambda t: f'x/{t}', seed=0, reps=50)
    assert mu == lo == hi == 2.0 and n == 40                         # mean of language means, not of items


def test_selection_order():
    ids = [f'id{i}' for i in range(20)]
    pick = B.ps_select(ids, 'part2_items_hi', 5, seed=7)
    key = lambda i: int(hashlib.sha256(f'7|part2_items_hi|{i}'.encode()).hexdigest(), 16)  # noqa: E731
    assert pick == sorted(ids, key=key)[:5]


def test_ci_positions():
    assert B.ci_positions(1000) == (24, 974) and B.ci_positions(200) == (4, 194)


def test_measure_keys():
    assert B.measure_key('sim', 'hi') == 'part2_speaker_similarity/hi'
    assert B.measure_key('cer', 'ta') == 'part2_intelligibility/ta'
    assert B.measure_key('utmos', 'bho') == 'utmos/bho'


# ------------------------------------------------------------------ segmentation
def test_segmentation_cuts_at_silence():
    sr = 16000
    t = np.arange(int(40 * sr)) / sr
    x = 0.5 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    x[int(19.0 * sr):int(19.5 * sr)] = 0.0                          # one pause inside the middle half
    spans = cut_spans(x, sr, 28.0)
    assert len(spans) == 2 and spans[0][0] == 0 and spans[-1][1] == len(x)
    assert all(b - a <= 28 * sr for a, b in spans)
    assert 19.0 * sr <= spans[0][1] <= 19.5 * sr
    assert spans[0][1] == spans[1][0]


def test_segmentation_short_and_very_long():
    sr = 16000
    assert cut_spans(np.ones(10 * sr, np.float32), sr, 28.0) == [(0, 10 * sr)]
    x = np.random.default_rng(0).normal(0, 0.1, 100 * sr).astype(np.float32)
    spans = cut_spans(x, sr, 28.0)
    assert all(b - a <= 28 * sr for a, b in spans) and spans[-1][1] == len(x)
    assert all(spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1))


# ------------------------------------------------------------------ main ASR, eval-set helpers
def test_pick_best():
    c = [{'rank': 1, 'raw': -3.0, 'text': 'a'}, {'rank': 2, 'raw': -2.0, 'text': 'b'},
         {'rank': 3, 'raw': -2.0, 'text': 'c'}]
    assert pick_best(c) == 'b'                                      # highest raw log-prob, tie -> better rank


def test_join_until_and_sentences():
    assert join_until([4, 4, 4, 4]) == [0, 1, 2]                    # 4+.3+4+.3+4 = 12.6 >= 10
    assert join_until([6, 30, 6]) == [0, 2]                         # the 30 s clip would pass 25 s
    assert ok_sentence('एक दो तीन चार पाँच', 'hi')
    assert not ok_sentence('एक दो तीन चार 5', 'hi')
    assert not ok_sentence('एक दो तीन चार market', 'hi') and ok_sentence('one two three four five', 'en')


def test_pick_bho_sentences():
    rows = []
    for s in range(40):
        for c in range(2):
            latin = s % 2 == 0
            rows.append({'pair_id': f'p{s}_{c}', 'clip_id': f'c{s}_{c}', 'speaker': f's{s}',
                         'text': ('aaj ' if latin else 'आज ') + 'हम घर जाइब बाजार से', 'text_alt': 'आज हम घर जाइब बाजार से'})
    dev = pd.DataFrame(rows)
    pick = pick_bho_sentences(dev, set(dev.pair_id), seen=set(), n=10, seed=0)
    assert len(pick) == 10 and pick.speaker.nunique() == 10 and pick.latin.sum() == 5
    assert list(pick.clip_id) == sorted(pick.clip_id)


# ------------------------------------------------------------------ test-set measures
def test_digit_recall_and_latin_share():
    assert digit_recall('call nine eight seven', '987') == 1.0
    assert digit_recall('call nine eight seven', 'nine 8') == 2 / 3
    assert np.isnan(digit_recall('no digits here', '1'))
    assert latin_share('abc') == 1.0 and latin_share('आज') == 0.0
    assert 0 < latin_share('आज market') < 1


# ------------------------------------------------------------------ merge + report aggregation
def toy_details(system, shift, n=15):
    rows = []
    for lang in ('hi', 'ta', 'en', 'bho'):
        for i in range(n):
            src = ('hi', 'ta', 'en')[i % 3]
            rows.append({'system': system, 'key': f'{lang}{i:02d}', 'src': src, 'tgt': lang,
                         'sim': 0.9 + 0.001 * i + shift, 'cer': 0.1 + 0.01 * (i % 4) - shift, 'cer_main': 0.05,
                         'cer_rom': np.nan, 'ecapa': 0.7, 'utmos': 2.5 + shift, 'dur': 3.0})
    return pd.DataFrame(rows)


def test_combine():
    ps = toy_details('final', 0).drop(columns=['cer_main'])
    main = pd.DataFrame({'key': [k for k in ps.key if not k.startswith('en')], 'main_asr': 'm', 'main_hyp': 'h',
                         'cer_main': 0.2})
    d = combine(ps, main, list(reversed(ps.key)))
    assert list(d.key) == list(reversed(ps.key))
    assert (d[d.tgt == 'en'].cer_main == d[d.tgt == 'en'].cer).all()
    assert (d[d.tgt != 'en'].cer_main == 0.2).all()


def test_report_aggregation():
    det = {'final': toy_details('final', 0.01), 'zero_shot': toy_details('zero_shot', 0.0),
           'voice_gain_baseline': toy_details('voice_gain_baseline', 0.0)}
    means = means_table(det, seed=0)
    m = means[(means.system == 'final') & (means.tgt == 'hi') & (means.metric == 'sim')].iloc[0]
    assert abs(m['mean'] - det['final'][det['final'].tgt == 'hi'].sim.mean()) < 1e-12 and m.n == 15
    allrow = means[(means.system == 'final') & (means.tgt == 'hi+ta+en') & (means.metric == 'sim')].iloc[0]
    assert allrow.n == 45
    paired = paired_table(det, [('final', 'zero_shot', 'ps_baseline')], seed=0)
    p = paired[(paired.tgt == 'hi') & (paired.metric == 'sim')].iloc[0]
    assert abs(p['diff'] - 0.01) < 1e-9 and p.verdict == 'better'
    c = paired[(paired.tgt == 'hi') & (paired.metric == 'cer')].iloc[0]
    assert abs(c['diff'] + 0.01) < 1e-9 and c.verdict == 'better'   # lower CER is better
    pp = paired_table(det, [('final', 'zero_shot', 'ps_baseline')], seed=0, by=('src', 'tgt'))
    assert set(zip(pp.src, pp.tgt)) >= {('hi', 'bho'), ('en', 'ta')}
    vg = voice_gain_table(det, 'final', 'voice_gain_baseline', seed=0)
    assert vg.set_index('metric').loc['sim', 'n'] == 15
    assert verdict('cer', 0.01, 0.02) == 'worse' and verdict('sim', -0.01, 0.02) == 'n.s.' and verdict('dur', 1, 2) == ''


# ------------------------------------------------------------------ v4b evaluation of the submitted system (src.evaluation.submitted)
def test_submitted_check_and_diagnosis():
    import tempfile
    from src.evaluation import report as R
    from src.evaluation import submitted as SU
    det = {'final_submitted': toy_details('final_submitted', 0.01),
           'voice_gain_baseline_submitted': toy_details('voice_gain_baseline_submitted', 0.0),
           'zero_shot_submitted': toy_details('zero_shot_submitted', 0.0)}
    items = {k: {'key': k, 'tgt': t, 'src': s, 'speaker': f'spk{int(k[-2:]) % 3}', 'text': f'ref {k}'}
             for k, t, s in zip(det['zero_shot_submitted'].key, det['zero_shot_submitted'].tgt,
                                det['zero_shot_submitted'].src)}
    for d in det.values():
        d['hyp'], d['main_hyp'] = 'h', 'm'
    f = det['final_submitted']
    bad = f.tgt.eq('ta') & f.key.map(lambda k: items[k]['speaker'] == 'spk1')     # one catastrophic enrollee
    f.loc[bad, 'cer'], f.loc[bad, 'dur'] = 0.9, 1.0
    with tempfile.TemporaryDirectory() as tmp:
        comps = [c for c in SU.COMPARISONS if c[0] in det and c[1] in det]       # as report(): absent systems out
        assert comps == [('final_submitted', 'zero_shot_submitted', 'ps_baseline'),
                         ('final_submitted', 'voice_gain_baseline_submitted', 'voice_gain')]
        means, paired = R.means_table(det, 0), R.paired_table(det, comps, 0)
        means.to_csv(f'{tmp}/means_ci.csv', index=False)
        paired.to_csv(f'{tmp}/paired.csv', index=False)
        Path(tmp, 'REPORT.md').write_text(R.markdown(means, paired, pd.DataFrame(), pd.DataFrame(), list(det), 't'))
        assert SU.check(tmp, det) == []
        means.loc[0, 'mean'] += 0.001                                            # a wrong cell is caught
        means.to_csv(f'{tmp}/means_ci.csv', index=False)
        assert len(SU.check(tmp, det)) >= 2
    md = SU.diagnosis(det, items)
    assert '## Tamil CER' in md and '**Enrollee spk1**' in md
    assert md.count('  - reference: ref ta') == 5
    assert 'zero_shot_submitted' in md                                           # the PS baseline is in the diagnosis


def test_denoised_enrollment_lookup():
    """Extra speaker-similarity reference: <sha256[:16] of the ORIGINAL enrollment>.wav in P2_EVAL_DENOISED_DIR."""
    import hashlib
    import tempfile
    from src.evaluation import score as SC
    from src.evaluation import settings as S
    saved = S.DENOISED_DIR
    with tempfile.TemporaryDirectory() as d:
        e = Path(d) / 'enroll.wav'
        e.write_bytes(b'original enrollment bytes')
        try:
            S.DENOISED_DIR = None
            assert SC.denoised_enrollment(e) is None                              # not configured: no extra column
            S.DENOISED_DIR = Path(d) / 'den'
            S.DENOISED_DIR.mkdir()
            assert SC.denoised_enrollment(e) is None                              # configured, file absent
            p = S.DENOISED_DIR / f"{hashlib.sha256(e.read_bytes()).hexdigest()[:16]}.wav"
            p.write_bytes(b'x')
            assert SC.denoised_enrollment(e) == p
        finally:
            S.DENOISED_DIR = saved
    assert {'sim_den', 'ecapa_den'} <= set(S.METRICS) and {'sim_den', 'ecapa_den'} <= S.HIGHER_IS_BETTER


# ------------------------------------------------------------------ PS Part 2 measures (src.evaluation.part2_score)
def test_part2_ratio_worked_example():
    """PS p.23: Hindi CER 10.5 % vs real 5.0 % -> 0.895 / 0.950 = 0.94; ratios 0.94, 0.90, 0.98 -> 1.5 x 0.94 = 1.41."""
    from src.evaluation import part2_score as P
    assert abs(P.ratio(0.105, 0.050, 'cer') - 0.895 / 0.950) < 1e-12
    assert round(P.ratio(0.105, 0.050, 'cer'), 2) == 0.94
    assert abs(P.points([0.94, 0.90, 0.98], 'cer') - 1.41) < 1e-9
    assert P.ratio(0.97, 0.95, 'sim') == 1.0                       # "at most 2": the ratio is capped at 1
    assert abs(P.ratio(0.90, 0.95, 'sim') - 0.90 / 0.95) < 1e-12
    assert P.points([1.0, 1.0, 1.0], 'sim') == 2.0
    assert P.ratio(0.10, 0.05, 'cer') < 1 and P.ratio(0.01, 0.05, 'cer') == 1.0   # better than real: capped
    assert P.ratio(1.4, 0.05, 'cer') == 0.0                        # CER > 1: kept at 0


def test_part2_reference_not_positive_uses_own_value():
    """GL p.8 / PS p.23: a reference value <= 0 is replaced by our own value, kept between 0 and 1."""
    from src.evaluation import part2_score as P
    assert P.ratio(0.3, -0.1, 'sim') == 0.3 and P.ratio(0.3, 0.0, 'sim') == 0.3
    assert P.ratio(-0.2, -0.1, 'sim') == 0.0 and P.ratio(1.5, 0.0, 'sim') == 1.0
    assert abs(P.ratio(0.2, 1.0, 'cer') - 0.8) < 1e-12            # 1 - real CER = 0 -> own 1 - CER
    assert abs(P.ratio(0.2, 1.3, 'cer') - 0.8) < 1e-12
    assert P.ratio(1.2, 1.3, 'cer') == 0.0
    r = P.ratio(np.array([0.5, 0.5, 0.5]), np.array([1.0, 0.0, -1.0]), 'sim')    # element-wise on replicates
    assert list(r) == [0.5, 0.5, 0.5]
    m = P.language_measure({'t/a': 0.4, 't/b': 0.6}, {'t/a': -0.2, 't/b': 0.1}, 'sim', 'hi', seed=0, reps=50)
    assert m['ref_replaced'] and abs(m['ratio'] - 0.5) < 1e-12


def test_part2_bootstrap_is_appendix_a():
    """Draws with the key part2_<measure>/<lang>, items sorted by UTF-8 ID, both averages recomputed per replicate,
    then the capped ratio; CI = sorted values at 24 / 974."""
    from src.evaluation import part2_score as P
    ids = ['b/2', 'a/10', 'a/9', 'c/1', 'a/1', 'b/1', 'B/1']
    own = {k: 0.05 * i for i, k in enumerate(ids)}
    ref = {k: 0.02 + 0.01 * i for i, k in enumerate(ids)}
    m = P.language_measure(own, ref, 'cer', 'ta', seed=7, reps=1000)
    assert m['key'] == 'part2_intelligibility/ta' and m['n'] == 7
    order = sorted(ids, key=lambda k: k.encode('utf-8'))
    assert order[0] == 'B/1' and order[1] == 'a/1' and order[2] == 'a/10'   # byte order: upper case first, 10 < 9
    for r in (1, 2, 1000):
        pos = [int(hashlib.sha256(f'7|bootstrap|part2_intelligibility/ta|{r}|{j}'.encode()).hexdigest(), 16) % 7
               for j in range(7)]
        o = np.mean([own[order[p]] for p in pos])
        f = np.mean([ref[order[p]] for p in pos])
        want = min(1.0, max(0.0, (1 - o) / (1 - f)))
        assert abs(m['rep_ratio'][r - 1] - want) < 1e-12
    srt = np.sort(m['rep_ratio'])
    assert (m['ratio_lo'], m['ratio_hi']) == (srt[24], srt[974])
    assert abs(m['ratio'] - P.ratio(np.mean(list(own.values())), np.mean(list(ref.values())), 'cer')) < 1e-12
    again = P.language_measure(dict(reversed(list(own.items()))), ref, 'cer', 'ta', seed=7, reps=1000)
    assert np.array_equal(again['rep_ratio'], m['rep_ratio'])                 # input order does not matter
    other = P.language_measure(own, ref, 'cer', 'ta', seed=8, reps=1000)
    assert not np.array_equal(other['rep_ratio'], m['rep_ratio'])             # the seed changes the draws


def test_part2_identical_draws_for_system_and_baseline():
    from src.evaluation import part2_score as P
    rng = np.random.default_rng(3)
    ids = [f'x/{i}' for i in range(30)]
    own = {k: float(v) for k, v in zip(ids, rng.uniform(0.6, 0.9, 30))}
    ref = {k: float(v) for k, v in zip(ids, rng.uniform(0.85, 0.95, 30))}
    same = P.language_measure(own, ref, 'sim', 'en', seed=1, reps=1000, base=dict(own))
    assert np.all(same['rep_diff'] == 0) and same['diff_lo'] == 0 and same['diff_hi'] == 0
    lower = {k: v - 0.05 for k, v in own.items()}
    m = P.language_measure(own, ref, 'sim', 'en', seed=1, reps=1000, base=lower)
    assert m['diff_lo'] > 0                                       # a constant per-item shift is never crossed
    alone = P.language_measure(lower, ref, 'sim', 'en', seed=1, reps=1000)
    assert np.allclose(alone['rep_ratio'], m['rep_ratio_base'])  # the baseline sees exactly the system's draws


def _part2_tables():
    rng = np.random.default_rng(11)
    items, rows = [], {'real': [], 'final': [], 'zero_shot': []}
    for lang in ('hi', 'ta', 'en'):
        for i in range(8):
            iid = f'team{i % 2}/{lang}_{i}'
            items.append({'item_id': iid, 'lang': lang})
            for s, (sim, c) in {'real': (0.90, 0.05), 'final': (0.85, 0.10), 'zero_shot': (0.88, 0.12)}.items():
                rows[s].append({'item_id': iid, 'lang': lang, 'missing': 0, 'sim': sim + rng.normal(0, 0.02),
                                'cer': max(0.0, c + rng.normal(0, 0.03))})
    det = {s: pd.DataFrame(r) for s, r in rows.items()}
    return items, det


def test_part2_aggregate_points_and_missing_rule():
    from src.evaluation import part2_score as P
    items, det = _part2_tables()
    mrows, prows = P.aggregate_tables(items, det, ['final', 'zero_shot'], 'zero_shot', seed=0, reps=200)
    pts = {(p['system'], p['measure']): p for p in prows}
    f = pts[('final', 'speaker_similarity')]
    langs = [m for m in mrows if m['system'] == 'final' and m['kind'] == 'sim']
    assert len(langs) == 3 and f['languages'] == 3 and f['n_items'] == 24 and f['complete']
    assert abs(f['points'] - 2 * np.mean([m['ratio'] for m in langs])) < 1e-12
    assert f['lo'] <= f['points'] <= f['hi'] and f['baseline'] == 'zero_shot'
    z = pts[('zero_shot', 'speaker_similarity')]
    assert abs(f['baseline_points_measured'] - z['points']) < 1e-12 and z['baseline'] == ''
    assert abs(f['diff'] - (f['points'] - z['points'])) < 1e-12
    i = pts[('final', 'intelligibility')]
    li = [m for m in mrows if m['system'] == 'final' and m['kind'] == 'cer']
    for m in li:
        sub = det['final'][det['final'].lang == m['lang']]
        rs = det['real'][det['real'].lang == m['lang']]
        assert abs(m['ratio'] - min(1.0, (1 - sub.cer.mean()) / (1 - rs.cer.mean()))) < 1e-12
    assert abs(i['points'] - 1.5 * np.mean([m['ratio'] for m in li])) < 1e-12
    # one missing output of the system: the whole part scores 0; measures still shown on the remaining items
    det['final'].loc[0, 'missing'] = 1
    _, prows = P.aggregate_tables(items, det, ['final'], 'zero_shot', seed=0, reps=200)
    for p in prows:
        assert p['points'] == 0.0 and not p['complete'] and p['n_missing_outputs'] == 1 and p['n_items'] == 23
        assert p['points_measured'] > 0


def test_part2_items_and_output_paths():
    import tempfile
    from src.evaluation import part2_score as P
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / 'items.csv').write_text('item_id,lang,text,enrollment,reference\n'
                                     't9/x2,hi,नमस्ते,in/e.wav,ans/r2.wav\n'
                                     't1/x1,ta,வணக்கம்,in/e1.wav,/abs/r1.wav\n'
                                     'own/x3,en,hello,in/e3.wav,ans/r3.wav\n', encoding='utf-8')
        items = P.read_items(d / 'items.csv', exclude_team='own')
        assert [it['item_id'] for it in items] == ['t1/x1', 't9/x2']             # own team dropped, sorted
        assert items[1]['enrollment'] == str((d / 'in' / 'e.wav').resolve()) and items[0]['reference'] == '/abs/r1.wav'
        folder = P.output_paths(str(d / 'out'), items)
        assert folder['t1/x1'] == str(d / 'out' / 't1_x1.wav')                 # the CLI's safe(key) naming
        (d / 'm.csv').write_text('key,out\nt1/x1,o/a.wav\n', encoding='utf-8')
        m = P.output_paths(str(d / 'm.csv'), items)
        assert m['t1/x1'] == str((d / 'o' / 'a.wav').resolve()) and m['t9/x2'] == ''
        assert P.parse_systems(['final=a', 'zero_shot=b=c']) == {'final': 'a', 'zero_shot': 'b=c'}


# ------------------------------------------------------------------ Part 4 evaluator runner (pure parts)
def _p4_items():
    raw = pd.DataFrame({'key': ['b|hi>ta|01', 'a|en>hi|00', 'c|ta>bho|02', 'a|en>ta|03'],
                        'lang': ['ta', 'hi', 'bho', 'ta'], 'text': ['t1', 't0', 't2', 't3'],
                        'enrollment': ['/e/b.wav', '/e/a.wav', '/e/c.wav', '/e/a.wav'], 'utmos': [2.5, 3.0, 1.0, None]})
    return P4.build_items(raw, 'sysA', audio_dir='/out')


def test_part4_build_items():
    it = _p4_items()
    assert list(it.key) == ['a|en>hi|00', 'a|en>ta|03', 'b|hi>ta|01']          # bho dropped, UTF-8 key order
    assert list(it.clip_id) == ['a_en_hi_00__sysA', 'a_en_ta_03__sysA', 'b_hi_ta_01__sysA']
    assert it.path[0] == '/out/a_en_hi_00.wav' and list(it.language) == ['Hindi', 'Tamil', 'Tamil']
    assert P4.safe('x|en>hi|00') == 'x_en_hi_00'


def test_part4_slices_and_manifests():
    it = _p4_items()
    parts = [P4.slice_items(it, j, 2) for j in range(2)]
    assert sorted(sum((list(p.clip_id) for p in parts), [])) == sorted(it.clip_id)   # a partition
    man, conv, aux = P4.manifests(it)
    assert list(man.columns) == ['clip_id', 'audio_path', 'language', 'text', 'reference_audio_path', 'target_word',
                                 'contrast']                                       # the Part 4 contract
    assert man.reference_audio_path[0] == '/e/a.wav' and list(conv.language) == ['hi', 'ta', 'ta']
    assert set(aux) == {'utmos2/a_en_hi_00__sysA', 'utmos2/b_hi_ta_01__sysA'}      # no aux for a missing UTMOSv2
    try:
        P4.slice_items(it, 2, 2)
        raise AssertionError('slice index out of range accepted')
    except ValueError:
        pass


def test_part4_merge():
    it = _p4_items()
    ids = list(it.clip_id)
    scores = {'nat_e31_raw': pd.DataFrame({'clip_id': ids, 'criterion': 'naturalness', 'score': [4.0, 3.0, 2.0]}),
              'pron_ta_optionc': pd.DataFrame({'clip_id': ids[1:], 'score': [0.5, 0.25]}),
              'delivery': pd.DataFrame({'clip_id': ids, 'articulation_rate': [5.0, 6.0, 7.0],
                                        'pace_label': ['normal', 'fast', 'normal'], 'prosody_ok': [1, 0, 1]}),
              'conversational': pd.DataFrame({'clip_id': ids, 'wpm': [1, 2, 3], 'conversational': [0.1, 0.2, None]})}
    ex = pd.DataFrame({'clip_id': ids, 'p_same': [0.95, 0.5, 0.7], 'verdict': ['same', 'uncertain', 'probably']})
    d = P4.derived(P4.merge_measures(it, scores, ex))
    assert 'path' not in d and 'enroll' not in d                                   # no audio paths in results
    assert list(d.nat_e31_raw) == [4.0, 3.0, 2.0] and np.isnan(d.pron_ta_optionc[0])
    assert list(d.del_normal_share) == [1.0, 0.0, 1.0] and list(d.spk_same_share) == [1.0, 0.0, 1.0]
    assert np.isnan(d.conv_conversational[2]) and d.del_articulation_rate[1] == 6.0


def test_part4_summary_paired():
    keys = [f'k{i:02d}' for i in range(12)]
    a = pd.DataFrame({'key': keys, 'tgt': ['hi'] * 12, 'nat_e31_raw': np.arange(12.0)})
    b = a.assign(nat_e31_raw=a.nat_e31_raw + 1.0)                                  # b = a + 1 on every item
    t = P4.summary_rows({'A': a, 'B': b}, ['A', 'B'], ['A'], seed=0)
    rb = t[(t.system == 'B') & (t.measure == 'nat_e31_raw')].iloc[0]
    assert rb.n == 12 and abs(rb['mean'] - 6.5) < 1e-12
    assert rb.d_vs_A == 1.0 and rb.d_vs_A_lo == 1.0 and rb.d_vs_A_hi == 1.0         # constant difference: CI = point
    m, lo, hi, n = B.ps_bootstrap(dict(zip(keys, b.nat_e31_raw)), B.measure_key('part4_nat_e31_raw', 'hi'), 0)
    assert (m, lo, hi, n) == (rb['mean'], rb.ci_lo, rb.ci_hi, rb.n)                # bootstrap.py, key part4_<m>/<lang>
    md = P4.summary_markdown(t, ['A', 'B'], ['A'])
    assert '**+1.000 [+1.000, +1.000] better**' in md and 'not human MOS' in md
    md = P4.summary_markdown(t, ['A', 'B'], ['A'], headline=('B', 'A'))
    assert md.index('## Headline: `B` vs `A`') < md.index('## Naturalness e31_raw')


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
