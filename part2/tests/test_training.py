"""Unit tests of the training pipeline (CPU only; no model files, no datasets: tiny synthetic tables).

Covered: clip selection filters and language balance, the Latin-English alt-text rules, the Bhojpuri manifest join on
SHA-256 (speaker key, dev speakers, caps, the system switch), the donor-bank candidate rules, selection and the
row-by-row bank comparison, the cleaning union and hour-balanced sharding, prompt shards, the CER filter (NaN kept),
map building and long-target part filtering, the clean-map lookups, pair building on a toy token table (layout
probabilities, fallbacks, script choice, long-target fraction), the Seed-VC manifest loading / repeats, the GOP
recogniser's text handling, and parsing of every shipped training config.

    python -m tests.test_training          (prints ALL PASS)      or      pytest tests/test_training.py
"""
import json
import os
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training import settings as S  # noqa: E402
from src.training import common as CM  # noqa: E402


# ---------------------------------------------------------------------------------------------- selection
def census_rows():
    rows = []
    for lang, ds in (('hi', 'indicvoices'), ('ta', 'indicvoices'), ('en', 'svarah')):
        for s in range(60):
            for i in range(5):
                rows.append({'clip_id': f'{ds}|{lang}|f|{s}|{i}', 'dataset': ds, 'lang': lang, 'speaker': f'{lang}{s}',
                             'duration': 3.0 + i, 'text': f'{lang} text {s} {i}', 'transcribed': True,
                             'quality': 'good', 'snr': None, 'c50': None, 'gender': 'female'})
    return pd.DataFrame(rows)


def test_quality_filter():
    from src.training.data.select_clips import quality_ok
    df = pd.DataFrame({'dataset': ['indicvoices', 'indicvoices', 'indicvoices_r', 'indicvoices_r', 'kathbath'],
                       'quality': ['Rejected', 'ok', '0.05', '0.2', None],
                       'snr': [None, None, 30.0, 30.0, None], 'c50': [None, None, 30.0, 30.0, None]})
    assert quality_ok(df).tolist() == [False, True, True, False, True]
    df2 = df.assign(snr=[None, None, 20.0, 30.0, None])
    assert not quality_ok(df2).tolist()[2]                               # SNR < 25 dropped


def test_eligible_and_select():
    from src.training.data.select_clips import eligible, select
    df = census_rows()
    df.loc[0, 'text'] = 'Held Out, sentence!'
    df = pd.concat([df, pd.DataFrame([{'clip_id': 'indictts_english|en|x|0|0', 'dataset': 'indictts_english',
                                       'lang': 'en', 'speaker': 'ittse_tamilmale', 'duration': 4.0, 'text': 'x',
                                       'transcribed': True, 'quality': None, 'snr': None, 'c50': None}])])
    e = eligible(df, {CM.norm_text('held out sentence')})
    assert df.clip_id.iloc[0] not in set(e.clip_id)                       # held-out text removed
    assert 'ittse_tamilmale' not in set(e.speaker)                        # evaluation artist removed
    omni, vc, dev = select(df, 800, 1200, 0)
    assert set(dev.speaker).isdisjoint(set(omni.speaker)) and set(dev.speaker).isdisjoint(set(vc.speaker))
    assert omni.duration.between(2, 15).all() and (omni.groupby('speaker').size() <= 150).all()
    o2, v2, d2 = select(df, 800, 1200, 0)
    assert o2.clip_id.tolist() == omni.clip_id.tolist()                   # seeded: identical


def test_temperature_balance():
    h = pd.Series({'hi': 900.0, 'ta': 400.0, 'en': 16.0})
    t = CM.temperature_targets(h, 800, 0.5)
    assert t['en'] == 16.0 and t['hi'] <= 800 and t['hi'] > t['ta']
    assert abs(t.sum() - min(h.sum(), 2400)) > -1e-9


def test_reps():
    rng = random.Random(0)
    n = [CM.reps(0.25, rng) for _ in range(20000)]
    assert set(n) <= {0, 1} and abs(np.mean(n) - 0.25) < 0.02
    assert all(CM.reps(3.0, rng) == 3 for _ in range(10))


# ---------------------------------------------------------------------------------------------- alt text
def test_alt_text_rules():
    from src.training.data import alt_text as A
    assert A.sound_ok('शॉपिंग', 'shopping')
    assert A.sound_ok('कंप्यूटर', 'computer')
    assert not A.sound_ok('पूरा', 'inhaling')                             # p vs vowel: rejected
    assert A.sound_ok('மேடம்', 'madam')
    assert A.latin_class('city') == 'S' and A.latin_class('cat') == 'K' and A.latin_class('unit') == 'VY'
    assert A.clean('यह <noise> {x} एक -- घर') == 'यह एक घर'
    assert A.norm('यह, एक [breathing] घर।') == 'यह एक घर'
    assert 'breathing' in A.FIXED_TAGS


# ---------------------------------------------------------------------------------------------- Bhojpuri manifest
def vaani_index():
    rows = []
    for f in range(2):
        for i in range(10):
            spk = f'IISc_VaaniProject_S_Bihar_Patna_{100 + i % 5}_9_G_0_{i}.wav'
            rows.append({'parquet': f'vaani/audio/Bhojpuri/train-0000{f}-of-00002.parquet', 'rg': i // 4,
                         'idx': i % 4, 'source_row': i, 'file': spk, 'duration': 2.5 + i,
                         'speakerID': f'SP{100 + i % 5}' if i % 2 else 'NA', 'gender': 'Female',
                         'audio_sha256': f'{f}{i:063d}'})
    rows.append(dict(rows[0], parquet='vaani/audio/Bhojpuri/train-00001-of-00002.parquet', source_row=50))  # dup hash
    return pd.DataFrame(rows)


def test_bho_join_on_sha():
    from src.training.data import bho_manifest as B
    ix = B.load_index(vaani_index())
    assert ix.audio_sha256.is_unique
    assert ix[ix.audio_sha256 == f'0{0:063d}'].parquet.iloc[0].endswith('00000-of-00002.parquet')   # first row wins
    assert B.check_speakers(ix)
    assert ix.spk_derived.iloc[0] == 'Bihar_Patna_100'
    full = pd.DataFrame({'pair_id': [f'clip_{k}' for k in range(6)], 'audio_sha256': ix.audio_sha256.iloc[:6].tolist(),
                         'transcript': ['a b', 'c area', 'e', 'f', 'g', 'h'],
                         'transcript_before_romanization': ['a b', 'c एरिया', 'e', 'f', 'g', 'h'],
                         'gender': ['Male'] * 6})
    j = B.joined(full, ix)
    df = B.to_census(j, 'final')
    assert df.text_alt.tolist()[:2] == ['', 'c एरिया']                     # alt only where romanization changed it
    assert df.gender.eq('female').all()                                  # gender from Vaani, not the manifest
    assert df.clip_id.iloc[0] == 'vaani|bho|train-00000-of-00002|0|0'
    base = B.to_census(j, 'voice_gain_baseline')
    assert (base.text_alt == '').all()
    try:
        B.joined(pd.DataFrame({'pair_id': ['x'], 'audio_sha256': ['f' * 64], 'transcript': ['t']}), ix)
        raise AssertionError('missing hash must fail')
    except SystemExit:
        pass
    dev = B.pick_dev(j, n=2)
    assert len(dev) <= 2 and dev == B.pick_dev(j, n=2)
    omni, vc, d, dall = B.split(df, dev, np.random.default_rng(0))
    assert set(omni.speaker).isdisjoint({'vaani_bho:' + s for s in dev})
    assert omni.duration.between(2, 15).all() and vc.duration.between(1.5, 15).all()


def test_system_switch():
    assert S.PART1_SOURCE['final'] == 'pipeline_manifest_full.csv'
    assert S.PART1_SOURCE['voice_gain_baseline'] == 'baseline_pipeline_manifest.csv'
    assert S.system_root('final').name == 'final' and S.system_root('voice_gain_baseline').parent == S.TRAINING
    try:
        S.system_root('other')
        raise AssertionError
    except SystemExit:
        pass


# ---------------------------------------------------------------------------------------------- donor bank
def pool_rows():
    rows = []
    for lang, ds, reg in (('hi', 'indicvoices', 'bihar'), ('ta', 'indicvoices', 'kerala'), ('en', 'svarah', '')):
        for s in range(3):
            for i in range(5):
                rows.append({'clip_id': f'{ds}|{lang}|f|{s}|{i}', 'speaker': f'{lang}_{s}', 'lang': lang, 'dataset': ds,
                             'duration': 3.0 + (i % 3), 'gender': 'male' if s % 2 else 'female', 'text': f' t{i} ',
                             'snr': float(i) if ds == 'indicvoices' else None, 'parquet': 'p', 'rg': 0, 'idx': i,
                             'audio_col': 'a'})
    return pd.DataFrame(rows)


def test_bank_candidates():
    from src.training.bank import candidates as CA
    omni = pool_rows()
    regions = {('indicvoices', f'hi_{s}'): 'bihar' for s in range(3)} | \
              {('indicvoices', f'ta_{s}'): 'kerala' for s in range(3)}
    pool = CA.candidate_pool(omni, {'hi_2'}, regions)
    assert set(pool.lang) == {'hi', 'en'}                                # ta speakers not native (kerala) -> out
    assert 'hi_2' not in set(pool.speaker)                               # dev speaker out
    cand = CA.build_candidates(pool)
    r = cand[cand.speaker == 'hi_0'].iloc[0]
    assert r.sec <= 10 and r.sec >= 6 and list(r.clips)[0].endswith('|4')   # highest SNR first
    assert set(r.alt_clips).isdisjoint(set(r.clips))
    assert CA.norm_region('Uttar Pradesh') == 'uttarpradesh'
    e, th = CA.eer(np.array([0.9, 0.8, 0.7]), np.array([0.1, 0.2, 0.75]))
    assert 0 <= e <= 0.5


def test_bank_select_and_compare():
    from src.training.bank import bank as B
    for system in ('final', 'voice_gain_baseline'):                     # one bank per system, under its own root
        assert B.bank_dir(system) == S.system_root(system) / 'bank'
    from src.training.pairs import prompts as PR
    assert PR.paths('voice_gain_baseline')[2] == B.bank_dir('voice_gain_baseline')   # prompts use the system's bank
    from tools.check_bank_match import compare_rows
    rng = np.random.default_rng(0)
    cand = pd.DataFrame({'speaker': [f's{i}' for i in range(40)], 'lang': ['hi'] * 20 + ['bho'] * 20,
                         'gender': (['f', 'm'] * 20), 'utmos': rng.uniform(1, 4, 40)})
    emb = rng.normal(size=(40, 8)).astype(np.float32)
    bank, bemb, _ = B.select(cand, emb, per_gender=4, floor=0.3)
    assert len(bank) == 16 and bemb.shape == (16, 8)                    # 4 per language x gender
    for (lang, g), grp in cand.groupby(['lang', 'gender']):
        thr = np.quantile(grp.utmos, 0.3)
        assert (bank[(bank.lang == lang) & (bank.gender == g)].utmos >= thr).all()
    b2, _, _ = B.select(cand, emb, per_gender=4, floor=0.3)
    assert b2.speaker.tolist() == bank.speaker.tolist()                   # deterministic
    rows = pd.DataFrame({'speaker': ['a', 'b'], 'lang': ['hi', 'bho'], 'gender': ['f', 'm'], 'dataset': ['iv', 'vaani'],
                         'clips': [np.array(['c1', 'c2']), np.array(['c3'])], 'alt_clips': [np.array(['c4']), None],
                         'texts': [np.array(['x', 'y']), np.array(['z'])], 'durs': [np.array([3.0, 4.0]), np.array([6.5])],
                         'sec': [7.0, 6.5], 'texts_alt': [np.array(['', '']), np.array(['zz'])]})
    same = rows.copy()
    same['clips'] = [['c1', 'c2'], ['c3']]
    assert compare_rows(rows, same) == {'missing': [], 'diff': []}
    other = same.copy()
    other.loc[0, 'gender'] = 'm'
    assert compare_rows(rows, other)['diff'] == [('a', 'hi', 'gender')]
    assert compare_rows(rows, same.iloc[:1])['missing'] == [('b', 'bho')]
    bc, _ = B.bho_candidates(pd.DataFrame({'clip_id': [f'c{i}' for i in range(4)], 'lang': 'bho', 'speaker': 'v1',
                                           'duration': [3.0, 4.0, 5.0, 9.0], 'gender': 'female',
                                           'text': 't', 'text_alt': ''}), '/x')
    assert len(bc) == 1 and bc.sec.iloc[0] <= 10 and bc.sec.iloc[0] >= 6


# ---------------------------------------------------------------------------------------------- cleaning
def test_union_and_shards():
    from src.training.cleaning.union import assign_shards, union
    a = pd.DataFrame({'clip_id': ['x', 'y'], 'dataset': 'd', 'lang': 'hi', 'parquet': ['p1', 'p1'], 'rg': [0, 1],
                      'idx': [0, 0], 'audio_col': 'a', 'duration': [10.0, 20.0], 'text': 't'})
    b = a.copy()
    b.loc[1, 'clip_id'] = 'z'
    u = union([(a, 'omni'), (b, 'vc')])
    assert len(u) == 3 and u.set_index('clip_id').roles['x'] == 'omni,vc' and u.set_index('clip_id').roles['y'] == 'omni'
    rng = np.random.default_rng(0)
    big = pd.DataFrame({'parquet': [f'p{i % 7}' for i in range(400)], 'rg': [i % 13 for i in range(400)],
                        'duration': rng.uniform(1, 15, 400)})
    sh, load = assign_shards(big, 5)
    blocks = big.assign(s=sh).groupby(['parquet', 'rg']).s.nunique()
    assert (blocks == 1).all()                                           # whole row groups per shard
    assert max(load) - min(load) <= big.groupby(['parquet', 'rg']).duration.sum().max()


def test_prompt_shards():
    from src.training.cleaning.prompt_shards import prompt_shards
    p = pd.DataFrame({'wav': [f'/w/{i}.wav' for i in range(10)], 'layout': ['real', 'mix', 'nat', 'xl', 'nat'] * 2})
    sh = prompt_shards(p, 3)
    allw = [w for d in sh.values() for w in d.wav]
    assert len(allw) == 8 and not any(w in ('/w/1.wav', '/w/6.wav') for w in allw)
    assert sh[0].wav.tolist() == ['/w/0.wav', '/w/4.wav', '/w/8.wav'] and len(sh[0].safe.iloc[0]) == 20


def test_cleaned_rows_skip_vc_only():
    from src.training.cleaning.export import cleaned_rows
    d = pd.DataFrame({'roles': ['vc', 'vc', 'omni,vc', 'vc'], 'lang': ['hi', 'en', 'ta', 'bho']})
    assert cleaned_rows(d).index.tolist() == [1, 2, 3]


def test_cer_filter_and_map():
    from src.training.cleaning.asr_filter import to_score
    from src.training.cleaning.build_map import drop_set, keep_long
    done = pd.DataFrame({'clip_id': ['a', 'b', 'c', 'd', 'e'], 'ok': [True, True, True, False, True],
                         'lang': ['hi', 'en', 'ta', 'hi', 'bho']})
    assert to_score(done).clip_id.tolist() == ['a', 'b', 'c']            # bho and failed clips not scored
    asr = pd.DataFrame({'clip_id': ['a', 'b', 'c'], 'cer': [0.31, np.nan, 0.3]})
    drop, reason = drop_set(done, ['a', 'b', 'c', 'd', 'e', 'f'], asr, vc_only={'f'})
    assert drop == {'a', 'd', 'f'}                                       # NaN kept, 0.3 kept, > 0.3 dropped
    assert reason == {'a': 'cer>0.3', 'd': 'not processed', 'f': 'skipped (Seed-VC only)'}
    long = pd.DataFrame({'clip_id': ['L1', 'L2'], 'parts': [json.dumps([['p', 0, 1, 'a'], ['p', 0, 2, 'a']]),
                                                             json.dumps([['p', 0, 1, 'a'], ['p', 0, 3, 'a']])]})
    assert keep_long(long, {('p', 0, 1, 'a'), ('p', 0, 2, 'a')}).clip_id.tolist() == ['L1']


def test_cleanmap_lookups():
    from src.training.cleaning import cleanmap
    with tempfile.TemporaryDirectory() as d:
        m = Path(d) / 'map.parquet'
        pd.DataFrame({'parquet': ['x.parquet'], 'rg': [np.int64(2)], 'idx': [np.int64(5)], 'audio_col': ['audio'],
                      'clean_wav': ['/c/1.wav']}).to_parquet(m)
        pm = Path(d) / 'pm.parquet'
        pd.DataFrame({'wav': ['/p/a.wav'], 'clean_wav': ['/c/a.wav']}).to_parquet(pm)
        old = {k: os.environ.get(k) for k in ('CLEAN_MAP', 'PROMPT_MAP')}
        try:
            os.environ.pop('CLEAN_MAP', None)
            os.environ.pop('PROMPT_MAP', None)
            cleanmap.reset()
            assert cleanmap.by_loc() == {} and cleanmap.prompt_map() == {}
            os.environ['CLEAN_MAP'], os.environ['PROMPT_MAP'] = str(m), str(pm)
            cleanmap.reset()
            assert cleanmap.by_loc()[('x.parquet', 2, 5, 'audio')] == '/c/1.wav'
            assert cleanmap.prompt_map().get('/p/a.wav') == '/c/a.wav'
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            cleanmap.reset()


# ---------------------------------------------------------------------------------------------- pairs
def toy_pairs(n_spk=6, n_clip=40):
    tg, ttok, pr, ptok = [], {}, [], {}
    for s in range(n_spk):
        lang = ['hi', 'en', 'bho'][s % 3]
        for i in range(n_clip):
            cid = f'c{s}_{i}'
            tg.append({'clip_id': cid, 'speaker': f's{s}', 'lang': lang, 'dataset': 'd', 'text': f'text {i}',
                       'text_alt': f'alt {i}' if i % 2 else '', 'duration': 5.0, 'gender': 'f'})
            ttok[cid] = np.full((8, 10), i, dtype=np.int16)
        for lay, k, arm in (('real', 0, 'both'), ('real', 1, 'both'), ('nat', 0, 'nn'), ('nat', 1, 'nn'),
                            ('xl', 0, 'both'), ('nat', 0, 'rand')):
            if s == 0 and lay == 'xl':
                continue                                             # speaker 0 has no xl prompt: falls back
            pid = f's{s}|{arm}|{lay}_{k}'
            pr.append({'prompt_id': pid, 'speaker': f's{s}', 'arm': arm, 'layout': lay, 'prompt_lang': lang,
                       'text': 'p', 'text_alt': 'pa', 'real_clip': f'c{s}_{k}' if lay == 'real' else None,
                       'donor_rank': 1.0 if lay == 'nat' else np.nan})
            ptok[pid] = np.zeros((8, 4), dtype=np.int16)
    return pd.DataFrame(tg), ttok, pd.DataFrame(pr), ptok


def test_pairs_layout_and_script():
    from src.training.pairs.make_pairs import build
    tg, ttok, pr, ptok = toy_pairs()
    with tempfile.TemporaryDirectory() as d:
        df = build(tg, ttok, pr, ptok, Path(d) / 'a_nn', 4, 0, lambda t, p: f'{p} | {t}')
        cfg = json.loads((Path(d) / 'a_nn' / 'data_config.json').read_text())
        assert {e['language_id'] for e in cfg['train']} == {'hi', 'en', 'bho'}
        lab = [json.loads(x) for f in sorted((Path(d) / 'a_nn').glob('*.jsonl')) for x in open(f)]
    assert (tg.lang == 'en').sum() * 4 >= (df.lang == 'en').sum() > (tg.lang == 'en').sum() * 3   # English x4
    share = df.want.value_counts(normalize=True)
    for k, p in S.LAYOUT_PROBS.items():
        assert abs(share[k] - p) < 0.05, (k, share[k])
    assert 'rand' not in ' '.join(df.prompt_id.dropna())                 # only arm nn / both prompts
    s0 = df[(df.tgt_clip.str.startswith('c0_')) & (df.want == 'xl')]
    assert (s0.kind == 'nat').all()                                      # xl -> nat fallback
    for lb in lab:                                                       # the real prompt is never the target
        if lb.get('kind') == 'real' and lb['tgt_clip'] in ('c0_0', 'c0_1'):
            assert not lb['prompt_id'].endswith('real_' + lb['tgt_clip'][-1])
    alt = df[df.tgt_clip.map(lambda c: int(c.split('_')[1]) % 2 == 1)]
    assert abs((alt.script == 'alt').mean() - 0.5) < 0.06 and (df[~df.index.isin(alt.index)].script == 'main').all()
    txt = {lb['id']: lb['text'] for lb in lab}
    for lb in lab:
        if lb['script'] == 'alt' and lb['kind'] != 'plain':
            assert txt[lb['id']].startswith('pa | alt')                  # prompt text in the same script


def test_real_prompt_never_target():
    from src.training.pairs.layout import make_sample, prompts_by_speaker
    tg, ttok, pr, ptok = toy_pairs(n_spk=1, n_clip=3)
    by = prompts_by_speaker(pr[pr.layout == 'real'])
    rng = random.Random(0)
    t = next(tg[tg.clip_id == 'c0_0'].itertuples())
    for i in range(200):
        r = make_sample(i, t, ttok['c0_0'], rng, by, ptok, 'x', lambda a, b: a)
        if r and r[1]['kind'] == 'real':
            assert r[1]['prompt_id'].endswith('real_1')


def test_long_fraction():
    from src.training.pairs.make_pairs_long import build, w_conv
    assert w_conv('hi', 'indicvoices:Read', strong=True) == 0.0 and w_conv('en', 'svarah:-', strong=True) == 8.0
    assert w_conv('bho', 'vaani:Spontaneous', strong=True) == 1.0 and w_conv('hi', 'vaani:Spontaneous', True) == 3.0
    tg, ttok, pr, ptok = toy_pairs()
    tg = tg.assign(style='indicvoices:Extempore', kind_t='short', part_ids='[]', duration=0.4)   # = 10 frames
    lg = pd.DataFrame({'clip_id': [f'L{i}' for i in range(10)], 'speaker': 's1', 'lang': 'en', 'dataset': 'svarah',
                       'text': 'long', 'text_alt': '', 'duration': 30.0, 'style': 'svarah:-', 'kind_t': 'long',
                       'part_ids': json.dumps(['c1_0', 'c1_1'])})
    for c in lg.clip_id:
        ttok[c] = np.zeros((8, 750), dtype=np.int16)
    with tempfile.TemporaryDirectory() as d:
        df = build(tg, lg, ttok, pr, ptok, 'conv_long_strong', Path(d) / 'v', 2, 0, lambda t, p: t)
    planned = df.tgt_s.groupby(df.target_kind).sum()
    frac = planned['long'] / planned.sum()
    assert 0.35 < frac < 0.65, frac                                      # ~50 % of target hours are long
    lr = df[(df.target_kind == 'long') & (df.kind == 'real')]
    assert not lr.prompt_id.str.endswith(('real_0', 'real_1')).any()     # own source clips never the prompt


# ---------------------------------------------------------------------------------------------- Seed-VC data
def test_seedvc_manifests_and_repeat():
    from src.training.seedvc.data import ParquetClips, collate, load_manifests
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / 'a.parquet', Path(d) / 'b.parquet'
        base = {'parquet': 'x', 'audio_col': 'audio', 'speaker': 's', 'duration': 3.0}
        pd.DataFrame([dict(base, clip_id=f'a{i}', rg=i % 2, idx=i) for i in range(4)]).to_parquet(a)
        pd.DataFrame([dict(base, parquet='y', clip_id=f'b{i}', rg=0, idx=i, duration=1.0 if i == 0 else 3.0)
                      for i in range(3)]).to_parquet(b)
        m = load_manifests(f'{a},{b}:3')
    assert m.groupby('repeat').size().to_dict() == {1: 4, 3: 3}
    ds = ParquetClips(m)
    assert ds.n_clips == 4 + 3 * 2                                      # the 1.0 s clip is below min_sec
    assert sorted(g[0] for g in ds.groups) == ['x', 'x', 'y', 'y', 'y']   # row group of y listed 3 times
    w, ln, nr = collate([(np.ones(5, np.float32), 2), (np.ones(3, np.float32), 0)])
    assert tuple(w.shape) == (2, 5) and ln.tolist() == [5, 3] and nr.tolist() == [2, 0]


# ---------------------------------------------------------------------------------------------- GOP recogniser
def test_gop_vocab():
    from src.training.gop.token_asr import Vocab, norm_text, script_of
    assert norm_text('Hello,  World!') == 'hello world'
    assert script_of('क') == 'DEVANAGARI' and script_of('a') == 'LATIN' and script_of(' ') == 'space'
    v = Vocab(list('abक '))
    assert v.decode(v.encode('A b!')) == 'a b' and len(v) == 5


# ---------------------------------------------------------------------------------------------- configs
def test_configs_parse():
    import yaml
    cfgs = sorted(S.CONFIGS.glob('*'))
    names = {c.name for c in cfgs}
    assert {'a_gop.json', 'c3_strong_long.json', 'r4_c3_clean.json', 'a_vg.json', 'b_ws_r1.yml', 'b_ws_cbt.yml',
            'b_ws_vg.yml', 'b_ws_r4_clean.yml'} <= names
    for c in cfgs:
        if c.suffix == '.json':
            j = json.loads(c.read_text())
            assert j['seed'] == 42 and j['lora_r'] == 32 and j['prompt_langs'] == ['hi', 'ta', 'en', 'bho']
            assert j['output_dir'].startswith('{WORK}/') and '"/' not in c.read_text()
        else:
            y = yaml.safe_load(c.read_text())
            assert y['train']['seed'] == 0 and y['train']['batch_size'] == 16 and y['run']['manifests']
    r4 = json.loads((S.CONFIGS / 'r4_c3_clean.json').read_text())
    assert r4['steps'] == 15000 and r4['init_from'].endswith('c3_strong_long/checkpoint-50000')
    assert r4['gop'] == {'weight': 0.1, 'start': 1000, 'k_letters': 6, 'n_rivals': 4,
                         'recognizer': '{LARGE}/weights/gop_recognizer'}
    vg = yaml.safe_load((S.CONFIGS / 'b_ws_vg.yml').read_text())
    cbt = yaml.safe_load((S.CONFIGS / 'b_ws_cbt.yml').read_text())
    assert vg['train'] == cbt['train'] and 'voice_gain_baseline' in vg['run']['manifests']
    # PS 4.4: the voice-gain baseline's OmniVoice run differs from the final system's only through its Part 1 data: its
    # Bhojpuri pairs, its output folder and its own GOP recogniser (trained on its own targets)
    gop, avg = (json.loads((S.CONFIGS / f).read_text()) for f in ('a_gop.json', 'a_vg.json'))
    diff = {k for k in gop.keys() | avg.keys() if gop.get(k) != avg.get(k)} - {'_comment'}
    assert diff == {'data_config', 'output_dir', 'gop'}, diff
    assert {k: v for k, v in gop['gop'].items() if k != 'recognizer'} == \
        {k: v for k, v in avg['gop'].items() if k != 'recognizer'}
    assert avg['gop']['recognizer'] == '{LARGE}/weights/voice_gain_baseline/gop_recognizer'
    assert 'voice_gain_baseline' in avg['data_config'] and 'voice_gain_baseline' in avg['output_dir']
    assert S.CER_MAX == 0.3


def run_all():
    tests = [(k, v) for k, v in globals().items() if k.startswith('test_') and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f'ok    {name}')
        except Exception as e:                                         # noqa: BLE001
            failed += 1
            import traceback
            print(f'FAIL  {name}: {e!r}')
            traceback.print_exc()
    print('ALL PASS' if not failed else f'{failed} FAILED of {len(tests)}')
    return failed


if __name__ == '__main__':
    sys.exit(1 if run_all() else 0)
