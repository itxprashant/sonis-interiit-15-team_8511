"""This module holds the unit tests of the Part 1 pipeline, which need neither a GPU, nor a model file, nor the dataset.

The unit tests check what the README and the report say the code does: the transcript cleaning and the PS baseline
recipe, the amplitude step and the 2 s gate, the Hindi score of the language filter, the order and meaning of the
manifest filters, the post-ASR change cap, the romanization prompts, parsing, replacement and scoring, the anonymized
packaging of the manifests and their audio, the corpus statistics, the resumable journals, and the configuration
(per-language settings, pinned revisions, locations taken from the environment).

Run them from the repository root as follows.

    python -m tests.test_core

Each function named test_* is one check, and the script prints ALL PASS when every check holds. The unit tests also run
under pytest.
"""
import hashlib
import importlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import tests  # noqa: F401  (puts the repository root on the import path)
from tools import corpus_stats as CS
from include import config as C
from src.post_asr import manifest as M
from src.post_asr import package as PK
from src.post_asr import prompts as PR
from src.post_asr import romanize as RO
from src.post_asr import sample_pairs as SP
from src.pre_asr.audio import peak_normalize, speech_seconds
from include.fileio import Journal, sha256_file
from src.post_asr.lid import hindi_score
from src.post_asr.correction import char_dist
from include.text import is_unusable, pipeline_clean, ps_baseline_clean

REV = re.compile(r'^[0-9a-f]{40}$')


# ---------------------------------------------------------------------------------------------- text
def test_transcript_cleaning():
    raw = 'यह <noise> एक कंप्यूटर {computer} है [inhaling] -- ठीक'
    assert ps_baseline_clean(raw) == 'यह एक कंप्यूटर है ठीक'                  # PS recipe: tags and annotations dropped
    assert pipeline_clean(raw) == 'यह एक computer है ठीक'                   # ours: a Latin annotation replaces the word
    assert pipeline_clean('बहुत {बहुत्} अच्छा') == 'बहुत अच्छा'                 # a Devanagari annotation is dropped
    for bad in ('कुछ [unintelligible] नहीं', 'कुछ [INAUDIBLE]', 'a <UNKNOWN_SEGMENT> b'):
        assert is_unusable(bad)
        assert ps_baseline_clean(bad) is None and pipeline_clean(bad) is None
    assert ps_baseline_clean('<noise> [laugh]') is None                     # nothing left -> unusable


# ---------------------------------------------------------------------------------------------- audio
def test_amplitude_step():
    sr = C.SAMPLE_RATE
    quiet = 0.1 * np.sin(np.linspace(0, 2000 * np.pi, sr))
    out, gain = peak_normalize(quiet, C.TARGET_PEAK_DBFS, C.MAX_GAIN)
    assert gain == C.MAX_GAIN and np.isclose(np.abs(out).max(), 0.4, atol=1e-3)   # capped at 4x, not -3 dBFS
    loud = 0.9 * np.sin(np.linspace(0, 2000 * np.pi, sr))
    assert peak_normalize(loud, C.TARGET_PEAK_DBFS, C.MAX_GAIN)[1] == 1.0          # never attenuates
    assert peak_normalize(np.zeros(sr), C.TARGET_PEAK_DBFS, C.MAX_GAIN)[1] == 1.0  # silence: no gain


def test_active_speech_gate():
    sr = C.SAMPLE_RATE
    speech = np.concatenate([np.zeros(sr), 0.5 * np.random.default_rng(0).standard_normal(3 * sr), np.zeros(sr)])
    assert abs(speech_seconds(speech, sr) - 3.0) < 0.05                            # 3 s of "speech" in 5 s
    assert speech_seconds(np.zeros(sr), sr) == 0.0
    assert speech_seconds(np.ones(10), sr) == 0.0                                  # shorter than one frame


# ---------------------------------------------------------------------------------------------- language filter
def test_hindi_score():
    p = {'p_Hindi': 0.3, 'p_Khariboli': 0.05, 'p_Urdu': 0.05, 'p_Bhojpuri': 0.4}
    assert np.isclose(hindi_score(p, 'Bhojpuri'), 0.3 / 0.7)        # Hindi alone vs the target, not Hindi + Urdu
    assert hindi_score({'p_Hindi': 0.6, 'p_Magahi': 0.2}, 'Magahi') > C.LID_MAX_HINDI      # dropped
    assert hindi_score({'p_Hindi': 0.2, 'p_Magahi': 0.6}, 'Magahi') <= C.LID_MAX_HINDI     # kept


# ---------------------------------------------------------------------------------------------- manifest filters
def test_manifest_filters_in_order():
    d = pd.DataFrame({
        's_hindi':        [0.1, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1],
        'amp_status':     ['kept', 'kept', 'removed', 'kept', 'kept', 'kept', 'kept'],
        'amp_path':       ['a', 'a', '', 'a', 'a', 'a', 'a'],
        'active_s':       [5.0, 5.0, 5.0, 1.0, 5.0, 5.0, 5.0],
        'has_transcript': [False, False, False, False, True, True, False],
        'human_text':     [None, None, None, None, 'ठीक', None, None],
        'mean_logprob':   [-0.1, -0.1, -0.1, -0.1, -0.9, -0.1, -0.9],
        'hypothesis':     ['x'] * 7})
    names, masks = zip(*M.steps(d, conf=-0.3))
    keep = masks[-1]
    # clip 0 passes; 1 Hindi; 2 amplitude; 3 < 2 s speech; 4 human text skips the confidence cut; 5 unusable human
    # text; 6 ASR text below the threshold
    assert list(keep) == [True, False, False, False, True, False, False]
    for a, b in zip(masks, masks[1:]):
        assert not (b & ~a).any()                       # each step only removes
    assert 'Confidence' in names[-1]


def test_change_cap_distance():
    assert char_dist('राम घर गया', 'राम घर गया') == 0.0
    assert char_dist('', '') == 0.0 and char_dist('', 'x') == 1.0
    assert np.isclose(char_dist('राम घर गया', 'राम घर गए'), 0.2)   # 2 character edits of 10: exactly at the 0.2 cap


# ---------------------------------------------------------------------------------------------- romanization
def test_prompts_per_language():
    for lang in C.LANGUAGES:
        for n in (1, 2):
            t = PR.prompt(n, lang)
            assert '<LANG>' not in t and lang in t and '{items}' in t
            assert t.format(items='X') .endswith('X')                   # only {items} is a format field
    assert 'Bhojpuri' not in PR.prompt(2, 'Magahi')


def test_parse_model_reply():
    assert RO.parse_json('<think>hmm</think> {"फोटो": "photo", "घर": null}') == {'फोटो': 'photo', 'घर': None}
    assert RO.parse_json('Sure! ```json\n{"a": "b"}\n```') == {'a': 'b'}
    assert RO.parse_json('no json here') is None and RO.parse_json('{broken') is None


def test_romanize_line():
    lex = {'फोटो': 'photo', 'मोबाइलवा': 'mobileवा', 'कलर': 'colour'}
    assert RO.romanize_line('ई फोटो में कलर बा', lex) == 'ई photo में colour बा'
    assert RO.romanize_line('मोबाइलवा।', lex) == 'mobileवा।'                 # danda is not part of the word
    assert RO.romanize_line('फोटोग्राफ', lex) == 'फोटोग्राफ'                 # whole words only
    assert RO.romanize_line('photo 12', lex) == 'photo 12'                    # Latin and digits untouched


def test_romanization_scores():
    s = RO.score(['ई photo बा'], ['ई photo बा'])
    assert s['CER'] == 0 and s['WER'] == 0 and s['english_recall'] == 1 and s['english_precision'] == 1
    s = RO.score(['ई फोटो बा'], ['ई photo बा'])
    assert s['english_recall'] == 0 and s['latin_words_out'] == 0 and s['CER'] > 0
    assert RO.ps_norm('Photo, बा।  ठीक!') == 'photo बा ठीक'                 # NFC, lowercase, no punctuation, one space


# ---------------------------------------------------------------------------------------------- packaging
def _redirect(tmp):
    """Point the work, manifests and results folders at a temporary directory."""
    old = (C.RUNS, C.MANIFESTS, C.RESULTS, C.AUDIO_DIR)
    C.RUNS, C.MANIFESTS, C.RESULTS, C.AUDIO_DIR = tmp / 'work', tmp / 'manifests', tmp / 'results', None
    return old


def _restore(old):
    C.RUNS, C.MANIFESTS, C.RESULTS, C.AUDIO_DIR = old


def _stage(tmp, clips, baseline):
    stage = tmp / 'work' / 'magahi' / 'manifest'
    stage.mkdir(parents=True)
    src = tmp / 'src'
    src.mkdir(exist_ok=True)
    rows, sha = [], {}
    for vid, text in clips + baseline:
        p = src / f'{vid}.wav'
        if not p.exists():
            p.write_bytes(b'RIFF' + vid.encode() * 50)
        sha[vid] = hashlib.sha256(p.read_bytes()).hexdigest()
    full = pd.DataFrame([{'pair_id': v, 'audio_path': str(src / f'{v}.wav'), 'audio_sha256': sha[v], 'transcript': t,
                          'transcript_before_romanization': t, 'gender': 'Female', 'district': 'Gaya'}
                         for v, t in clips])
    base = pd.DataFrame([{'pair_id': v, 'transcript': t, 'audio_path': str(src / f'{v}.wav'), 'audio_sha256': sha[v]}
                         for v, t in baseline], columns=['pair_id', 'transcript', 'audio_path', 'audio_sha256'])
    full.to_csv(stage / 'pipeline_manifest_romanized.csv', index=False)
    base.to_csv(stage / 'baseline_pipeline_manifest_staged.csv', index=False)
    return sha


def test_package_anonymized_manifests():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        old = _redirect(tmp)
        try:
            clips = [('IISc_VaaniProject_S_Bihar_Gaya_123_9_GENERIC_1_0_100', 'एक photo'),
                     ('IISc_VaaniProject_S_Bihar_Gaya_123_9_GENERIC_2_0_100', 'दो')]
            sha = _stage(tmp, clips, baseline=[clips[0], ('IISc_VaaniProject_S_Bihar_Gaya_77_1_GENERIC_3_0_9', 'तीन')])
            PK.package('Magahi')
            out = tmp / 'manifests' / 'magahi'
            m = pd.read_csv(out / 'pipeline_manifest.csv', dtype=str)
            assert list(m.columns) == ['pair_id', 'transcript', 'audio_path', 'audio_sha256']
            assert list(m['pair_id']) == sorted(m['pair_id'])
            for _, r in m.iterrows():
                assert r['pair_id'] == 'clip_' + r['audio_sha256'][:PK.ID_HEX]
                assert r['audio_path'] == f"audio/{r['pair_id']}.wav"
                assert sha256_file(out / r['audio_path']) == r['audio_sha256']
                assert 'Bihar' not in r['pair_id'] and not os.path.isabs(r['audio_path'])
            f = pd.read_csv(out / 'pipeline_manifest_full.csv', dtype=str)
            assert list(f.columns) == ['pair_id', 'audio_path', 'audio_sha256', 'transcript',
                                       'transcript_before_romanization', 'gender', 'district']
            b = pd.read_csv(out / 'baseline_pipeline_manifest.csv', dtype=str)
            assert len(b) == 2 and set(b['pair_id']) & set(m['pair_id'])        # shared audio, same id
            assert len(list((out / 'audio').glob('*.wav'))) == 3                 # one file per distinct audio
            ids = pd.read_csv(tmp / 'work' / 'magahi' / 'manifest' / 'pair_id_map.csv', dtype=str)
            assert set(ids['vaani_pair_id']) == {v for v, _ in clips} | {'IISc_VaaniProject_S_Bihar_Gaya_77_1_GENERIC_3_0_9'}
            assert not any('IISc' in p.name for p in out.rglob('*'))           # the delivered folder is anonymous
            PK.package('Magahi')                                                 # re-running is safe
            assert len(list((out / 'audio').glob('*.wav'))) == 3 and len(sha) == 3
        finally:
            _restore(old)


def test_package_refuses_repeated_audio():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        old = _redirect(tmp)
        try:
            _stage(tmp, [('v1', 'a'), ('v1', 'b')], baseline=[])
            try:
                PK.package('Magahi')
                raise AssertionError('repeated audio was accepted')
            except SystemExit:
                pass
        finally:
            _restore(old)


def test_fetch_audio_rebuilds_from_vaani():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from src.post_asr import fetch_audio as FA
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        old = (C.VAANI, C.MANIFESTS, C.AUDIO_DIR)
        C.VAANI, C.MANIFESTS, C.AUDIO_DIR = tmp / 'vaani', tmp / 'manifests', None
        try:
            clips = [b'RIFF' + bytes([i]) * 64 for i in range(3)]
            (tmp / 'vaani' / 'Magahi').mkdir(parents=True)
            table = pa.table({'audio': [{'bytes': c, 'path': f'{i}.wav'} for i, c in enumerate(clips)]})
            pq.write_table(table, tmp / 'vaani' / 'Magahi' / 'train-00000-of-00001.parquet')
            shas = [hashlib.sha256(c).hexdigest() for c in clips]
            out = tmp / 'manifests' / 'magahi'
            out.mkdir(parents=True)
            pd.DataFrame({'pair_id': [f'clip_{s[:20]}' for s in shas[:2]], 'transcript': ['a', 'b'],
                          'audio_path': [f'audio/clip_{s[:20]}.wav' for s in shas[:2]],
                          'audio_sha256': shas[:2]}).to_csv(out / 'pipeline_manifest.csv', index=False)
            assert FA.fetch('Magahi', workers=1) == 2
            got = sorted(p.name for p in (out / 'audio').glob('*.wav'))
            assert got == sorted(f'clip_{s[:20]}.wav' for s in shas[:2])           # only what a manifest asks for
            for s in shas[:2]:
                assert sha256_file(out / 'audio' / f'clip_{s[:20]}.wav') == s
            m = pd.read_csv(out / 'pipeline_manifest.csv')
            m.loc[0, 'audio_sha256'] = 'f' * 64                                     # a clip that is not in the pool
            m.to_csv(out / 'pipeline_manifest.csv', index=False)
            try:
                FA.fetch('Magahi', workers=1)
                raise AssertionError('a missing clip was not reported')
            except SystemExit:
                pass
        finally:
            C.VAANI, C.MANIFESTS, C.AUDIO_DIR = old


def test_place_links_or_copies():
    with tempfile.TemporaryDirectory() as t:
        src, dst = Path(t) / 'a.wav', Path(t) / 'b.wav'
        src.write_bytes(b'RIFFdata')
        assert PK.place(src, dst) in ('linked', 'copied') and dst.read_bytes() == b'RIFFdata'
        assert PK.place(src, dst) == 'kept'


# ---------------------------------------------------------------------------------------------- corpus statistics
def test_file_name_parsing():
    assert CS.parse('IISc_VaaniProject_S_Jharkhand_Palamu_Palamu8444_008_Palamu-SPECIFIC_00595_8006_12942') == \
        ('Jharkhand', 'Palamu', 'Palamu8444', 'SPECIFIC')
    assert CS.parse('IISc_VaaniProject_K_Bihar_Gaya_123_9_GENERIC_1_0_100') == ('Bihar', 'Gaya', '123', 'GENERIC')
    assert CS.parse('short_name') == ('NA',) * 4


def test_retention_and_buckets():
    d = pd.DataFrame({'speaker': ['a'] * 60 + ['b'] * 3 + ['c'], 'gender': ['Female'] * 60 + ['Male'] * 4})
    k = d.iloc[list(range(30)) + [60]]
    r = CS.retention(d, k, ['gender']).set_index('gender')
    assert r.loc['Female', 'retained_pct'] == 50.0 and r.loc['Male', 'dropped'] == 3
    b = CS.buckets(d).set_index('bucket')
    assert b.loc['>50', 'speakers'] == 1 and b.loc['2--5', 'speakers'] == 1 and b.loc['1', 'utterances'] == 1
    assert b['speakers'].sum() == 3 and b['utterances'].sum() == 64


# ---------------------------------------------------------------------------------------------- journals
def test_journal_resumes_and_skips_torn_line():
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / 'w.jsonl'
        j = Journal(p)
        j.add({'idx': 1, 'x': 'a'})
        j.add({'idx': '2', 'x': 'b'})
        j.close()
        with p.open('a') as f:
            f.write('{"idx": 3, "x": ')                              # a job killed mid-write
        assert set(Journal.read_done(p)) == {'1', '2'}
        assert Journal(p).done['2']['x'] == 'b'


# ---------------------------------------------------------------------------------------------- configuration
def test_language_settings():
    assert set(C.LANGUAGES) == {'Bhojpuri', 'Chhattisgarhi', 'Magahi', 'Maithili'}
    expected_conf = {'Bhojpuri': -0.28, 'Maithili': -0.215, 'Chhattisgarhi': -0.382, 'Magahi': -0.382}
    for lang, cfg in C.LANGUAGES.items():
        assert cfg['asr'][1] in C.MODELS and cfg['lid_target'] == lang and cfg['lid_target'] in C.LID_WATCH
        assert cfg['conf'] == expected_conf[lang]
        assert (C.BYT5_DIR / cfg['byt5']).name == f'byt5_{lang.lower()}'
    assert C.VAANI_REVISION == '9e6ed4f94f7060e633cbc500480623ae7521522c'          # pinned by the PS


def test_pinned_revisions_agree():
    import importlib.util
    spec = importlib.util.spec_from_file_location('dl', Path(C.FINAL) / 'tools/download.py')
    dl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl)
    for name, (repo, rev, _) in dl.MODELS.items():
        assert REV.match(rev), name
        assert C.HF[name][0] == repo and rev == C.HF[name][1], name     # config and download agree
    assert REV.match(dl.GEMMA[1]) and dl.GEMMA[1] == C.HF['gemma-4-31b-it'][1]


def test_locations_from_environment():
    with tempfile.TemporaryDirectory() as t:
        keys = ('P1_WORK_DIR', 'P1_MODELS_DIR', 'P1_VAANI_DIR', 'P1_GEMMA_DIR')
        saved = {k: os.environ.get(k) for k in keys}
        try:
            os.environ.pop('P1_GEMMA_DIR', None)                             # default: under the models folder
            os.environ.update({'P1_WORK_DIR': f'{t}/w', 'P1_MODELS_DIR': f'{t}/m', 'P1_VAANI_DIR': f'{t}/v'})
            c = importlib.reload(C)
            assert c.RUNS == Path(f'{t}/w') and c.lang_dir('Magahi') == Path(f'{t}/w/magahi')
            assert c.MODELS['sravaani-1.0'][0] == Path(f'{t}/m/sravaani-1.0')
            assert c.VAANI == Path(f'{t}/v/audio') and c.GEMMA['path'] == Path(f'{t}/m/gemma-4-31b-it')
        finally:
            for k, v in saved.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
            importlib.reload(C)


def test_shipped_weights_present():
    for cfg in C.LANGUAGES.values():
        d = C.BYT5_DIR / cfg['byt5']
        assert (d / 'byt5_best' / 'config.json').exists() and (d / 'artifacts' / 'cap.json').exists(), d
        assert 'tau' in json.loads((d / 'artifacts' / 'cap.json').read_text())
    for lang in C.LANGUAGES:
        lex = C.ROMANIZATION_LEXICONS / f'{lang.lower()}_lexicon.tsv'
        assert lex.exists() and len(RO.lexicon_of(pd.read_csv(lex, sep='\t', dtype=str, keep_default_na=False))) > 1000


# ------------------------------------------------------------------------------------- Appendix A sampling
def test_selection_follows_appendix_a():
    ids = [f'clip_{i:04d}' for i in range(500)]
    got = SP.select(42, 'part1_pipeline_pairs', ids, 200)
    # the rule written out independently: SHA-256 of the exact UTF-8 text, read as an unsigned hex integer
    key = lambda i: int(hashlib.sha256(f'42|part1_pipeline_pairs|{i}'.encode('utf-8')).hexdigest(), 16)
    assert got == sorted(ids, key=key)[:200]
    assert got == SP.select(42, 'part1_pipeline_pairs', ids[::-1], 200)        # input order does not matter
    assert len(set(got)) == 200
    assert got != SP.select(43, 'part1_pipeline_pairs', ids, 200)              # the seed changes the sample
    assert got != SP.select(42, 'part1_baseline_pairs', ids, 200)              # so does the selection name
    assert SP.select(42, 'part1_pipeline_pairs', ids[:50], 200) == sorted(ids[:50], key=key)   # fewer: take all
    try:
        SP.select(-1, 'part1_pipeline_pairs', ids, 1)
        raise AssertionError('a negative seed was accepted')
    except ValueError:
        pass


def test_bootstrap_follows_appendix_a():
    draws = SP.bootstrap_indices(7, 'precision_pipeline', 5, replicates=3)
    assert len(draws) == 3 and all(len(d) == 5 for d in draws)
    h = int(hashlib.sha256(b'7|bootstrap|precision_pipeline|2|4').hexdigest(), 16)
    assert draws[1][4] == h % 5                                                  # r counts from 1, j from 0
    assert draws == SP.bootstrap_indices(7, 'precision_pipeline', 5, replicates=3)
    assert draws != SP.bootstrap_indices(7, 'precision_baseline', 5, replicates=3)
    scores = {'clip_b': 1.0, 'clip_a': 0.5, 'clip_c': 0.0}
    mean, lo, hi = SP.precision_ci(7, 'precision_pipeline', scores)
    assert abs(mean - 0.5) < 1e-12 and 0.0 <= lo <= mean <= hi <= 1.0
    assert SP.precision_ci(7, 'precision_pipeline', dict(reversed(scores.items()))) == (mean, lo, hi)
    assert SP.precision_ci(7, 'precision_pipeline', {'clip_a': 1.0, 'clip_b': 1.0}) == (1.0, 1.0, 1.0)


def test_ci_endpoints_are_positions_24_and_974():
    assert SP.ci_positions() == (24, 974)                     # PS: 25th and 975th of 1,000 sorted replicates
    scores = {f'clip_{i:03d}': (i % 7) / 6 for i in range(60)}
    means = sorted(sum(v for v in (list(scores[k] for k in sorted(scores))[j] for j in d)) / 60
                   for d in SP.bootstrap_indices(3, 'precision_pipeline', 60))
    _, lo, hi = SP.precision_ci(3, 'precision_pipeline', scores)
    assert (lo, hi) == (means[24], means[974])


def test_sampling_the_shipped_manifests():
    with tempfile.TemporaryDirectory() as t:
        SP.sample('Magahi', 12345, t)
        for name, (csv, selection, _) in SP.SELECTIONS.items():
            s = pd.read_csv(Path(t) / f'sampled_{name}_pairs.csv', dtype=str)
            m = pd.read_csv(C.MANIFESTS / 'magahi' / csv, dtype=str, keep_default_na=False)
            assert len(s) == min(200, len(m)) and s['pair_id'].is_unique
            assert list(s['pair_id']) == SP.select(12345, selection, list(m['pair_id']), 200)
            assert set(s['pipeline']) == {name} and list(s['rank']) == [str(i) for i in range(1, len(s) + 1)]
            row = m.set_index('pair_id').loc[s['pair_id'].iloc[0]]
            assert row['transcript'] == s['transcript'].iloc[0]               # the manifest rows, unchanged


def test_pack_outputs_copies_the_sampled_wavs():
    from src.post_asr import pack_outputs as PO
    saved = C.MANIFESTS, C.AUDIO_DIR
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        man, audio = t / 'manifests' / 'magahi', t / 'manifests' / 'magahi' / 'audio'
        audio.mkdir(parents=True)
        rows = []
        for i in range(5):
            data = f'wav {i}'.encode()
            sha = hashlib.sha256(data).hexdigest()
            (audio / f'clip_{sha[:20]}.wav').write_bytes(data)
            rows.append({'pair_id': f'clip_{sha[:20]}', 'transcript': f't{i}',
                         'audio_path': f'audio/clip_{sha[:20]}.wav', 'audio_sha256': sha})
        pd.DataFrame(rows).to_csv(man / 'pipeline_manifest.csv', index=False)
        pd.DataFrame(rows[:3]).to_csv(man / 'baseline_pipeline_manifest.csv', index=False)   # overlaps the pipeline
        C.MANIFESTS, C.AUDIO_DIR = t / 'manifests', None
        try:
            out = t / 'outputs' / 'part1'
            assert PO.pack('Magahi', 7, out) == (8, 5)                       # 5 + 3 pairs, 5 distinct clips
            for r in rows:
                assert sha256_file(out / r['audio_path']) == r['audio_sha256']
            try:
                PO.pack('Magahi', 7, out)
                raise AssertionError('an existing output folder must be refused')
            except SystemExit:
                pass
            (audio / Path(rows[0]['audio_path']).name).unlink()
            try:
                PO.pack('Magahi', 7, out, overwrite=True)
                raise AssertionError('a missing WAV must stop the command')
            except SystemExit as e:
                assert 'fetch_audio' in str(e)
        finally:
            C.MANIFESTS, C.AUDIO_DIR = saved


def test_setup_env_script():
    """scripts/setup_env.sh parses and reads its torch pins from requirements.txt (no environment is built here)."""
    import subprocess
    script = C.FINAL / 'scripts' / 'setup_env.sh'
    assert subprocess.run(['bash', '-n', str(script)]).returncode == 0
    req = (C.FINAL / 'requirements.txt').read_text(encoding='utf-8')
    assert re.search(r'(?m)^torch==\S+', req) and re.search(r'(?m)^torchaudio==\S+', req)
    text = script.read_text(encoding='utf-8')
    assert 'pin torch requirements.txt' in text and 'pin torchaudio requirements.txt' in text
    assert 'P1_ENV_SETUP' in text and 'env_local.sh' in text


def test_visible_gpus():
    """scripts/env.sh visible_gpus: a set CUDA_VISIBLE_DEVICES is kept; unset = every GPU nvidia-smi lists, exported
    for all stages (src/run_language.sh, 02_asr.sh, 04_post_asr.sh); no GPU = stop."""
    import subprocess
    import sys
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        fake = d / 'bin'
        fake.mkdir()

        def run(n_gpus, cvd):
            smi = fake / 'nvidia-smi'
            smi.write_text('#!/bin/sh\n' + ''.join(f'echo "GPU {i}: Fake GPU (UUID: GPU-{i})"\n' for i in range(n_gpus)))
            smi.chmod(0o755)
            env = {k: v for k, v in os.environ.items() if k not in ('CUDA_VISIBLE_DEVICES', 'P1_ENV_SETUP')}
            env.update(PATH=f'{fake}:{Path(sys.executable).parent}:{os.environ["PATH"]}', P1_WORK_DIR=str(d / 'work'))
            if cvd is not None:
                env['CUDA_VISIBLE_DEVICES'] = cvd
            r = subprocess.run(['bash', '-c', 'source scripts/env.sh > /dev/null && visible_gpus && echo "GPUS=$CUDA_VISIBLE_DEVICES"'],
                               cwd=C.FINAL, env=env, capture_output=True, text=True)
            return r.returncode, r.stdout.strip(), r.stderr

        assert run(2, None)[:2] == (0, 'GPUS=0,1')               # plain machine: every listed GPU
        assert run(2, '3')[:2] == (0, 'GPUS=3')                  # a scheduler's setting is kept
        for n, cvd in ((0, None), (2, '')):                      # nothing visible: stop before any stage
            rc, _, err = run(n, cvd)
            assert rc != 0 and 'no GPU visible' in err, (rc, err)
    for script in ('src/run_language.sh', 'scripts/02_asr.sh', 'scripts/04_post_asr.sh'):
        text = (C.FINAL / script).read_text(encoding='utf-8')
        assert 'visible_gpus' in text and 'CUDA_VISIBLE_DEVICES:-' not in text, script


if __name__ == '__main__':
    tests =[(n, f) for n, f in list(globals().items()) if n.startswith('test_') and callable(f)]
    for n, f in tests:
        f()
        print('ok', n)
    print(f'ALL PASS ({len(tests)} tests)')
