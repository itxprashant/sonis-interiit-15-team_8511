"""Unit tests of src/inference/ that need no model: text chunking, pauses and chunk seeds; the joined-prompt cut
with fake word timestamps; locating the pauses, chunk alignment and the smooth join on synthetic tones and silences;
the speech-union trim with fake segments; the loudness stages; donor ranking on fake embeddings (language
filter, same-person guard, order); the subprocess wrappers' errors; the batch CSV reader and the picks file.

    python -m tests.test_inference
"""
import csv
import json
import tempfile
from pathlib import Path

import numpy as np

import tests  # noqa: F401
from include import config as C
from include.audio import GAP
from src.inference import align as AL
from src.inference import chunking as CH
from src.inference import donor as DN
from src.inference import join as JN
from src.inference.loudness.event import event_stage
from src.inference.loudness.helpers import limit
from src.inference.loudness.makeup import makeup_stage
from src.inference.loudness.phrase import phrase_stage
from src.inference.loudness.run import process
from include.audio import write_pcm16
from src.inference.prompt import build_joined_prompt, cut_point, donor_part, donor_text, part_ok

SR = C.SR
RNG = np.random.default_rng(0)


def tone(sec, f=220.0, amp=0.3, sr=SR):
    t = np.arange(int(sec * sr)) / sr
    return (amp * np.sin(2 * np.pi * f * t + 0.3) * (1 + 0.05 * RNG.standard_normal(len(t)))).astype(np.float32)


# ---------------------------------------------------------------------------------------------- chunking
def test_short_text_is_one_call():
    assert CH.split_text('हाँ जी, मैं आपकी बात सुन रहा हूँ।') == [('हाँ जी, मैं आपकी बात सुन रहा हूँ।', 0.0)]
    assert CH.split_text('  a   b ') == [('a b', 0.0)]


def test_weights():
    assert CH.weight('ab') == 2.0 and CH.weight('a b') == 2.2 and CH.weight(',') == 0.5
    assert CH.weight('क') == 1.8 and CH.weight('कि') == 1.8          # vowel sign = combining mark, weight 0
    assert CH.weight('।') == 0.5


def test_long_text_chunks_and_pauses():
    sent = 'This is a fairly long English sentence about payments and dates'
    text = f'{sent}, {sent}. {sent}; {sent}! {sent}, {sent}.'
    ch = CH.split_text(text)
    assert len(ch) > 1
    assert ' '.join(c for c, _ in ch) == ' '.join(text.split())          # words unchanged, in order
    assert ch[-1][1] == 0.0
    assert all(p in C.PAUSE.values() for _, p in ch[:-1])
    assert all(CH.weight(c) <= 1.3 * C.MAX_W for c, _ in ch)
    for c, p in ch[:-1]:                                                 # the pause follows the chunk's last mark
        assert p == {'.': 0.25, '!': 0.25, ',': 0.15, ';': 0.15}[c[-1]]


def test_overlong_phrase_split_between_words():
    text = ' '.join(['word'] * 200)                                      # no punctuation, ~62 s
    ch = CH.split_text(text)
    assert len(ch) >= 6 and all(CH.weight(c) <= C.MAX_W * 1.3 for c, _ in ch)
    assert all(p == C.PAUSE['word'] for _, p in ch[:-1])
    assert ' '.join(c for c, _ in ch) == text


def test_chunk_seeds_and_bridge():
    assert CH.chunk_seeds(100, 3) == [100, 101, 102]
    y = CH.bridge([np.ones(10), np.ones(20), np.ones(5)], [0.25, 0.15, 0.0])
    assert len(y) == 35 + int(0.25 * SR) + int(0.15 * SR)
    assert not y[10:10 + int(0.25 * SR)].any()


# ---------------------------------------------------------------------------------------------- joined prompt
def test_cut_point():
    words = lambda wav, lang: [('a', 0.0, 3.0), (' b', 3.2, 7.0), (' c', 7.4, 9.0)]   # noqa: E731
    short = np.ones(int(5 * SR), np.float32)
    t, info = cut_point(short, 'hi', words)
    assert t is None and not info['cut']                                   # <= 7.5 s: whole
    long = np.ones(int(9.5 * SR), np.float32)
    t, info = cut_point(long, 'hi', words)
    assert info['cut'] and abs(t - 7.2) < 1e-3                             # half-way into the pause 7.0 -> 7.4
    t, _ = cut_point(long, 'hi', lambda wav, lang: [('a', 0.0, 7.3), (' b', 9.0, 9.4)])
    assert abs(t - 7.5) < 1e-3                                             # capped at 7.5 s
    # no word ends <= 7.5 s: cut in the quietest 20 ms frame of [3.75, 7.5] s (never a half-heard word's text)
    sig = tone(9.5)
    sig[int(5.0 * SR):int(5.1 * SR)] = 0.0
    for ws in ([(' a', 6.0, 9.0)], [], [(' a', None, None)]):
        t, info = cut_point(sig, 'hi', lambda wav, lang, ws=ws: ws)
        assert info['fallback'] == 'quietest_frame' and 5.0 <= t <= 5.1, (ws, t)


def test_donor_part_and_guard():
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for i, sec in enumerate([3.0, 4.0, 2.0]):
            p = Path(d) / f'c{i}.wav'
            write_pcm16(p, tone(sec))
            paths.append(str(p))
        w, t, info = donor_part(paths, ['one', 'two', 'three'])            # 3.0 + 0.3 + 4.0 = 7.3 <= 7.5; + 2.3 > 7.5
        assert info['clips_kept'] == 2 and t == 'one two' and abs(len(w) / SR - 7.3) < 1e-2
        long = Path(d) / 'long.wav'
        write_pcm16(long, tone(8.0))
        w, t, info = donor_part([str(long)], ['x'])                        # a clip is never cut: no donor part
        assert w is None and t == '' and info['clips_kept'] == 0
        enroll = {'part_wav': tone(5.0), 'part_text': 'क' * 50, 'part_info': {'cut': True},
                  'full_wav': tone(12.0), 'full_text': 'क' * 120}
        out = Path(d) / 'p' / 'v_hi.wav'
        out.parent.mkdir()
        assert build_joined_prompt(enroll, paths[:1], ['aaaaaaaaaaaaaaaaaaaaaaaaa'], 'hi', 'hi', out) \
            == 'क' * 50 + ' ' + 'a' * 25                                     # 10 and 8.3 chars/s: joined
        rec = json.loads(out.with_suffix('.json').read_text(encoding='utf-8'))
        assert rec['used'] == 'joined' and out.with_suffix('.txt').read_text(encoding='utf-8').strip() == rec['text']
        assert build_joined_prompt(enroll, paths[:1], ['a' * 200], 'hi', 'hi', out) == 'क' * 50   # donor 67 chars/s
        assert build_joined_prompt({**enroll, 'part_text': 'क'}, paths[:1], ['a' * 25], 'hi', 'hi', out) \
            == 'क' * 120                                                    # enrollment 0.2 chars/s: full enrollment
    assert part_ok('ab cd', np.zeros(SR, np.float32), 'hi') == (True, 4.0)          # 4 chars in 1 s: at the floor
    assert part_ok('ab c', np.zeros(SR, np.float32), 'hi') == (False, 3.0)
    assert donor_text([' a ', 'b ']) == 'a b'
    assert len(GAP) == int(0.3 * SR)


# ---------------------------------------------------------------------------------------------- alignment
def _bridged(levels_db=(0.0, -10.0), pauses=(0.25,), text=None):
    chunks = [tone(2.0, 200 + 50 * i, amp=0.3 * 10 ** (d / 20)) for i, d in enumerate(levels_db)]
    return chunks, CH.bridge(chunks, list(pauses) + [0.0])


def test_locate_and_align_clip_keep_pauses():
    chunks, x = _bridged()
    ch = [('a' * 60 + ',', 0.15), ('b' * 60 + '.', 0.0)]
    br = AL.locate(x, SR, [(c, 0.25) if i == 0 else (c, 0.0) for i, (c, _) in enumerate(ch)])
    assert br == [(len(chunks[0]), len(chunks[0]) + int(0.25 * SR))]
    assert AL.locate(np.ones(SR, np.float32), SR, [('a', 0.25), ('b', 0.0)]) is None   # no zero run -> None
    text = 'a ' * 120 + ', ' + 'b ' * 120 + '.'
    ch = CH.split_text(text)
    assert len(ch) == 2
    chunks, x = _bridged(pauses=(ch[0][1],))
    y, applied = AL.align_clip(x, SR, text)
    assert len(y) == len(x) and applied is not None
    b0, b1 = len(chunks[0]), len(chunks[0]) + int(round(ch[0][1] * SR))
    assert not y[b0:b1].any()                                             # the pause is untouched
    g = [a['gain_db'] for a in applied]
    assert all(abs(v) <= C.ALIGN_MAX_GAIN_DB for v in g) and g[0] < 0 < g[1]
    assert np.abs(y).max() <= C.JOIN_PEAK + 1e-6
    one = tone(1.0)
    assert AL.align_clip(one, SR, 'short text')[0] is one


def test_level_and_eq_gains():
    assert AL.level_gains([-20.0, -10.0, -30.0]) == [0.0, -4.0, 4.0]       # median -20, clipped to +-4 dB
    g = AL.eq_gains(np.array([0.0, 10.0, 0.0, 0.0]), np.zeros(4))
    assert np.allclose(g, [-1.0, -1.0, -1.0, 0.0])                         # clipped to -3, 3-band smoothing
    assert len(AL.BANDS) == 25


# ---------------------------------------------------------------------------------------------- smooth join
def test_speech_union_trim_logic():
    assert JN.merge([(1.0, 2.0), (0.5, 1.2), (3.0, 4.0)]) == [[0.5, 2.0], [3.0, 4.0]]
    keep, a, b = JN.keep_spans([[1.0, 2.0], [3.0, 4.0], [4.2, 5.0]], 6.0)
    assert abs(a - 0.94) < 1e-9 and abs(b - 5.1) < 1e-9
    assert np.allclose(keep, [(0.94, 2.15), (2.85, 5.1)])                 # 1 s gap -> 0.3 s; 0.2 s gap kept
    x = tone(6.0)
    y, head, tail = JN.trim_speech(x, SR, words=[(1.0, 2.0)], vad=[(3.0, 4.0), (4.2, 5.0)])
    n = int(round(2.15 * SR)) - int(round(0.94 * SR)) + int(round(5.1 * SR)) - int(round(2.85 * SR)) - int(0.01 * SR)
    assert abs(len(y) - n) <= 2 and abs(head - 0.06) < 1e-9 and abs(tail - 0.1) < 1e-9
    z, h, t = JN.trim_speech(x, SR, words=[], vad=[])
    assert z is x and h == t == 0.0


def test_join_chunks_heard_gap_and_room_tone():
    c0 = np.concatenate([np.zeros(int(0.5 * SR)), tone(1.0), np.zeros(int(0.5 * SR))]).astype(np.float32)
    c0 += 1e-3 * RNG.standard_normal(len(c0)).astype(np.float32)
    c1 = c0.copy()
    speech = [([(0.5, 1.5)], [(0.5, 1.5)])] * 2
    y, breaks = JN.join_chunks([c0, c1], [0.25, 0.0], SR, speech, seed=5)
    assert len(breaks) == 1
    gap = breaks[0][1] - breaks[0][0]
    assert abs(gap + 0.1 + 0.06 - 0.25) < 2 / SR                          # kept tail + room tone + kept head = pause
    seg = y[int(breaks[0][0] * SR) + 50:int(breaks[0][1] * SR) - 50]
    assert np.abs(seg).max() > 0                                          # room tone, not digital silence
    y2, _ = JN.join_chunks([c0, c1], [0.25, 0.0], SR, speech, seed=5)
    assert np.array_equal(y, y2)                                          # seeded
    assert np.abs(y).max() <= C.JOIN_PEAK + 1e-6
    r1, r2 = JN.room_tone(1000, [np.ones(513)], SR, 1), JN.room_tone(1000, [np.ones(513)], SR, 2)
    assert len(r1) == 1000 and not np.array_equal(r1, r2)
    assert not JN.room_tone(100, [None], SR).any()
    f = JN.fade(np.ones(SR, np.float32), SR)
    assert f[0] == 0.0 and f[-1] == 0.0 and f[SR // 2] == 1.0


def test_postjoin_with_fake_words_and_vad():
    text = 'a ' * 120 + ', ' + 'b ' * 120 + '.'
    ch = CH.split_text(text)
    pad = np.zeros(int(0.2 * SR), np.float32)
    chunks = [np.concatenate([tone(2.0), pad]), np.concatenate([tone(2.0, 300), pad])]
    x = CH.bridge(chunks, [ch[0][1], 0.0])
    calls = []
    words = lambda w, lang: calls.append(lang) or [('w', 0.0, 2.0)]       # noqa: E731
    vad = lambda w, sr: [(0.0, 2.0)]                                      # noqa: E731
    y, breaks = JN.postjoin(x, SR, text, 'bho', words, vad, seed=1)
    assert breaks is not None and len(breaks) == 1 and calls == ['bho', 'bho']
    assert abs(len(y) / SR - (2.0 + ch[0][1] + 2.1)) < 0.02               # padding absorbed by the pause, heard gap = pause
    y1, b1 = JN.postjoin(tone(2.0), SR, 'short', 'hi', lambda w, lang: [('w', 0.5, 1.0)], lambda w, sr: [], seed=1)
    assert b1 == [] and abs(len(y1) / SR - (0.5 + 0.06 + 0.1)) < 0.02       # one call: only trimmed


# ---------------------------------------------------------------------------------------------- loudness
def _speechy(sr=SR, loud_from=None):
    """3 s of 'phrases' (noise bursts) with pauses; optionally the last phrase 12 dB louder, plus a click."""
    x = np.zeros(int(4.0 * sr), np.float32)
    for k, (a, b) in enumerate([(0.2, 1.0), (1.4, 2.2), (2.6, 3.6)]):
        amp = 0.05 * (4.0 if loud_from is not None and k >= loud_from else 1.0)
        x[int(a * sr):int(b * sr)] = amp * RNG.standard_normal(int(b * sr) - int(a * sr))
    return x


def test_phrase_stage_only_reduces():
    x = _speechy(loud_from=2)
    y, info = phrase_stage(x, SR)
    assert info['reference_db'] is not None
    assert max(r['gr'] for r in info['phrases']) > 5                      # the loud phrase is pulled down
    nz = np.abs(x) > 0
    assert np.all(np.abs(y[nz]) <= np.abs(x[nz]) + 1e-7)                 # gain never above 1
    q = np.zeros(SR, np.float32)
    assert phrase_stage(q + 1e-4, SR)[0] is not None


def test_event_stage_caps_clicks():
    x = _speechy()
    i = int(1.8 * SR)
    x[i:i + int(0.02 * SR)] = 0.9                                          # a click far above the median
    y, info = event_stage(x, SR)
    assert info['events'] and info['events'][0]['gr'] > 0
    assert np.abs(y[i:i + int(0.02 * SR)]).max() < 0.9
    assert np.all(np.abs(y) <= np.abs(x) + 1e-7)
    y0, info0 = event_stage(np.zeros(int(0.2 * SR), np.float32), SR)     # too few windows
    assert info0['median_db'] is None


def test_makeup_never_quieter_and_limited():
    import pyloudnorm as pyln
    orig = _speechy(loud_from=2)
    quiet = (orig * 0.3).astype(np.float32)
    y, info = makeup_stage(quiet, orig, SR)
    m = pyln.Meter(SR)
    assert m.integrated_loudness(y) >= m.integrated_loudness(orig) - C.MAKEUP_TOLERANCE_LU - 1e-6
    assert np.abs(y).max() <= C.MAKEUP_CEILING + 1e-6 and info['gain_db'] > 0
    loud = (orig * 1.5).astype(np.float32)
    y2, info2 = makeup_stage(loud, orig, SR)
    assert info2['gain_db'] == 0.0
    y3, info3 = process(quiet, orig, SR)
    assert m.integrated_loudness(y3) >= m.integrated_loudness(orig) - C.MAKEUP_TOLERANCE_LU - 1e-6
    assert len(y3) == len(orig)


def test_limiter_ceiling():
    x = np.concatenate([np.zeros(100), np.ones(200) * 2.0, -1.5 * np.ones(50), np.zeros(100)]).astype(np.float32)
    y, g = limit(x, SR, 0.9)
    assert np.abs(y).max() <= 0.9 + 1e-6 and g.max() <= 1.0
    z, g2 = limit(0.5 * x / 2, SR, 0.9)
    assert np.array_equal(z, 0.5 * x / 2) and g2.min() == 1.0


# ---------------------------------------------------------------------------------------------- donor ranking
def _fake_bank():
    rng = np.random.default_rng(1)
    langs = np.array(['hi'] * 4 + ['bho'] * 4)
    genders = np.array(['f', 'f', 'm', 'm'] * 2)
    emb = DN.unit(rng.standard_normal((8, 4)).astype(np.float32))
    means = {'hi': np.zeros(4, np.float32), 'bho': np.zeros(4, np.float32), 'en': np.zeros(4, np.float32)}
    return langs, genders, emb, means


def test_donor_ranking():
    langs, genders, emb, means = _fake_bank()
    guard = {'hi': 0.999, 'bho': 0.999}
    q = emb[4] * 0.8 + emb[5] * 0.2
    idx, sc = DN.rank_donors(q, 'en', 'bho', langs, emb, means, guard)
    assert set(idx) == {4, 5, 6, 7}                                        # target language only, both genders
    assert list(sc) == sorted(sc, reverse=True)
    assert np.allclose(sc, DN.unit(emb[idx]) @ DN.unit(q))
    idx2, _ = DN.rank_donors(emb[4], 'en', 'bho', langs, emb, means, guard)
    assert 4 not in idx2 and set(idx2) == {5, 6, 7}                        # same-person guard removes the twin
    mu = {**means, 'bho': emb[5] * 0.5, 'en': emb[4] * 0.3}                # centring changes the ranking inputs
    _, sc3 = DN.rank_donors(q, 'en', 'bho', langs, emb, mu, guard)
    want = DN.unit(emb[[4, 5, 6, 7]] - mu['bho']) @ DN.unit(q - mu['en'])
    assert np.allclose(sorted(sc3, reverse=True), sorted(want, reverse=True))


def test_pick_on_fake_bank():
    import pandas as pd
    langs, genders, emb, means = _fake_bank()
    tab = pd.DataFrame({'speaker': [f's{i}' for i in range(8)], 'lang': langs, 'gender': genders,
                        'clips': [[f'c{i}a', f'c{i}b'] for i in range(8)], 'texts': [['t1', 't2']] * 8})
    with tempfile.TemporaryDirectory() as t:
        b = DN.Bank(tab, emb, means, {'hi': 0.999, 'bho': 0.999}, Path(t))
        p = DN.pick(b, emb[6] * 0.9 + emb[7] * 0.1, 'en', 'bho')
        assert p['speaker'] in ('s6', 's7') and p['gender'] == 'm' and p['clips'] == [f"c{p['row']}a", f"c{p['row']}b"]
        assert b.clip_path('vaani|bho|x|1|2') == Path(t) / 'clips' / 'vaani_bho_x_1_2.wav'
        try:
            DN.pick(DN.Bank(tab, emb, means, {'hi': -2.0, 'bho': -2.0}, Path(t)), emb[6], 'en', 'bho')
            raise AssertionError('expected an error')
        except RuntimeError:
            pass


# ---------------------------------------------------------------------------------------------- wrappers, batch
def test_subprocess_wrappers_fail_clearly():
    from src.inference import convert, denoise
    old = C.WORK_DIR
    with tempfile.TemporaryDirectory() as t:
        C.WORK_DIR = Path(t)
        try:
            for fn in (lambda: denoise.run_denoise([{'src': 'a.wav', 'out': f'{t}/o.wav'}], python='/nonexistent/py'),
                       lambda: convert.run_conversions([{'src': 'a', 'ref': 'b', 'out': f'{t}/o.wav'}], 'ck.pth',
                                                       python='/nonexistent/py')):
                try:
                    fn()
                    raise AssertionError('expected SystemExit')
                except SystemExit as e:
                    assert 'P2_' in str(e)
            denoise.run_denoise([{'src': 'a.wav', 'out': __file__}], python='/nonexistent/py')   # all done: no call
        finally:
            C.WORK_DIR = old
    assert (C.GIT_STUB_DIR / 'git').exists() and (C.SEEDVC_STUBS / 'munch' / '__init__.py').exists()


def test_batch_reader_and_picks_file():
    from src.inference.cli import read_batch
    from src.inference.pipeline import file_id, write_picks
    with tempfile.TemporaryDirectory() as t:
        e = Path(t) / 'e.wav'
        e.write_bytes(b'RIFF0000')
        p = Path(t) / 'items.csv'
        with open(p, 'w', newline='', encoding='utf-8') as fh:
            w = csv.writer(fh)
            w.writerow(['enrollment', 'enroll_lang', 'text', 'lang', 'key'])
            w.writerow(['e.wav', 'hi', ' text, one ', 'bho', 'k|1'])
        it = read_batch(p, Path(t) / 'out')[0]
        assert it['enrollment'] == str(e.resolve()) and it['out'].endswith('k_1.wav') and 'gender' not in it
        assert it['text'] == ' text, one '                                      # the raw text, as given
        with open(p, 'w', newline='', encoding='utf-8') as fh:                   # a transcript column is dropped;
            w = csv.writer(fh)                                                    # a relative out is under out-dir
            w.writerow(['enrollment', 'enrollment_text', 'enroll_lang', 'text', 'lang', 'key', 'out'])
            w.writerow(['e.wav', 'नमस्ते', 'hi', 't', 'hi', 'T1/i1', 'T1/i1.wav'])
        it = read_batch(p, Path(t) / 'out')[0]
        assert 'enrollment_text' not in it and it['out'] == str(Path(t) / 'out' / 'T1' / 'i1.wav')
        with open(p, 'w', newline='', encoding='utf-8') as fh:
            csv.writer(fh).writerows([['enrollment', 'text', 'lang', 'key'], ['e.wav', 't', 'hi', 'k']])
        try:
            read_batch(p, Path(t) / 'out')
            raise AssertionError('expected SystemExit (no enroll_lang)')
        except SystemExit as err:
            assert 'enroll_lang' in str(err)
        assert len(file_id(e)) == 16 and file_id(e) == file_id(e)
        pk = [{'enrollment': 'e.wav', 'enroll_lang': 'hi', 'lang': 'bho',
               'donor': 'd', 'donor_gender': 'f', 'score': 0.5, 'n_candidates': 3, 'clips': ['c1'], 'texts': ['त']}]
        write_picks(pk, Path(t) / 'picks.csv')
        r = list(csv.DictReader(open(Path(t) / 'picks.csv', encoding='utf-8')))[0]
        assert json.loads(r['clips']) == ['c1'] and r['donor'] == 'd' and float(r['score']) == 0.5
        # another slice of the same batch: its rows are merged, a row with the same key is replaced, none is lost
        write_picks([{**pk[0], 'lang': 'hi', 'donor': 'h'}, {**pk[0], 'donor': 'd2'}], Path(t) / 'picks.csv')
        rows = list(csv.DictReader(open(Path(t) / 'picks.csv', encoding='utf-8')))
        assert [(x['lang'], x['donor']) for x in rows] == [('bho', 'd2'), ('hi', 'h')]
        assert not list(Path(t).glob('.picks.csv.*.tmp'))


def test_wav_writes_are_atomic_and_unchanged():
    """write_pcm16 / write_wav_atomic give the bytes of a plain sf.write and leave no temporary file behind."""
    import soundfile as sf
    from include.audio import write_pcm16, write_wav_atomic
    x = (np.sin(np.arange(4800) / 7.0) * 0.3).astype(np.float32)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        sf.write(str(t / 'plain.wav'), x, 24000, subtype='PCM_16')
        write_pcm16(t / 'atomic.wav', x, 24000)
        assert (t / 'atomic.wav').read_bytes() == (t / 'plain.wav').read_bytes()
        sf.write(str(t / 'plain_f.wav'), x, 16000, subtype='FLOAT')
        write_wav_atomic(t / 'atomic_f.wav', x, 16000, 'FLOAT')
        assert (t / 'atomic_f.wav').read_bytes() == (t / 'plain_f.wav').read_bytes()
        assert sorted(p.name for p in t.iterdir()) == ['atomic.wav', 'atomic_f.wav', 'plain.wav', 'plain_f.wav']



# ---------------------------------------------------------------------------------------------- enrollment transcript
def test_enrollment_transcript_routing_cache_and_release():
    import gc
    import weakref
    import soundfile as sf
    from src.inference import transcript as TR

    class FakeIndic:
        calls = []

        def __call__(self, audio, lang):
            FakeIndic.calls.append((Path(audio).name, lang))
            if Path(audio).name == 'long.wav':
                raise ValueError('clip longer than 30.0 s')
            return '' if Path(audio).name == 'quiet.wav' else f'indic {lang}'

    made, refs = [], []

    def indic_factory():
        a = FakeIndic()
        made.append(1)
        refs.append(weakref.ref(a))
        return a
    wcalls = []

    def words_factory():
        wcalls.append(1)
        return lambda wav, lang: [(' w1', 0.0, 0.5), (f' {lang}', 0.6, 1.0)]
    with tempfile.TemporaryDirectory() as t:
        for n in ('h', 'ta', 'en', 'long', 'quiet'):
            sf.write(f'{t}/{n}.wav', np.zeros(2400, np.float32), SR)
        ents = [{'audio': f'{t}/{n}.wav', 'lang': lang, 'cache': TR.cache_path('processed', n, lang, root=t)}
                for n, lang in (('h', 'hi'), ('ta', 'ta'), ('en', 'en'), ('long', 'hi'), ('quiet', 'ta'), ('h', 'hi'))]
        r = TR.transcribe(ents, indic_factory, words_factory)
        assert [x['text'] for x in r] == ['indic hi', 'indic ta', 'w1 en', 'w1 hi', 'w1 ta', 'indic hi']
        assert r[0]['asr'].startswith('indic-transcribe-flex@') and r[2]['asr'].startswith('whisper-large-v3@')
        assert 'fallback' in r[3]['asr'] and 'fallback' in r[4]['asr']
        assert made == [1] and wcalls == [1] and len(FakeIndic.calls) == 4        # duplicate enrollment: once
        gc.collect()
        assert refs[0]() is None                                                  # the indic model was released
        assert json.loads(Path(ents[0]['cache']).read_text(encoding='utf-8'))['text'] == 'indic hi'
        r2 = TR.transcribe(ents, indic_factory, words_factory)                    # all cached: no model loaded
        assert r2 == r and made == [1] and wcalls == [1]
        en_only = [{'audio': f'{t}/en.wav', 'lang': 'en', 'cache': TR.cache_path('original', 'en', 'en', root=t)}]
        TR.transcribe(en_only, indic_factory, words_factory)
        assert made == [1]                                                        # English never loads the indic ASR
        try:
            TR.transcribe([{'audio': 'x', 'lang': 'bho', 'cache': f'{t}/x.json'}], indic_factory, words_factory)
            raise AssertionError('expected SystemExit (bho is not an enrollment language)')
        except SystemExit:
            pass
    assert C.ENROLL_ASR == {'hi': 'indic-transcribe-flex', 'ta': 'indic-transcribe-flex', 'en': 'whisper-large-v3'}



# ---------------------------------------------------------------------------------------------- output lock
def test_check_outputs():
    import soundfile as sf
    from src.inference.check_outputs import check
    with tempfile.TemporaryDirectory() as t:
        out = Path(t) / 'out'
        (out / 'T').mkdir(parents=True)
        text = 'नमस्ते आप कैसे हैं'
        items = [{'key': f'T/{k}', 'text': text, 'lang': 'hi', 'out': str(out / 'T' / f'{k}.wav')}
                 for k in ('ok', 'missing', 'silent', 'rate', 'stereo', 'short', 'float')]
        sf.write(out / 'T' / 'ok.wav', tone(2.0), SR, subtype='PCM_16')
        sf.write(out / 'T' / 'silent.wav', np.zeros(2 * SR, np.float32), SR, subtype='PCM_16')
        sf.write(out / 'T' / 'rate.wav', tone(2.0, sr=16000), 16000, subtype='PCM_16')
        sf.write(out / 'T' / 'stereo.wav', np.stack([tone(2.0)] * 2, 1), SR, subtype='PCM_16')
        sf.write(out / 'T' / 'short.wav', tone(0.1), SR, subtype='PCM_16')
        sf.write(out / 'T' / 'float.wav', tone(2.0), SR, subtype='FLOAT')
        sf.write(out / 'T' / 'extra.wav', tone(2.0), SR, subtype='PCM_16')
        problems, warnings, rows = check(items, out)
        bad = {k for k, _ in problems}
        assert bad == {'T/missing', 'T/silent', 'T/rate', 'T/stereo', 'T/short', 'T/float', '-'}, problems
        assert any('extra.wav' in p for _, p in problems)
        assert [r['file'] for r in rows if r['key'] == 'T/ok'] == ['T/ok.wav'] and len(rows[0]['sha256']) == 64
        dup = items[:1] + [{**items[0], 'key': 'T/other'}]
        assert any('share one output' in p for _, p in check(dup, out)[0])


def test_prepare_inputs_layouts():
    import soundfile as sf
    from src.inference.prepare_inputs import prepare

    def wav(p):
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, tone(1.0, sr=16000), 16000, subtype='PCM_16')

    def table(p, rows):
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, 'w', newline='', encoding='utf-8') as fh:
            csv.writer(fh).writerows(rows)
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        # team A: speakers table + sentence table with a speaker column and item ids; answers/ ignored
        wav(d / 'A' / 'inputs' / 'enroll' / 's1.wav')
        table(d / 'A' / 'inputs' / 'speakers.csv', [['speaker_id', 'enrollment', 'Language'],
                                                    ['s1', 'enroll/s1.wav', 'Hindi']])
        table(d / 'A' / 'inputs' / 'sentences.csv', [['item_id', 'speaker_id', 'text', 'target_language'],
                                                     ['i1', 's1', ' Hello, Ravi! ', 'English'],
                                                     ['i2', 's1', 'வணக்கம்', 'ta']])
        table(d / 'A' / 'answers' / 'refs.csv', [['item_id', 'speaker_id', 'text', 'target_language', 'audio'],
                                                 ['zz', 's1', 'x', 'hi', 'nope.wav']])
        # team B: one sentence table without speakers (crossed), no enrollment language (deduced), audio by stem
        wav(d / 'B' / 'part2' / 'inputs' / 'p.wav')
        table(d / 'B' / 'part2' / 'inputs' / 'speakers.csv', [['speaker_id'], ['p']])
        table(d / 'B' / 'part2' / 'inputs' / 'sentences.csv', [['sentence_id', 'text', 'language'],
                                                               ['x1', 'नमस्ते', 'hi'], ['x2', 'hello', 'en']])
        # own team: excluded
        wav(d / '8511' / 'inputs' / 'o.wav')
        table(d / '8511' / 'inputs' / 'items.csv', [['item_id', 'enrollment', 'enroll_lang', 'text', 'lang'],
                                                    ['o1', 'o.wav', 'hi', 'x', 'ta']])
        rows, rep = prepare(d, '8511')
        assert [r['key'] for r in rows] == ['A/i1', 'A/i2', 'B/x1', 'B/x2']
        r = {x['key']: x for x in rows}
        assert r['A/i1']['text'] == ' Hello, Ravi! ' and r['A/i1']['lang'] == 'en'       # raw text kept
        assert r['A/i1']['enroll_lang'] == 'hi' and r['A/i1']['enroll_lang_source'] == 'given'
        assert r['A/i1']['out'] == 'A/i1.wav' and Path(r['A/i1']['enrollment']).name == 's1.wav'
        assert r['B/x1']['enroll_lang'] == 'ta' and r['B/x1']['enroll_lang_source'] == 'deduced'
        assert rep['teams'] == ['A', 'B'] and rep['decisions']['own team excluded'] == 1
        table(d / 'C' / 'items.csv', [['item_id', 'enrollment', 'enroll_lang', 'text', 'lang'],
                                      ['c1', 'missing.wav', 'hi', 'x', 'ta']])
        try:
            prepare(d, '8511')
            raise AssertionError('expected SystemExit (enrollment missing)')
        except SystemExit as e:
            assert 'C/c1' in str(e)


def _wav(p):
    import soundfile as sf
    p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(p, tone(1.0, sr=16000), 16000, subtype='PCM_16')


def _table(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w', newline='', encoding='utf-8') as fh:
        csv.writer(fh).writerows(rows)


def _mock_set(d):
    """One team's Part 2 set in the items / speakers / answers layout: d/inputs/{items,speakers,sentences}.csv + WAVs, d/answers/."""
    _wav(d / 'inputs' / 'spkA_enroll_hi.wav')
    _wav(d / 'inputs' / 'spkB_enroll_ta.wav')
    _table(d / 'inputs' / 'speakers.csv', [['speaker_id', 'enrollment_language', 'audio', 'duration_sec'],
                                           ['spkA', 'hi', 'spkA_enroll_hi.wav', '1.0'],
                                           ['spkB', 'ta', 'spkB_enroll_ta.wav', '1.0']])
    _table(d / 'inputs' / 'sentences.csv', [['sentence_id', 'language', 'text'], ['E01', 'en', 'Hello there.'],
                                            ['T01', 'ta', 'வணக்கம்'], ['H01', 'hi', 'नमस्ते']])
    _table(d / 'inputs' / 'items.csv',
           [['item_id', 'speaker_id', 'enrollment_language', 'target_language', 'enrollment_audio', 'sentence_id',
             'text'],
            ['spkA_E01', 'spkA', 'hi', 'en', 'spkA_enroll_hi.wav', 'E01', 'Hello there.'],
            ['spkA_T01', 'spkA', 'hi', 'ta', 'spkA_enroll_hi.wav', 'T01', 'வணக்கம்'],
            ['spkB_H01', 'spkB', 'ta', 'hi', 'spkB_enroll_ta.wav', 'H01', 'नमस्ते']])
    for i in ('spkA_E01', 'spkA_T01', 'spkB_H01'):
        _wav(d / 'answers' / f'{i}.wav')
    _table(d / 'answers' / 'references.csv', [['item_id', 'speaker_id', 'sentence_id', 'language', 'audio'],
                                              ['spkA_E01', 'spkA', 'E01', 'en', 'spkA_E01.wav'],
                                              ['spkA_T01', 'spkA', 'T01', 'ta', 'spkA_T01.wav'],
                                              ['spkB_H01', 'spkB', 'H01', 'hi', 'spkB_H01.wav']])


def test_prepare_inputs_mock_layout_relative_paths():
    """One team's set (items / speakers / answers layout): refused without --team-id; with it, keys team/item, enrollment relative to
    --inputs, inputs_dir relative to the CSV, and the cli's batch reader finds the enrollment."""
    from src.inference.cli import read_batch
    from src.inference.prepare_inputs import prepare, write_items
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / 'released'
        _mock_set(d)
        try:
            prepare(d, '8511')
            raise AssertionError('expected SystemExit (one set without --team-id)')
        except SystemExit as e:
            assert '--team-id' in str(e)
        rows, rep = prepare(d, '8511', team_id='T0001')
        assert rep['teams'] == ['T0001'] and [r['key'] for r in rows] == ['T0001/spkA_E01', 'T0001/spkA_T01',
                                                                         'T0001/spkB_H01']
        assert all(not Path(r['enrollment']).is_absolute() for r in rows)
        assert rows[0]['enrollment'] == 'inputs/spkA_enroll_hi.wav' and rows[0]['out'] == 'T0001/spkA_E01.wav'
        out = Path(t) / 'outputs' / 'part2' / 'items.csv'
        write_items(rows, out, d)
        text = out.read_text(encoding='utf-8')
        assert t not in text                                                 # no absolute path in the CSV
        its = read_batch(out, Path(t) / 'outputs' / 'part2' / 'final')
        assert its[0]['enrollment'] == str((d / 'inputs' / 'spkA_enroll_hi.wav').resolve())
        assert its[2]['enroll_lang'] == 'ta' and its[0]['out'].endswith('final/T0001/spkA_E01.wav')


def test_prepare_part1_voice_selection():
    """30 pooled Bhojpuri sentences of EVERY Bhojpuri team (ours too: Appendix A part1_sentences has no "except your
    own") and the one speaker of a team outside Bhojpuri, PS Appendix A, reproducible."""
    from src.evaluation.bootstrap import ps_select
    from src.inference.cli import read_batch
    from src.inference.prepare_part1_voice import build, write_items
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        for team, n in (('B0', 10), ('B1', 25), ('B2', 20)):                   # our own (B0) and two other teams'
            _table(d / 'p1' / team / 'sentences.csv', [['sentence_id', 'language', 'text']] +
                   [[f's{i:03d}', 'bho', f'{team} वाक्य {i} hello'] for i in range(n)] + [['x1', 'hi', 'not bho']])
        for team, spks in (('B0', [('o', 'hi')]), ('B1', [('b', 'hi')]), ('H1', [('h1', 'hi'), ('h2', 'ta')]), ('E1', [('e1', 'en')])):
            for s, el in spks:
                _wav(d / 'p2' / team / 'inputs' / f'{s}.wav')
            _table(d / 'p2' / team / 'inputs' / 'speakers.csv',
                   [['speaker_id', 'enrollment_language', 'audio']] + [[s, el, f'{s}.wav'] for s, el in spks])
        rows, rep = build(d / 'p1', d / 'p2', 7, own_team='B0')
        keys = [f'{tm}/s{i:03d}' for tm, n in (('B0', 10), ('B1', 25), ('B2', 20)) for i in range(n)]
        assert len(rows) == 30 and [r['key'] for r in rows] == ps_select(keys, 'part1_sentences', 30, 7)
        assert rep['sentence_candidates'] == 55 and rep['own_sentences_in_pool'] == 10    # hi rows skipped too
        own = sum(r['team_id'] == 'B0' for r in rows)
        assert rep['own_sentences_selected'] == own and 'B0' in rep['part1_teams']
        assert [r['key'] for r in rows] == [r['key'] for r in build(d / 'p1', d / 'p2', 7, own_team=None,
                                                                     part1_teams=['B0'])[0]]   # --own-team changes no sentence
        spk = ps_select(['E1/e1', 'H1/h1', 'H1/h2'], 'part1_speaker', 1, 7)[0]  # B0's and B1's are not candidates
        assert rep['speaker'] == spk and {r['speaker'] for r in rows} == {spk} and rep['speaker_candidates'] == 3
        assert all(r['lang'] == 'bho' and r['out'] == f"{r['key']}.wav" for r in rows)
        assert rows == build(d / 'p1', d / 'p2', 7, own_team='B0')[0]          # reproducible
        assert [r['key'] for r in build(d / 'p1', d / 'p2', 8, own_team='B0')[0]] != [r['key'] for r in rows]
        out = d / 'outputs' / 'part1' / 'voice' / 'items.csv'
        write_items(rows, out, d / 'p2')
        assert t not in out.read_text(encoding='utf-8')
        its = read_batch(out, d / 'outputs' / 'part1' / 'voice' / 'final')
        assert len(its) == 30 and all(Path(i['enrollment']).is_file() for i in its)
        rows_all, rep_all = build(d / 'p1', d / 'p2' / 'B1', 7, own_team='B0', speakers_team='B1')
        assert rep_all['speaker'] == 'B1/b'                                    # no speaker outside Bhojpuri: any
        rej = [r['key'] for r in rows[:2]]                                     # --drop: listeners rejected two
        rows_d, rep_d = build(d / 'p1', d / 'p2', 7, own_team='B0', drop=rej)
        rest = [k for k in keys if k not in rej]
        assert [r['key'] for r in rows_d] == ps_select(rest, 'part1_sentences', 30, 7)   # the next in hash order
        assert [r['key'] for r in rows_d][:28] == [r['key'] for r in rows][2:] and rep_d['dropped'] == sorted(rej)


def test_speed_default_leaves_generation_calls_unchanged():
    import inspect
    from src.inference import pipeline as PL
    from src.inference.synthesize import generate_long

    class FakeModel:
        def __init__(self):
            self.calls = []

        def generate(self, **kw):
            self.calls.append(kw)
            return [np.zeros(2400, dtype=np.float32)]
    text = ' '.join(['यह एक लंबा वाक्य है, जिसमें कई शब्द हैं।'] * 6)
    assert C.SPEED == 1.0 and inspect.signature(PL.run).parameters['speed'].default == C.SPEED
    assert inspect.signature(generate_long).parameters['speed'].default == C.SPEED
    a, b = FakeModel(), FakeModel()
    xa, pa = generate_long(a, text, 'hi', 'VP', 7)               # the evaluated system (no speed given)
    xb, pb = generate_long(b, text, 'hi', 'VP', 7, speed=1.0)
    assert pa == pb == CH.split_text(text, C.MAX_W) and len(pa) > 1
    assert a.calls == b.calls and np.array_equal(xa, xb)
    assert all(c['speed'] == 1.0 and c['num_step'] == C.NUM_STEP and c['denoise'] == C.DENOISE_FLAG for c in a.calls)
    f = FakeModel()                                                # faster: longer chunks allowed (estimate x 1/s)
    _, pf = generate_long(f, text, 'hi', 'VP', 7, speed=1.25)
    assert all(c['speed'] == 1.25 for c in f.calls) and pf == CH.split_text(text, C.MAX_W * 1.25)
    assert all(CH.weight(t) * C.SPW / 1.25 <= 1.3 * C.MAX_SEC for t, _ in pf)


def test_preprocess_skips_a_failing_enrollment():
    """An enrollment whose loudness stage raises (e.g. almost silent) is recorded and left out; the others go on."""
    import src.inference.denoise as DE
    import src.inference.loudness.run as LR
    import src.inference.pipeline as PL
    saved = DE.run_denoise, LR.process_file, C.WORK_DIR
    with tempfile.TemporaryDirectory() as d:
        good, bad = Path(d) / 'good.wav', Path(d) / 'bad.wav'
        write_pcm16(good, tone(2.0))
        write_pcm16(bad, np.zeros(SR, np.float32))

        def fake_process(den, orig, out):
            if str(orig) == str(bad):
                raise ValueError('integrated loudness is -inf')
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_bytes(b'x')
        try:
            DE.run_denoise, LR.process_file, C.WORK_DIR = (lambda jobs, seed=0: None), fake_process, Path(d) / 'w'
            failed = {}
            out = PL.preprocess([good, bad], failed=failed)
            assert list(out) == [str(good)] and list(failed) == [str(bad)] and 'loudness' in failed[str(bad)]
            try:                                                         # without the dict it still raises
                PL.preprocess([bad])
                raise AssertionError('expected ValueError')
            except ValueError:
                pass
        finally:
            DE.run_denoise, LR.process_file, C.WORK_DIR = saved


if __name__ == '__main__':
    tests_ = [(n, f) for n, f in list(globals().items()) if n.startswith('test_') and callable(f)]
    for n, f in tests_:
        f()
        print('ok', n)
    print(f'ALL PASS ({len(tests_)} tests)')
