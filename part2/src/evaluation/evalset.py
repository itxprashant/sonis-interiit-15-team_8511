"""Evaluation sets.

    python -m src.evaluation.evalset v4      -> EVAL_DIR/v4b/items_v4.json + enroll/   (hi / ta / en, 360 items)
    python -m src.evaluation.evalset v4b     -> EVAL_DIR/v4b/items.json                 (+ 360 Bhojpuri items)
    python -m src.evaluation.evalset testsets --enrollees <items.json>  -> EVAL_DIR/testsets/items_<set>.json

v4: per enrollment language 2 female + 2 male held-out dev speakers with >= 11 s of 1.5-15 s transcribed clips
(numpy default_rng(4) shuffle); enrollment = the speaker's clips in clip_id order joined with 0.3 s gaps until >= 10 s
(a clip passing 25 s is skipped); 10 target sentences per language (5-20 words, no digit; hi / ta no Latin letter)
from OTHER held-out speakers. Each speaker x 3 targets x 10 sentences.
v4b: + every v4 enrollee x 30 held-out Bhojpuri sentences: clips of held-out Vaani dev speakers that are in the
BASELINE manifest, 5-20 words, text in no training manifest of either system, one per speaker in sha256("0|bho_sent|
clip_id") order, 15 with a Latin-script word and 15 without. text = romanized form (PS format), text_alt = all
Devanagari (the CER reference, since Whisper is forced to Hindi).
Test sets: the team's test sentences (normalised column = what the system speaks); gold = 1 enrollee per sentence
(rotated over a default_rng(0) permutation), handwritten / hard = 2 female + 2 male enrollees per sentence.
"""
import argparse
import io
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from include import config as C  # noqa: E402
from include.seeding import add_seed_argument, seed_everything  # noqa: E402
from include.text import hkey, safe  # noqa: E402
from src.evaluation import settings as S  # noqa: E402

V4B = S.EVAL_DIR / 'v4b'


def ok_sentence(t, lang):
    n = len(str(t).split())
    if not S.SENT_WORDS[0] <= n <= S.SENT_WORDS[1] or re.search(r'\d', str(t)):
        return False
    return not (lang in ('hi', 'ta') and re.search(r'[A-Za-z]', str(t)))


def clip_wav(r):
    """A manifest row's audio (parquet blob) as 24 kHz peak-normalised float32."""
    import librosa
    import pyarrow.parquet as pq
    import soundfile as sf
    from include.audio import peak
    blob = pq.ParquetFile(C.DATA_DIR / r.parquet).read_row_group(int(r.rg), columns=[r.audio_col]).column(0)[int(r.idx)]
    blob = blob.as_py()['bytes']
    try:
        wav, sr = sf.read(io.BytesIO(blob), dtype='float32', always_2d=True)
        wav = wav.mean(1)
    except Exception:
        wav, sr = librosa.load(io.BytesIO(blob), sr=None, mono=True)
    if sr != C.SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=C.SR)
    return peak(wav)


def join_until(durations, lo=S.ENR_MIN_S, hi=S.ENR_MAX_S, gap=C.GAP_S):
    """Indices of the clips joined (in order, gap between) until the joined length reaches lo s; a clip that would
    pass hi s is skipped. Pure: used by build_v4 and the tests."""
    used, tot = [], 0.0
    for i, d in enumerate(durations):
        if used and tot + d > hi:
            continue
        used.append(i)
        tot += d + gap
        if tot - gap >= lo:
            break
    return used


def build_v4():
    import soundfile as sf
    from include.audio import GAP
    rng = np.random.default_rng(S.V4_SEED)
    dev = pd.read_parquet(S.DEV_MANIFEST)
    dev = dev[dev.transcribed & dev.duration.between(*S.DEV_CLIP_S)]
    spk = dev.groupby(['lang', 'speaker']).agg(dur=('duration', 'sum'), gender=('gender', 'first')).reset_index()
    nat_ok = dev[dev.duration.between(3, 10)].groupby('speaker').duration.sum()
    chosen, native_en = {}, {}
    for lang in C.ENROLL_LANGS:
        for g in ('female', 'male'):
            c = spk[(spk.lang == lang) & (spk.gender == g) & (spk.dur >= S.ENR_MIN_S + 1)].speaker.tolist()
            rng.shuffle(c)
            chosen.update({s: (lang, g) for s in c[:S.V4_PER_GENDER]})
            if lang == 'en':        # round 1 reserved the next English speaker per gender (never a target source)
                native_en[g] = [s for s in c[S.V4_PER_GENDER:] if nat_ok.get(s, 0) >= 12][0]
    used_spk = set(chosen) | set(native_en.values())
    sents = {}
    for lang in C.ENROLL_LANGS:
        pool = sorted({t for t in dev[(dev.lang == lang) & ~dev.speaker.isin(used_spk)].text if ok_sentence(t, lang)})
        rng.shuffle(pool)
        sents[lang] = pool[:S.V4_N_SENT]
    (V4B / 'enroll').mkdir(parents=True, exist_ok=True)
    items = []
    for s, (lang, g) in chosen.items():
        rows = list(dev[dev.speaker == s].sort_values('clip_id').itertuples())
        stem = f'{lang}_{g[0]}_{safe(s)[-10:]}'
        idx = join_until([r.duration for r in rows])
        used = [rows[i] for i in idx]
        parts = []
        for r in used:
            parts += [clip_wav(r), GAP]
        path = V4B / 'enroll' / f'{stem}.wav'
        sf.write(path, np.concatenate(parts[:-1]), C.SR, subtype='PCM_16')
        etext = ' '.join(r.text.strip() for r in used)
        for tgt in C.ENROLL_LANGS:
            for i, t in enumerate(sents[tgt]):
                items.append({'key': f'{stem}|{lang}>{tgt}|{i:02d}', 'speaker': stem, 'gender': g, 'src': lang,
                              'tgt': tgt, 'dgroup': f'{lang}→{tgt}', 'text': t, 'text_alt': '', 'enroll': str(path),
                              'enroll_text': etext})
    (V4B / 'items_v4.json').write_text(json.dumps(items, ensure_ascii=False, indent=1))
    print(f'v4: {len(chosen)} enrollees, {len(items)} items')


def pick_bho_sentences(dev, base_ids, seen, n=S.BHO_N_SENT, seed=S.BHO_SEED):
    """The held-out Bhojpuri sentences (pure on the given tables; see the module docstring)."""
    d = dev[dev.pair_id.isin(base_ids) & ~dev.text.isin(seen)].copy()
    d['nw'] = d.text.str.split().str.len()
    d = d[d.nw.between(*S.SENT_WORDS)]
    d['latin'] = d.text.str.contains(r'[A-Za-z]')
    d['h'] = [hkey(f'{seed}|bho_sent|{c}') for c in d.clip_id]
    d = d.sort_values('h').groupby('speaker').head(1)
    pick = pd.concat([d[d.latin].head(n // 2), d[~d.latin].head(n - n // 2)])
    if len(pick) < n:
        raise SystemExit(f'only {len(pick)} Bhojpuri sentences')
    return pick.sort_values('clip_id')


def build_v4b():
    v4 = json.loads((V4B / 'items_v4.json').read_text())
    dev = pd.read_parquet(S.BHO_DEV_MANIFEST)
    base_ids = set(pd.read_parquet(S.BHO_BASELINE_CENSUS).pair_id)
    seen = set()
    for f in S.TRAIN_TEXT_MANIFESTS:
        d = pd.read_parquet(f)
        seen |= set(d.text) | set(d.text_alt)
    pick = pick_bho_sentences(dev, base_ids, seen)
    enr = {}
    for it in v4:
        enr.setdefault(it['speaker'], it)
    bho = []
    for spk, e in enr.items():
        for j, r in enumerate(pick.itertuples()):
            bho.append({'key': f"{spk}|{e['src']}>bho|{j:02d}", 'speaker': spk, 'gender': e['gender'], 'src': e['src'],
                        'tgt': 'bho', 'dgroup': f"{e['src']}→bho", 'text': r.text, 'text_alt': r.text_alt or r.text,
                        'enroll': e['enroll'], 'enroll_text': e['enroll_text'], 'sent_latin': bool(r.latin)})
    (V4B / 'items.json').write_text(json.dumps(v4 + bho, ensure_ascii=False, indent=1))
    print(f'v4b: {len(v4)} + {len(bho)} Bhojpuri items')


def build_testsets(enrollees_json):
    its = json.loads(Path(enrollees_json).read_text())
    enr = {}
    for it in its:
        enr.setdefault(it['speaker'], (it['enroll'], it['enroll_text'], it['src'], it['gender']))
    spk = sorted(enr)
    fem = [s for s in spk if enr[s][3].startswith('f')]
    mal = [s for s in spk if enr[s][3].startswith('m')]
    rng = np.random.default_rng(S.TESTSET_SEED)
    out_dir = S.EVAL_DIR / 'testsets'
    out_dir.mkdir(parents=True, exist_ok=True)
    for tset in S.TESTSETS:
        src = S.TESTSET_DIR / f'{tset}_sentences.csv'
        d = pd.read_csv(src, encoding='utf-8-sig')
        d = d[d.normalised.notna()]
        out, order = [], list(rng.permutation(len(spk)))
        for i, r in enumerate(d.itertuples()):
            spks = ([spk[order[i % len(spk)]]] if tset == 'gold' else
                    list(rng.choice(fem, 2, replace=False)) + list(rng.choice(mal, 2, replace=False)))
            for s in spks:
                e, et, el, g = enr[s]
                out.append({'key': f'{tset}|{r.id}|{s}', 'id': r.id, 'tset': tset, 'tgt': str(r.pair).split('-')[0],
                            'slice': getattr(r, 'slice', ''), 'text': str(r.normalised), 'speaker': str(s),
                            'gender': g, 'src': el, 'enroll': e, 'enroll_text': et})
        (out_dir / f'items_{tset}.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
        print(f'{tset}: {len(d)} sentences -> {len(out)} items')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['v4', 'v4b', 'testsets'])
    ap.add_argument('--enrollees', help='testsets: an items JSON whose enrollees voice the test sentences')
    add_seed_argument(ap)
    a = ap.parse_args()
    seed_everything(a.seed)
    {'v4': build_v4, 'v4b': build_v4b}.get(a.stage, lambda: build_testsets(a.enrollees))()


if __name__ == '__main__':
    main()
