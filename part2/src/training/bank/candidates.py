"""hi / ta / en donor CANDIDATES of the bank and the same-person guard thresholds (shared by both systems).

  python -m src.training.bank.candidates plan                     CPU  -> shared/codebook/{candidates,trials,export}.parquet
  python -m src.training.bank.candidates export --part k --parts N CPU  decode clips (shared/wav), write native parts
                                                                        (codebook/raw/) and trial segments (codebook/alt/)
  python -m src.training.bank.candidates embed                    GPU  ECAPA of raw/ and alt/ -> codebook/emb_ecapa.npz
  python -m src.training.bank.candidates guard                    CPU  EER trials -> codebook/guard.json

Candidates = speakers of the hi/ta/en OmniVoice training pool (shared/manifests/omni.parquet; dev speakers removed),
native-region filter: hi = Hindi-belt states, ta = Tamil Nadu / Puducherry, from the dataset's own `state` field
(IndicVoices, IndicVoices-R, Vaani; Kathbath and Rasa have none and are left out); en = every Svarah speaker and the
IndicTTS-English artists. Native part: clips of 3-10 s, highest SNR first (ties: hash order), added while the total
stays <= 10 s, speaker kept if >= 6 s; alt_clips = a second, disjoint <= 10 s segment (kept if >= 4 s). At most 5,000
speakers per language, in the seeded hash order sha256("42|bank|<speaker>"). EER trial speakers: 300 per language with
an alt segment, hash order "42|trial|<speaker>".
Guard: ECAPA, language-mean-centred cosine (the ranking embedding chosen by the lowest mean EER over ECAPA / WavLM-SV /
CAM++ x raw / centred); per language the EER threshold and the FAR 0.1 % threshold over target trials (native part vs
alt segment of the same speaker) and 20 random same-language same-gender non-target trials per speaker (seed 42).
"""
import argparse
import json

import numpy as np
import pandas as pd

from include.seeding import seed_everything
from src.training import settings as S
from src.training.common import decode24, gender2, hkey, row_group_column, safe, unit, wav_cache, write_concat

CB = S.SHARED / 'codebook'


def norm_region(s):
    return ''.join(c for c in str(s or '').lower() if c.isalpha())


def greedy_fill(clips, max_sec):
    """Take clips in order while the total stays <= max_sec; returns (taken, total)."""
    out, tot = [], 0.0
    for r in clips:
        if tot + r.duration <= max_sec:
            out.append(r)
            tot += r.duration
    return out, tot


def speaker_regions(df):
    """(dataset, speaker) -> normalised state, the most frequent value in the dataset's own metadata."""
    import pyarrow.parquet as pq
    out = {}
    for ds, col in S.CB_REGION_SETS.items():
        files = sorted(df[df.dataset == ds].parquet.unique())
        parts = [pq.read_table(S.DATA_DIR / f, columns=[col, 'state']).to_pandas().rename(columns={col: 'speaker'})
                 for f in files]
        if not parts:
            continue
        m = pd.concat(parts)
        m['speaker'] = m.speaker.astype(str)
        m['state'] = m.state.map(norm_region)
        mode = m.groupby('speaker').state.agg(lambda x: x.value_counts().index[0])
        out.update({(ds, s): r for s, r in mode.items()})
    return out


def native_keep(df):
    """The native-region rule on rows with lang, dataset, region."""
    return ((df.lang == 'en') & df.dataset.isin(S.CB_EN_SETS)) | \
        (df.lang.isin(['hi', 'ta']) & df.dataset.isin(S.CB_REGION_SETS) &
         np.array([r in S.CB_NATIVE.get(lg, ()) for lg, r in zip(df.lang, df.region)]))


def build_candidates(pool):
    """Pool rows (3-10 s clips of native speakers, with g, region, snr) -> candidate table (one row per speaker,
    capped at 5,000 per language in seeded hash order)."""
    pool = pool.copy()
    pool['snr_k'] = pool.snr.fillna(-1e9)
    pool['h'] = pool.clip_id.map(hkey)
    rows = []
    for (lang, spk), g in pool.groupby(['lang', 'speaker']):
        clips = list(g.sort_values(['snr_k', 'h'], ascending=[False, True]).itertuples())
        chosen, sec = greedy_fill(clips, S.NATIVE_MAX)
        if sec < S.NATIVE_MIN:
            continue
        used = {c.clip_id for c in chosen}
        rest, alt_sec = greedy_fill([c for c in clips if c.clip_id not in used], S.NATIVE_MAX)
        rows.append({'speaker': spk, 'lang': lang, 'gender': chosen[0].g, 'dataset': chosen[0].dataset,
                     'region': chosen[0].region, 'clips': [c.clip_id for c in chosen],
                     'texts': [c.text.strip() for c in chosen], 'durs': [c.duration for c in chosen],
                     'sec': round(sec, 2), 'raw': str(CB / 'raw' / f'{safe(spk)}.wav'),
                     'alt_clips': [c.clip_id for c in rest] if alt_sec >= S.ALT_MIN else [],
                     'alt_sec': round(alt_sec, 2)})
    cand = pd.DataFrame(rows)
    out = [g.iloc[np.argsort([hkey(f'42|bank|{s}') for s in g.speaker])].head(S.CB_BANK_MAX)
           for _, g in cand.groupby('lang')]
    return pd.concat(out, ignore_index=True)


def candidate_pool(omni, dev_speakers, regions=None):
    """hi/ta/en training targets -> the 3-10 s clips of native speakers (regions: (dataset, speaker) -> state)."""
    omni = omni[~omni.speaker.isin(dev_speakers) & omni.duration.between(S.CLIP_MIN, S.CLIP_MAX)].copy()
    omni['g'] = omni.gender.map(gender2)
    omni = omni[omni.g.notna()]
    if regions is None:
        regions = speaker_regions(omni[omni.lang.isin(['hi', 'ta'])])
    omni['region'] = [regions.get((d, s), '') for d, s in zip(omni.dataset, omni.speaker)]
    return omni[native_keep(omni)]


def stage_plan(a):
    omni = pd.read_parquet(S.SHARED / 'manifests' / 'omni.parquet')
    dev = set(pd.read_parquet(S.SHARED / 'manifests' / 'dev.parquet').speaker)
    pool = candidate_pool(omni, dev)
    cand = build_candidates(pool)
    trials = []
    for lang, g in cand[cand.alt_clips.map(len) > 0].groupby('lang'):
        g = g.iloc[np.argsort([hkey(f'42|trial|{s}') for s in g.speaker])].head(S.CB_TRIAL_SPK)
        trials += [{'speaker': s, 'lang': lang, 'alt': str(CB / 'alt' / f'{safe(s)}.wav')} for s in g.speaker]
    trials = pd.DataFrame(trials)
    need = set(c for cs in cand.clips for c in cs) | \
        set(c for cs in cand[cand.speaker.isin(trials.speaker)].alt_clips for c in cs)
    CB.mkdir(parents=True, exist_ok=True)
    cand.to_parquet(CB / 'candidates.parquet', index=False)
    trials.to_parquet(CB / 'trials.parquet', index=False)
    pool[pool.clip_id.isin(need)][['clip_id', 'parquet', 'rg', 'idx', 'audio_col', 'speaker']].to_parquet(
        CB / 'export.parquet', index=False)
    print(f'candidates {cand.groupby("lang").size().to_dict()}; trials {trials.groupby("lang").size().to_dict()}; '
          f'{len(need)} clips to decode')


def export_clips(exp):
    """Decode clips (24 kHz, peak 0.9, PCM16) into the shared cache; returns (written, failed)."""
    import soundfile as sf
    (S.SHARED / 'wav').mkdir(parents=True, exist_ok=True)
    exp = exp[[not wav_cache(c).exists() for c in exp.clip_id]]
    n = bad = 0
    for (p, rg, col), g in exp.groupby(['parquet', 'rg', 'audio_col']):
        audio = row_group_column(p, rg, col)
        for r in g.itertuples():
            try:
                sf.write(str(wav_cache(r.clip_id)), decode24(audio[int(r.idx)].as_py()['bytes']), S.SR,
                         subtype='PCM_16')
                n += 1
            except Exception as e:
                bad += 1
                print(f'export failed {r.clip_id}: {e}', flush=True)
    return n, bad


def stage_export(a):
    from pathlib import Path
    cand = pd.read_parquet(CB / 'candidates.parquet')
    trials = set(pd.read_parquet(CB / 'trials.parquet').speaker)
    mine = cand[[hkey(s) % a.parts == a.part for s in cand.speaker]]
    exp = pd.read_parquet(CB / 'export.parquet')
    n, bad = export_clips(exp[exp.speaker.isin(set(mine.speaker))])
    for d in ('raw', 'alt'):
        (CB / d).mkdir(parents=True, exist_ok=True)
    m = 0
    for r in mine.itertuples():
        sets = [(r.raw, r.clips)] + ([(str(CB / 'alt' / f'{safe(r.speaker)}.wav'), r.alt_clips)]
                                     if r.speaker in trials else [])
        for out, cids in sets:
            paths = [wav_cache(c) for c in cids]
            if Path(out).exists() or not all(p.exists() for p in paths):
                continue
            write_concat(paths, out)
            m += 1
    print(f'part {a.part}/{a.parts}: decoded {n} ({bad} failed), wrote {m} native parts / trial segments')


def stage_embed(a):
    from pathlib import Path
    from src.training.models import Ecapa
    cand = pd.read_parquet(CB / 'candidates.parquet')
    trials = pd.read_parquet(CB / 'trials.parquet')
    ec = Ecapa()
    out = {}
    for name, paths in (('raw', list(cand.raw)), ('alt', list(trials.alt))):
        vecs = [ec(p) if Path(p).exists() else None for p in paths]
        out[name] = np.stack([v if v is not None else np.full(192, np.nan, np.float32) for v in vecs])
    np.savez(CB / 'emb_ecapa.npz', **out)
    print({k: v.shape for k, v in out.items()})


def eer(tgt, non):
    s = np.concatenate([tgt, non])
    y = np.r_[np.ones(len(tgt)), np.zeros(len(non))]
    o = np.argsort(-s)
    s, y = s[o], y[o]
    frr = 1 - np.cumsum(y) / len(tgt)
    far = np.cumsum(1 - y) / len(non)
    i = int(np.argmin(np.abs(frr - far)))
    return (frr[i] + far[i]) / 2, float(s[i])


def thresholds(bank, trials, raw, alt, rng):
    """{lang: {eer, far0.1, eer_value}} for one embedding space (rows of raw = bank rows, of alt = trial rows)."""
    ok = ~np.isnan(raw).any(1)
    pos = {s: i for i, s in enumerate(bank.speaker)}
    out = {}
    for lang in S.CB_LANGS:
        t = trials[trials.lang == lang].reset_index()
        t = t[[ok[pos[s]] and not np.isnan(alt[i]).any() for i, s in zip(t['index'], t.speaker)]]
        tgt, non = [], []
        for i, s in zip(t['index'], t.speaker):
            b = pos[s]
            g = bank.gender.iloc[b]
            cand = np.where(ok & (bank.lang == lang).values & (bank.gender == g).values)[0]
            tgt.append(float(raw[b] @ alt[i]))
            others = cand[cand != b]
            non += list(raw[rng.choice(others, min(S.CB_NONTARGET_PER, len(others)), replace=False)] @ alt[i])
        e, th = eer(np.array(tgt), np.array(non))
        out[lang] = {'eer': th, 'far0.1': float(np.quantile(non, 0.999)), 'eer_value': e}
    return out


def stage_guard(a):
    cand = pd.read_parquet(CB / 'candidates.parquet')
    trials = pd.read_parquet(CB / 'trials.parquet')
    z = np.load(CB / 'emb_ecapa.npz')
    raw, alt = z['raw'].copy(), z['alt'].copy()
    rng = np.random.default_rng(S.CB_EER_SEED)
    thresholds(cand, trials, raw, alt, rng)              # raw cosine first: same generator draws as the study
    ok = ~np.isnan(raw).any(1)
    mu = {lg: raw[ok & (cand.lang == lg).values].mean(0) for lg in S.CB_LANGS}
    rawc = unit(raw - np.stack([mu[lg] for lg in cand.lang]))
    altc = unit(alt - np.stack([mu[lg] for lg in trials.lang]))
    thr = thresholds(cand, trials, rawc, altc, rng)
    (CB / 'guard.json').write_text(json.dumps({'model': 'ecapa', 'center': True, 'thr': thr}, indent=1))
    print(json.dumps(thr))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['plan', 'export', 'embed', 'guard'])
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--parts', type=int, default=1)
    ap.add_argument('--seed', type=int, default=S.CB_EER_SEED)
    a = ap.parse_args()
    seed_everything(a.seed)
    {'plan': stage_plan, 'export': stage_export, 'embed': stage_embed, 'guard': stage_guard}[a.stage](a)
