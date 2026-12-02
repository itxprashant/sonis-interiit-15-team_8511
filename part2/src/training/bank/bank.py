"""The donor bank of one system (used at inference and for that system's training prompts): 1,000 donor speakers per
language (500 per gender) for hi / ta / en (from the shared candidates, src.training.bank.candidates; the same in both
systems' banks) and bho (Vaani only, from the system's own Bhojpuri training data).

  python -m src.training.bank.bank bho_plan --system S              CPU  -> S/bank/bho_cand.parquet
  python -m src.training.bank.bank bho_export --system S --part k --parts N   CPU  decode clips, write native parts
                                                                          (S/bank/raw/)
  python -m src.training.bank.bank score --set common --part k --parts N   GPU  UTMOSv2 of the hi/ta/en native parts
                                                                          -> shared/bank_scores/score_<k>.parquet
  python -m src.training.bank.bank score --set bho --system S --part k --parts N   GPU  UTMOSv2 + ECAPA of the bho
                                                                          native parts
  python -m src.training.bank.bank select --system S                CPU  -> S/bank/{bank.parquet, emb_ecapa.npy,
                                                                          means.json, select.txt}
S = final (default; shipped as P2_LARGE_DIR/bank) | voice_gain_baseline (shipped as
P2_LARGE_DIR/bank_voice_gain_baseline).
Bhojpuri candidates: the system's OmniVoice targets (dev removed); native part = clips of 3-10 s in hash order,
added while the total stays <= 10 s, kept if >= 6 s (Vaani has no SNR); speakers with two genders are dropped.
Select, per language x gender: drop the worst 30 % by UTMOSv2 (predicted MOS), then k-means (k = 500, n_init 4,
random_state 0) on language-mean-centred ECAPA and keep the member nearest each centroid (all if <= 500).
means.json: the bank's language means (centring) and the same-person guard (candidates' guard.json: hi / ta FAR 0.1 %,
en EER; bho uses Hindi's FAR 0.1 % threshold).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from include.seeding import seed_everything
from src.training import settings as S
from src.training.bank.candidates import CB, export_clips
from src.training.common import gender2, hkey, load16, safe, unit, wav_cache, write_concat

COMMON_SCORES = S.SHARED / 'bank_scores'


def bank_dir(system='final'):
    """The donor bank of one system."""
    return S.system_root(system) / 'bank'


def bho_candidates(omni, raw_dir):
    """Bhojpuri targets -> one candidate row per speaker (native part in hash order)."""
    omni = omni[(omni.lang == 'bho') & omni.duration.between(S.CLIP_MIN, S.CLIP_MAX)].copy()
    omni['g'] = omni.gender.map(gender2)
    omni = omni[omni.g.notna()]
    omni['h'] = omni.clip_id.map(hkey)
    rows = []
    for spk, g in omni.groupby('speaker'):
        chosen, tot = [], 0.0
        for r in g.sort_values('h').itertuples():
            if tot + r.duration <= S.NATIVE_MAX:
                chosen.append(r)
                tot += r.duration
        if tot < S.NATIVE_MIN or g.g.nunique() > 1:
            continue
        rows.append({'speaker': spk, 'lang': 'bho', 'gender': chosen[0].g, 'dataset': 'vaani', 'region': '',
                     'clips': [c.clip_id for c in chosen], 'texts': [str(c.text).strip() for c in chosen],
                     'texts_alt': [str(getattr(c, 'text_alt', '') or '').strip() for c in chosen],
                     'durs': [c.duration for c in chosen], 'sec': round(tot, 2),
                     'raw': str(Path(raw_dir) / f'{safe(spk)}.wav')})
    return pd.DataFrame(rows), omni


def stage_bho_plan(a):
    b = bank_dir(a.system)
    cand, omni = bho_candidates(pd.read_parquet(S.system_root(a.system) / 'manifests' / 'omni.parquet'), b / 'raw')
    b.mkdir(parents=True, exist_ok=True)
    cand.to_parquet(b / 'bho_cand.parquet', index=False)
    need = set(c for cs in cand.clips for c in cs)
    omni[omni.clip_id.isin(need)][['clip_id', 'parquet', 'rg', 'idx', 'audio_col', 'speaker']].to_parquet(
        b / 'bho_export.parquet', index=False)
    print(f'bho candidates: {len(cand)} speakers ({cand.gender.value_counts().to_dict()}); {len(need)} clips')


def stage_bho_export(a):
    b = bank_dir(a.system)
    cand = pd.read_parquet(b / 'bho_cand.parquet')
    mine = cand[[hkey(s) % a.parts == a.part for s in cand.speaker]]
    exp = pd.read_parquet(b / 'bho_export.parquet')
    n, bad = export_clips(exp[exp.speaker.isin(set(mine.speaker))])
    (b / 'raw').mkdir(parents=True, exist_ok=True)
    m = 0
    for r in mine.itertuples():
        paths = [wav_cache(c) for c in r.clips]
        if not Path(r.raw).exists() and all(p.exists() for p in paths):
            write_concat(paths, r.raw)
            m += 1
    print(f'part {a.part}/{a.parts}: decoded {n} ({bad} failed), wrote {m} native parts')


def common_candidates():
    """The shared hi/ta/en candidates (texts_alt empty) and their ECAPA embeddings."""
    b = pd.read_parquet(CB / 'candidates.parquet')
    b['texts_alt'] = [[''] * len(t) for t in b.texts]
    return b, np.load(CB / 'emb_ecapa.npz')['raw']


def stage_score(a):
    from src.training.models import UTMOS, Ecapa
    if a.set == 'common':
        cand, _ = common_candidates()
        out = COMMON_SCORES / f'score_{a.part}.parquet'
    else:
        cand = pd.read_parquet(bank_dir(a.system) / 'bho_cand.parquet')
        out = bank_dir(a.system) / f'score_bho_{a.part}.parquet'
    cand = cand[[hkey(s) % a.parts == a.part for s in cand.speaker]]
    out.parent.mkdir(parents=True, exist_ok=True)
    ut = UTMOS()
    ec = Ecapa() if a.set == 'bho' else None
    rows = []
    for r in cand.itertuples():
        if not Path(r.raw).exists():
            rows.append({'speaker': r.speaker, 'lang': r.lang, 'utmos': np.nan})
            continue
        row = {'speaker': r.speaker, 'lang': r.lang, 'utmos': ut(r.raw)}
        if ec is not None:
            row['ecapa'] = ec.embed_wave(load16(r.raw)).tolist()
        rows.append(row)
    pd.DataFrame(rows).to_parquet(out, index=False)
    print(f'scored {len(rows)} -> {out}')


def kmeans_medoids(x, k, seed=S.BANK_KMEANS_SEED):
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=k, n_init=S.BANK_KMEANS_N_INIT, random_state=seed).fit(x)
    keep = []
    for c in range(k):
        idx = np.where(km.labels_ == c)[0]
        keep.append(int(idx[np.argmin(np.linalg.norm(x[idx] - km.cluster_centers_[c], axis=1))]))
    return sorted(set(keep))


def select(cand, emb, per_gender=S.BANK_PER_GENDER, floor=S.BANK_UTMOS_FLOOR):
    """candidates (with utmos) + embeddings -> (bank rows, bank embeddings, lines). Pure, deterministic."""
    ok = ~np.isnan(emb).any(1) & cand.utmos.notna().values
    lines, keep_idx = [], []
    for (lang, g), grp in cand[ok].groupby(['lang', 'gender']):
        idx = grp.index.values
        thr = np.quantile(grp.utmos, floor)
        idx_f = idx[grp.utmos.values >= thr]
        mu = emb[cand.index[ok & (cand.lang == lang).values]].mean(0)
        x = unit(emb[idx_f] - mu)
        sel = idx_f if len(idx_f) <= per_gender else idx_f[kmeans_medoids(x, per_gender)]
        keep_idx += list(sel)
        lines.append(f'{lang} {g}: {len(idx)} candidates, UTMOSv2 floor {thr:.2f} -> {len(idx_f)}, kept {len(sel)}')
    keep_idx = sorted(keep_idx)
    return cand.loc[keep_idx].reset_index(drop=True), emb[keep_idx], lines


def guard_thresholds(guard_json):
    thr = json.loads(Path(guard_json).read_text())['thr']
    return {lg: thr[src][kind] for lg, (src, kind) in S.BANK_GUARD.items()}


def assemble_candidates(system):
    """All candidates of a system (hi/ta/en shared + its bho) with utmos, and their ECAPA matrix."""
    com, com_emb = common_candidates()
    sc = pd.concat([pd.read_parquet(f) for f in sorted(COMMON_SCORES.glob('score_*.parquet'))])
    com = com.merge(sc[['speaker', 'lang', 'utmos']], on=['speaker', 'lang'], how='left')
    b = bank_dir(system)
    bho = pd.read_parquet(b / 'bho_cand.parquet')
    sb = pd.concat([pd.read_parquet(f) for f in sorted(b.glob('score_bho_*.parquet'))])
    bho = bho.merge(sb, on=['speaker', 'lang'], how='left')
    bho_emb = np.stack([np.asarray(e, np.float32) if e is not None and not np.isscalar(e)
                        else np.full(192, np.nan, np.float32) for e in bho.ecapa])
    bho = bho.drop(columns=['ecapa'])
    return pd.concat([com, bho], ignore_index=True), np.concatenate([com_emb, bho_emb]).astype(np.float32)


def stage_select(a):
    cand, emb = assemble_candidates(a.system)
    bank, bemb, lines = select(cand, emb)
    means = {lg: bemb[(bank.lang == lg).values].mean(0).tolist() for lg in bank.lang.unique()}
    guard = guard_thresholds(CB / 'guard.json')
    b = bank_dir(a.system)
    bank.to_parquet(b / 'bank.parquet', index=False)
    np.save(b / 'emb_ecapa.npy', bemb)
    (b / 'means.json').write_text(json.dumps({'means': means, 'guard': guard, 'model': 'ecapa', 'center': True}))
    lines.append(f'bank: {len(bank)} speakers {bank.groupby("lang").size().to_dict()}; guard {guard}')
    (b / 'select.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['bho_plan', 'bho_export', 'score', 'select'])
    ap.add_argument('--set', choices=['common', 'bho'], default='bho')
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--parts', type=int, default=1)
    S.add_system_argument(ap)
    ap.add_argument('--seed', type=int, default=S.BANK_KMEANS_SEED)
    a = ap.parse_args()
    seed_everything(a.seed)
    {'bho_plan': stage_bho_plan, 'bho_export': stage_bho_export, 'score': stage_score,
     'select': stage_select}[a.stage](a)
