"""Rebuild the donor bank table with src/training/bank and compare it row by row with a shipped bank.parquet.

  python -m tools.check_bank_match [--system S] [--bank <the system's shipped bank>/bank.parquet]
        [--omni  shared/manifests/omni.parquet] [--dev shared/manifests/dev.parquet]   (hi/ta/en training pool)
        [--bho_omni <work>/training/S/manifests/omni.parquet]                            (Bhojpuri targets)
        [--select --cand_emb shared/codebook/emb_ecapa.npz --common_scores shared/bank_scores
                  --bho_scores <work>/training/S/bank]
S = final (default; P2_LARGE_DIR/bank) | voice_gain_baseline (P2_LARGE_DIR/bank_voice_gain_baseline).

Step 1 (always; CPU, reads only metadata: the training manifests and the `state` columns of the dataset parquets
under P2_DATA_DIR): rebuild every CANDIDATE row (hi/ta/en: src.training.bank.candidates; bho:
src.training.bank.bank.bho_candidates) and check that each shipped bank row equals its rebuilt candidate on speaker,
lang, gender, dataset, clips, alt_clips, texts, durs, sec (and texts_alt for bho).
Step 2 (--select; CPU): rerun the selection (UTMOSv2 floor + k-means medoids) from the stored candidate scores and
embeddings and check that it picks exactly the shipped speakers. The scores / embeddings come from GPU models, so this
step needs the stored files of the original run (or files recomputed with the same models and software versions).
Exit code 0 = everything matches; mismatches are listed (first 20 per kind).
"""
import argparse
import sys

import numpy as np
import pandas as pd

from include.seeding import seed_everything
from src.training import settings as S

COLS = ['gender', 'dataset', 'clips', 'alt_clips', 'texts', 'durs', 'sec']


def as_list(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return []
    return [x.item() if hasattr(x, 'item') else x for x in list(v)]


def same(a, b):
    if isinstance(a, (list, tuple, np.ndarray)) or isinstance(b, (list, tuple, np.ndarray)):
        la, lb = as_list(a), as_list(b)
        if len(la) != len(lb):
            return False
        return all(abs(x - y) < 1e-6 if isinstance(x, float) and isinstance(y, float) else x == y
                   for x, y in zip(la, lb))
    if isinstance(a, float) and isinstance(b, float):
        return (np.isnan(a) and np.isnan(b)) or abs(a - b) < 1e-6
    return a == b


def compare_rows(bank, cand):
    """{'missing': [...], 'diff': [(speaker, lang, column)]} for shipped rows vs rebuilt candidates."""
    key = {(r.speaker, r.lang): r for r in cand.itertuples(index=False)}
    missing, diff = [], []
    for r in bank.itertuples(index=False):
        c = key.get((r.speaker, r.lang))
        if c is None:
            missing.append((r.speaker, r.lang))
            continue
        cols = COLS + (['texts_alt'] if r.lang == 'bho' else [])
        for col in cols:
            if col == 'alt_clips' and r.lang == 'bho':
                continue
            if not same(getattr(r, col), getattr(c, col, None)):
                diff.append((r.speaker, r.lang, col))
    return {'missing': missing, 'diff': diff}


def main():
    from src.training.bank import bank as B
    from src.training.bank import candidates as CA
    from include import config as C
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_system_argument(ap)
    ap.add_argument('--bank', default=None)
    ap.add_argument('--omni', default=str(S.SHARED / 'manifests' / 'omni.parquet'))
    ap.add_argument('--dev', default=str(S.SHARED / 'manifests' / 'dev.parquet'))
    ap.add_argument('--bho-omni', '--bho_omni', default=None)
    ap.add_argument('--select', action='store_true')
    ap.add_argument('--cand-emb', '--cand_emb', default=str(CA.CB / 'emb_ecapa.npz'))
    ap.add_argument('--common-scores', '--common_scores', default=str(B.COMMON_SCORES))
    ap.add_argument('--bho-scores', '--bho_scores', default=None)
    a = ap.parse_args()
    root = S.system_root(a.system)
    a.bank = a.bank or str(C.SYSTEMS[a.system]['bank'] / 'bank.parquet')
    a.bho_omni = a.bho_omni or str(root / 'manifests' / 'omni.parquet')
    a.bho_scores = a.bho_scores or str(root / 'bank')
    seed_everything(S.BANK_KMEANS_SEED)
    bank = pd.read_parquet(a.bank)
    print(f'shipped bank: {len(bank)} rows {bank.groupby("lang").size().to_dict()}', flush=True)

    omni = pd.read_parquet(a.omni)
    dev = set(pd.read_parquet(a.dev).speaker)
    hta = CA.build_candidates(CA.candidate_pool(omni, dev))
    hta['texts_alt'] = [[''] * len(t) for t in hta.texts]
    bho, _ = B.bho_candidates(pd.read_parquet(a.bho_omni), root / 'bank' / 'raw')
    cand = pd.concat([hta, bho], ignore_index=True)
    print(f'rebuilt candidates: {cand.groupby("lang").size().to_dict()}', flush=True)
    res = compare_rows(bank, cand)
    ok = not res['missing'] and not res['diff']
    print(f'step 1 (candidate rows): {len(bank) - len(res["missing"])} of {len(bank)} shipped rows found; '
          f'{len(res["diff"])} column mismatches')
    for k in ('missing', 'diff'):
        for x in res[k][:20]:
            print(f'  {k}: {x}')

    if a.select:
        com = hta.copy()
        emb_c = np.load(a.cand_emb)['raw']
        sc = pd.concat([pd.read_parquet(f) for f in sorted(__import__('pathlib').Path(a.common_scores)
                                                                  .glob('score_*.parquet'))])
        com = com.merge(sc[['speaker', 'lang', 'utmos']], on=['speaker', 'lang'], how='left')
        sb = pd.concat([pd.read_parquet(f) for f in sorted(__import__('pathlib').Path(a.bho_scores)
                                                                 .glob('score_bho_*.parquet'))])
        bh = bho.merge(sb, on=['speaker', 'lang'], how='left')
        emb_b = np.stack([np.asarray(e, np.float32) if e is not None and not np.isscalar(e)
                          else np.full(192, np.nan, np.float32) for e in bh.ecapa])
        allc = pd.concat([com, bh.drop(columns=['ecapa'])], ignore_index=True)
        if len(emb_c) != len(com):
            sys.exit(f'FAIL: {len(emb_c)} candidate embeddings for {len(com)} rebuilt hi/ta/en candidates')
        sel, _, lines = B.select(allc, np.concatenate([emb_c, emb_b]).astype(np.float32))
        print('\n'.join(lines))
        want = set(zip(bank.speaker, bank.lang))
        got = set(zip(sel.speaker, sel.lang))
        order_ok = list(zip(sel.speaker, sel.lang)) == list(zip(bank.speaker, bank.lang))
        print(f'step 2 (selection): {len(want & got)} common, {len(want - got)} only shipped, {len(got - want)} only '
              f'rebuilt; same row order: {order_ok}')
        for x in sorted(want - got)[:20]:
            print(f'  only shipped: {x}')
        for x in sorted(got - want)[:20]:
            print(f'  only rebuilt: {x}')
        ok = ok and want == got and order_ok
    print('MATCH' if ok else 'MISMATCH')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
