"""Join the score shards of one system into its per-item details table (items in the evaluation set's order).

    python -m src.evaluation.merge --system S [--evalset v4b]   -> EVAL_DIR/<evalset>/details/details_<S>.csv
Fails if any shard of the ps stage is missing; English rows get cer_main = Whisper cer.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.evaluation import settings as S  # noqa: E402
from src.evaluation.generate import items_of  # noqa: E402


def load_stage(evalset, stage, system):
    fs = sorted((S.EVAL_DIR / evalset / 'parts').glob(f'{stage}_{system}_*of*.csv'))
    n = int(fs[0].stem.split('of')[-1]) if fs else 0
    if not fs or len(fs) != n:
        return None, f'{len(fs)} of {n} {stage} shards'
    return pd.concat([pd.read_csv(f) for f in fs]), ''


def combine(ps, main, order_keys):
    """ps rows + main-ASR rows -> details (pure; used by the tests)."""
    d = ps.copy()
    if main is not None and len(main):
        d = d.merge(main[['key', 'main_asr', 'main_hyp', 'cer_main']], on='key', how='left')
    else:
        d['cer_main'] = np.nan
    d['cer_main'] = np.where(d.tgt == 'en', d['cer'], d['cer_main'])
    order = {k: i for i, k in enumerate(order_keys)}
    return d.sort_values('key', key=lambda k: k.map(order)).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--system', required=True)
    ap.add_argument('--evalset', default='v4b')
    a = ap.parse_args()
    ps, why = load_stage(a.evalset, 'ps', a.system)
    if ps is None:
        sys.exit(f'FAIL: {why}')
    main_rows, why = load_stage(a.evalset, 'main', a.system)
    if main_rows is None:
        print(f'note: main ASR incomplete ({why}); cer_main only for English')
    d = combine(ps, main_rows, [it['key'] for it in items_of(a.evalset)])
    out = S.details_path(a.system, a.evalset)
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False)
    print(f'{a.system}: {len(d)} rows -> {out}')


if __name__ == '__main__':
    main()
