"""Round-4 cleaning of the PROMPT wav files (CPU): the prompts the pairs can use (every layout except the joined
`mix`), split into shards p0..p<N-1> in prompts.parquet order (shard k = rows k, k+N, k+2N, ...).

  python -m src.training.cleaning.prompt_shards [--shards 40]   -> final/clean/pshards/p<k>.parquet (wav, safe)
safe = the first 20 hex digits of sha1(wav path) (a file-safe unique name).
"""
import argparse
import hashlib

import pandas as pd

from include.seeding import seed_everything
from src.training import settings as S
from src.training.cleaning.union import CLEAN


def prompt_shards(prompts, n):
    """prompts table -> {k: DataFrame(wav, safe)}."""
    q = prompts[prompts.layout != 'mix'][['wav']].reset_index(drop=True)
    q['safe'] = q.wav.map(lambda w: hashlib.sha1(w.encode()).hexdigest()[:20])
    return {k: q.iloc[k::n].reset_index(drop=True) for k in range(n)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--shards', type=int, default=S.CLEAN_PROMPT_SHARDS)
    a = ap.parse_args()
    seed_everything(0)
    sh = prompt_shards(pd.read_parquet(S.system_root('final') / 'prompts' / 'prompts.parquet'), a.shards)
    (CLEAN / 'pshards').mkdir(parents=True, exist_ok=True)
    for k, d in sh.items():
        d.to_parquet(CLEAN / 'pshards' / f'p{k}.parquet', index=False)
    print(f'{sum(len(d) for d in sh.values())} prompt files in {a.shards} shards')


if __name__ == '__main__':
    main()
