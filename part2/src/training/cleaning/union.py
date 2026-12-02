"""Round-4 cleaning, stage 1 (CPU): the union of every training clip of the final system and its cleaning shards.

  python -m src.training.cleaning.union [--shards 240]      -> final/clean/{clips.parquet, shards/<k>.parquet}

Sources (clip location = parquet / row group / row index / audio column under P2_DATA_DIR):
  shared/manifests/omni.parquet   hi / ta / en OmniVoice targets          role omni
  shared/manifests/vc.parquet     hi / ta / en Seed-VC clips              role vc
  final/manifests/omni.parquet    Bhojpuri OmniVoice targets              role omni
  final/manifests/vc_bho.parquet  Bhojpuri Seed-VC clips                  role vc
One row per clip_id (roles joined, e.g. "omni,vc"), a file-safe name, and a shard: whole row groups assigned greedily
(largest first) to the shard with the fewest hours, so shards are balanced by audio hours.
"""
import argparse

import pandas as pd

from include.seeding import seed_everything
from src.training import settings as S
from src.training.common import safe

LOC = ['clip_id', 'dataset', 'lang', 'parquet', 'rg', 'idx', 'audio_col', 'duration', 'text']
CLEAN = S.system_root('final') / 'clean'


def union(tables):
    """[(DataFrame, role)] -> one row per clip_id with `roles` and `safe`."""
    parts = []
    for d, role in tables:
        d = d[LOC].copy()
        d['role'] = role
        parts.append(d)
    a = pd.concat(parts, ignore_index=True)
    roles = a.groupby('clip_id')['role'].agg(lambda s: ','.join(sorted(set(s))))
    u = a.drop_duplicates('clip_id').set_index('clip_id').drop(columns='role')
    u['roles'] = roles
    u = u.reset_index()
    u['safe'] = u.clip_id.map(safe)
    assert u.safe.is_unique, 'safe() collides'
    return u


def assign_shards(u, n):
    """Whole (parquet, row group) blocks, biggest first, each to the currently lightest shard; returns (shard, load)."""
    g = u.groupby(['parquet', 'rg'])['duration'].sum().sort_values(ascending=False)
    load, shard_of = [0.0] * n, {}
    for key, h in g.items():
        k = min(range(n), key=load.__getitem__)
        shard_of[key] = k
        load[k] += h
    return [shard_of[(p, r)] for p, r in zip(u.parquet, u.rg)], load


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--shards', type=int, default=S.CLEAN_SHARDS)
    a = ap.parse_args()
    seed_everything(0)
    sh, fin = S.SHARED / 'manifests', S.system_root('final') / 'manifests'
    u = union([(pd.read_parquet(sh / 'omni.parquet'), 'omni'), (pd.read_parquet(sh / 'vc.parquet'), 'vc'),
               (pd.read_parquet(fin / 'omni.parquet'), 'omni'), (pd.read_parquet(fin / 'vc_bho.parquet'), 'vc')])
    u['shard'], load = assign_shards(u, a.shards)
    (CLEAN / 'shards').mkdir(parents=True, exist_ok=True)
    u.to_parquet(CLEAN / 'clips.parquet', index=False)
    for k, d in u.groupby('shard'):
        d.to_parquet(CLEAN / 'shards' / f'{k}.parquet', index=False)
    print(f'union: {len(u)} clips, {u.duration.sum() / 3600:.1f} h; {a.shards} shards '
          f'{min(load) / 3600:.1f}-{max(load) / 3600:.1f} h each')


if __name__ == '__main__':
    main()
