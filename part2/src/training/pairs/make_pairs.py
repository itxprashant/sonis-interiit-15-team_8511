"""Round-2 (prompt, target) shards of a system (CPU, ~30-60 min): the data of the base GOP run (a_gop) and of the
voice-gain baseline (a_vg).

  python -m src.training.pairs.make_pairs --system final|voice_gain_baseline [--num_shards 16] [--seed 0]
      -> <S>/pairs/a_nn/ (data_config.json, shards, pairs.csv, summary.txt)

Targets: the shared hi/ta/en targets (tokens shared/tokens/target) + the system's Bhojpuri targets (tokens
<S>/tokens/target). Prompts: the system's prompts of arm nn or both (real_k, nat_k from the 5 nearest bank donors,
xl_0), tokens <S>/tokens/prompt. Repeats: English x4, others x1 (Bhojpuri at its natural share); each copy draws its
own layout, script and prompt (src.training.pairs.layout). One seeded generator (random.Random(seed)) shuffles the
copies and makes every draw.
"""
import argparse
import random

import pandas as pd

from include.seeding import seed_everything
from src.training import settings as S
from src.training.data.targets import targets
from src.training.pairs.layout import ShardWriter, load_tokens, make_sample, omnivoice_combine, prompts_by_speaker


def build(tg, ttok, prompts, ptok, out, num_shards, seed, combine, prefix='a_nn'):
    """Write the shards; returns the per-sample label table."""
    rng = random.Random(seed)
    tg = tg[tg.clip_id.isin(ttok)]
    prompts = prompts[prompts.arm.isin(['nn', 'both']) & prompts.prompt_id.isin(ptok)]
    by = prompts_by_speaker(prompts)
    order = [t for t in tg.itertuples() for _ in range(S.REPEAT.get(t.lang, 1))]
    rng.shuffle(order)
    w = ShardWriter(out, num_shards)
    rows = []
    for i, t in enumerate(order):
        tt = ttok[t.clip_id]
        tt = tt.numpy() if hasattr(tt, 'numpy') else tt
        res = make_sample(i, t, tt, rng, by, ptok, prefix, combine)
        if res is None:
            continue
        tokens, label = res
        w.add(i, t.lang, tokens, label)
        rows.append({k: v for k, v in label.items() if k != 'text'} | {'lang': t.lang})
    w.close()
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_system_argument(ap)
    ap.add_argument('--num-shards', '--num_shards', type=int, default=S.NUM_SHARDS)
    ap.add_argument('--seed', type=int, default=S.PAIRS_SEED)
    a = ap.parse_args()
    seed_everything(a.seed)
    root = S.system_root(a.system)
    ttok = load_tokens(S.SHARED / 'tokens' / 'target')
    ttok.update(load_tokens(root / 'tokens' / 'target'))
    out = root / 'pairs' / 'a_nn'
    df = build(targets(a.system), ttok, pd.read_parquet(root / 'prompts' / 'prompts.parquet'),
               load_tokens(root / 'tokens' / 'prompt'), out, a.num_shards, a.seed, omnivoice_combine())
    df.to_csv(out / 'pairs.csv', index=False)
    msg = f'a_nn ({a.system}): {len(df)} samples\n' + df.groupby(['lang', 'kind']).size().unstack(fill_value=0).to_string()
    (out / 'summary.txt').write_text(msg + '\n')
    print(msg)


if __name__ == '__main__':
    main()
