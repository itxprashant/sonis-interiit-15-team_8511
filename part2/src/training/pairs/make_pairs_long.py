"""Round-3 / round-4 (prompt, target) shards of the final system: conversational re-weighting + long targets
(CPU, ~30-60 min). The shipped models use the variant conv_long_strong.

  python -m src.training.pairs.make_pairs_long --variant conv_long_strong [--cleaned] [--num_shards 16] [--seed 0]
      -> final/long/pairs/<variant>[_clean]/

As make_pairs (arm nn prompts, same layouts, fallbacks and script draw) except:
  * each short target is drawn W times, W = the variant's weight for its style label (final/long/manifests/
    style.parquet); a fractional W keeps the extra copy with probability frac(W);
  * LONG targets (final/long/manifests/omni_long.parquet) are added with a repeat factor that makes them LONG_FRAC of
    the target hours;
  * a real prompt is never one of the long target's own source clips.
--cleaned (round 4): only clips that have processed-audio tokens (final/tokens/target_clean, final/long/tokens/
target_long_clean: the CER-filtered clips) and processed prompts (final/tokens/prompt_clean).
Weights:
  orig   English x4, others x1
  conv   IndicVoices Extempore 1, Conversation 0.3, Read 0.25 (other scenario 0.5); IndicVoices-R 1.5; Kathbath 0.25;
         Vaani hi/ta 2; Rasa 1; Svarah 6; IndicTTS-English 1; Bhojpuri 1
  strong as conv but Read / Kathbath 0, Conversation 0.1 (other scenario 0.3), Vaani hi/ta 3, Svarah 8,
         IndicTTS-English 0.3
"""
import argparse
import json
import random

import pandas as pd

from include.seeding import seed_everything
from src.training import settings as S
from src.training.common import reps
from src.training.data.targets import targets
from src.training.pairs.layout import ShardWriter, load_tokens, make_sample, omnivoice_combine, prompts_by_speaker

FINAL = S.system_root('final')
LONG = FINAL / 'long'


def w_orig(lang, style):
    return 4.0 if lang == 'en' else 1.0


def w_conv(lang, style, strong=False):
    if lang == 'bho':
        return 1.0
    ds, sc = (style.split(':', 1) + [''])[:2]
    if ds == 'indicvoices':
        return {'Extempore': 1.0, 'Conversation': 0.1 if strong else 0.3, 'Read': 0.0 if strong else 0.25}.get(
            sc, 0.3 if strong else 0.5)
    return {'indicvoices_r': 1.5, 'kathbath': 0.0 if strong else 0.25, 'vaani': 3.0 if strong else 2.0,
            'rasa': 1.0, 'svarah': 8.0 if strong else 6.0,
            'indictts_english': 0.3 if strong else 1.0}.get(ds, 1.0)


VARIANTS = {
    'orig_long': (w_orig, 0.35),
    'conv': (w_conv, 0.0),
    'conv_long': (w_conv, 0.35),
    'conv_long_strong': (lambda lg, s: w_conv(lg, s, strong=True), 0.5),
}


def build(tg, lg, ttok, prompts, ptok, variant, out, num_shards, seed, combine):
    """tg: short targets with style; lg: long targets (or empty); returns the per-sample label table."""
    rng = random.Random(seed)
    wfun, long_frac = VARIANTS[variant]
    prompts = prompts[prompts.arm.isin(['nn', 'both']) & prompts.prompt_id.isin(ptok)]
    tg = tg[tg.clip_id.isin(ttok)]
    by = prompts_by_speaker(prompts)
    order = []
    for t in tg.itertuples():
        order += [t] * reps(wfun(t.lang, t.style), rng)
    short_h = sum(t.duration for t in order) / 3600
    if long_frac > 0 and len(lg):
        lw = long_frac / (1 - long_frac) * short_h / (lg.duration.sum() / 3600)
        for t in lg.itertuples():
            order += [t] * reps(lw, rng)
    rng.shuffle(order)
    w = ShardWriter(out, num_shards)
    rows = []
    for i, t in enumerate(order):
        tt = ttok[t.clip_id]
        tt = tt.numpy() if hasattr(tt, 'numpy') else tt
        own = set(json.loads(t.part_ids)) | {t.clip_id}
        res = make_sample(i, t, tt, rng, by, ptok, variant, combine, own=own,
                          extra={'style': t.style, 'target_kind': t.kind_t})
        if res is None:
            continue
        tokens, label = res
        w.add(i, t.lang, tokens, label)
        rows.append({k: v for k, v in label.items() if k != 'text'} | {'lang': t.lang,
                                                                       'tgt_s': tt.shape[1] / S.FRAME_RATE})
    w.close()
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--variant', choices=list(VARIANTS), default='conv_long_strong')
    ap.add_argument('--cleaned', action='store_true')
    ap.add_argument('--num-shards', '--num_shards', type=int, default=S.NUM_SHARDS)
    ap.add_argument('--seed', type=int, default=S.PAIRS_SEED)
    a = ap.parse_args()
    seed_everything(a.seed)
    tag = '_clean' if a.cleaned else ''
    tg = targets('final').merge(pd.read_parquet(LONG / 'manifests' / 'style.parquet')[['clip_id', 'style']],
                                on='clip_id', how='left')
    tg['style'] = tg['style'].fillna('-:-')
    tg['kind_t'], tg['part_ids'] = 'short', '[]'
    if a.cleaned:
        ttok = load_tokens(FINAL / 'tokens' / 'target_clean')
    else:
        ttok = load_tokens(S.SHARED / 'tokens' / 'target')
        ttok.update(load_tokens(FINAL / 'tokens' / 'target'))
    lg = pd.DataFrame(columns=['clip_id', 'duration'])
    if VARIANTS[a.variant][1] > 0:
        lg = pd.read_parquet(LONG / 'manifests' / f'omni_long{tag}.parquet')
        ltok = load_tokens(LONG / 'tokens' / f'target_long{tag}')
        lg = lg[lg.clip_id.isin(ltok)].assign(kind_t='long')
        ttok.update(ltok)
    out = LONG / 'pairs' / f'{a.variant}{tag}'
    df = build(tg, lg, ttok, pd.read_parquet(FINAL / 'prompts' / 'prompts.parquet'),
               load_tokens(FINAL / 'tokens' / f'prompt{tag}'), a.variant, out, a.num_shards, a.seed,
               omnivoice_combine())
    df.to_csv(out / 'pairs.csv', index=False)
    msg = (f'{a.variant}{tag}: {len(df)} samples\ntarget hours by language x kind:\n'
           + df.groupby(['lang', 'target_kind']).tgt_s.sum().div(3600).round(1).unstack(fill_value=0).to_string())
    (out / 'summary.txt').write_text(msg + '\n')
    print(msg)


if __name__ == '__main__':
    main()
