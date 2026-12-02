"""Reports from per-item details tables (CPU).

    python -m src.evaluation.report [--details-dir DIR] [--systems final,zero_shot,voice_gain_baseline]
                                    [--compare final:zero_shot:ps_baseline,...] [--voice-gain final:voice_gain_baseline]
                                    [--out <P2_RESULTS_DIR>/v4b] [--seed 0]

Writes (aggregates only, no per-item rows):
  means_ci.csv  every system x language x measure: mean and 95 % PS bootstrap CI (keys part2_speaker_similarity/<lang>,
                part2_intelligibility/<lang>, <measure>/<lang> otherwise); language "hi+ta+en" = the PS Part 2 value:
                each language resampled separately, language means averaged per replicate
  paired.csv    system - baseline on the same items per language, identical draws (same key), verdict better / worse
                / n.s. (CI excludes 0; CER: lower is better)
  per_pair.csv  the same per (enrollment language, target language) pair (key <measure>/<src>><tgt>)
  voice_gain.csv the Bhojpuri items: system vs voice-gain baseline, key part1_voice (PS Part 1 voice), share CER > 0.5
  REPORT.md     the tables above in markdown. All measures are automatic; UTMOSv2 is a predicted MOS.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from include.seeding import seed_everything  # noqa: E402
from src.evaluation import settings as S  # noqa: E402
from src.evaluation.bootstrap import measure_key, ps_bootstrap, ps_bootstrap_lang_mean  # noqa: E402

PS_LANGS = ('hi', 'ta', 'en')
LANG_ORDER = ['hi', 'ta', 'en', 'bho']


def verdict(metric, lo, hi):
    if not np.isfinite(lo) or metric not in S.LOWER_IS_BETTER | S.HIGHER_IS_BETTER:
        return ''
    better = hi < 0 if metric in S.LOWER_IS_BETTER else lo > 0
    worse = lo > 0 if metric in S.LOWER_IS_BETTER else hi < 0
    return 'better' if better else ('worse' if worse else 'n.s.')


def series(d, metric):
    return d.set_index('key')[metric].dropna().to_dict() if metric in d else {}


def means_table(det, seed):
    rows = []
    for s, d in det.items():
        for tgt in [t for t in LANG_ORDER if (d.tgt == t).any()]:
            for m in S.METRICS:
                v = series(d[d.tgt == tgt], m)
                if len(v) >= S.MIN_ITEMS:
                    mu, lo, hi, n = ps_bootstrap(v, measure_key(m, tgt), seed)
                    rows.append({'system': s, 'tgt': tgt, 'metric': m, 'n': n, 'mean': mu, 'lo': lo, 'hi': hi})
        for m in S.METRICS:
            by = {t: series(d[d.tgt == t], m) for t in PS_LANGS}
            if all(len(v) >= S.MIN_ITEMS for v in by.values()):
                mu, lo, hi, n = ps_bootstrap_lang_mean(by, lambda t, m=m: measure_key(m, t), seed)
                rows.append({'system': s, 'tgt': 'hi+ta+en', 'metric': m, 'n': n, 'mean': mu, 'lo': lo, 'hi': hi})
    return pd.DataFrame(rows)


def paired_diffs(A, B, metric):
    a, b = series(A, metric), series(B, metric)
    return {k: a[k] - b[k] for k in a.keys() & b.keys()}


def paired_table(det, comparisons, seed, by=('tgt',)):
    rows = []
    for a, b, name in comparisons:
        if a not in det or b not in det:
            continue
        A, B = det[a], det[b]
        for g, sub in A.groupby(list(by)):
            g = g if isinstance(g, tuple) else (g,)
            keys = set(sub.key)
            Bs = B[B.key.isin(keys)]
            for m in S.METRICS:
                dd = paired_diffs(sub, Bs, m)
                if len(dd) < S.MIN_ITEMS:
                    continue
                tag = '>'.join(g) if len(g) > 1 else g[0]
                mu, lo, hi, n = ps_bootstrap(dd, measure_key(m, tag), seed)
                rows.append({'a': a, 'b': b, 'comparison': name, **dict(zip(by, g)), 'metric': m, 'n': n,
                             'a_mean': sub.set_index('key').loc[list(dd), m].mean(),
                             'b_mean': Bs.set_index('key').loc[list(dd), m].mean(),
                             'diff': mu, 'lo': lo, 'hi': hi, 'verdict': verdict(m, lo, hi)})
    return pd.DataFrame(rows)


def voice_gain_table(det, ours, base, seed):
    if ours not in det or base not in det:
        return pd.DataFrame()
    A, B = det[ours][det[ours].tgt == 'bho'], det[base][det[base].tgt == 'bho']
    rows = []
    for m in S.METRICS:
        dd = paired_diffs(A, B, m)
        if len(dd) < S.MIN_ITEMS:
            continue
        mu, lo, hi, n = ps_bootstrap(dd, S.VOICE_GAIN_KEY, seed)
        rows.append({'metric': m, 'ours': A.set_index('key').loc[list(dd), m].mean(),
                     'baseline': B.set_index('key').loc[list(dd), m].mean(), 'diff': mu, 'lo': lo, 'hi': hi, 'n': n,
                     'verdict': verdict(m, lo, hi)})
    keys = set(A.key) & set(B.key)
    fa, fb = (A[A.key.isin(keys)].cer > 0.5).mean(), (B[B.key.isin(keys)].cer > 0.5).mean()
    rows.append({'metric': 'share Whisper CER > 0.5', 'ours': fa, 'baseline': fb, 'diff': fa - fb, 'lo': np.nan,
                 'hi': np.nan, 'n': len(keys), 'verdict': ''})
    return pd.DataFrame(rows)


def fmt(v, nd=3):
    return '' if v is None or not np.isfinite(v) else f'{v:.{nd}f}'


def markdown(means, paired, per_pair, vg, systems, title):
    md = [f'# {title}', '', 'Automatic measures only (no listening test). WavLM-SV = microsoft/wavlm-base-plus-sv cosine '
          'to the original enrollment; Whisper CER = openai/whisper-large-v3, language forced (Bhojpuri: Hindi, '
          'against the all-Devanagari text), PS normalisation; main-ASR CER = indic-transcribe-flex (hi, ta) / '
          '-core (bho) / Whisper (en); UTMOSv2 is a predicted MOS. 95 % CIs: PS Appendix A bootstrap over items '
          f'(seed {S.BOOT_SEED}, 1,000 replicates, positions 24 / 974).', '']
    if len(means):
        md += ['## Means with 95 % CI', '', '| system | language | ' + ' | '.join(S.LABEL[m] for m in S.METRICS) + ' | n |',
               '|' + '---|' * (len(S.METRICS) + 3)]
        for s in systems:
            for t in LANG_ORDER + ['hi+ta+en']:
                x = means[(means.system == s) & (means.tgt == t)].set_index('metric')
                if x.empty:
                    continue
                cells = [f"{fmt(x.loc[m, 'mean'])} [{fmt(x.loc[m, 'lo'])}, {fmt(x.loc[m, 'hi'])}]" if m in x.index
                         else '' for m in S.METRICS]
                md.append(f'| {s} | {t} | ' + ' | '.join(cells) + f" | {int(x.n.max())} |")
    for tab, title2, col in ((paired, 'Paired differences (system - baseline, same items)', 'tgt'),
                             (per_pair, 'Paired differences per (enrollment, target) pair', 'pair')):
        if len(tab):
            md += ['', f'## {title2}', '', f'| comparison | {col} | measure | system | baseline | diff [95 % CI] | n | verdict |',
                   '|---|---|---|---|---|---|---|---|']
            for r in tab.itertuples():
                g = r.tgt if col == 'tgt' else f'{r.src}>{r.tgt}'
                md.append(f'| {r.a} vs {r.b} | {g} | {S.LABEL[r.metric]} | {fmt(r.a_mean)} | {fmt(r.b_mean)} | '
                          f'{r.diff:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}] | {r.n} | {r.verdict} |')
    if len(vg):
        md += ['', '## Voice gain (Bhojpuri items, key part1_voice)', '', '| measure | system | voice-gain baseline | diff [95 % CI] | n | verdict |',
               '|---|---|---|---|---|---|']
        for r in vg.itertuples():
            ci = f' [{r.lo:+.4f}, {r.hi:+.4f}]' if np.isfinite(r.lo) else ''
            md.append(f'| {S.LABEL.get(r.metric, r.metric)} | {fmt(r.ours)} | {fmt(r.baseline)} | {r.diff:+.4f}{ci} | '
                      f'{r.n} | {r.verdict} |')
    return '\n'.join(md) + '\n'


def parse_triples(s, default):
    if not s:
        return default
    return [tuple(x.split(':')) for x in s.split(',')]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--details-dir', default=str(S.EVAL_DIR / 'v4b' / 'details'))
    ap.add_argument('--systems', default=','.join(S.EVAL_SYSTEMS))
    ap.add_argument('--compare', default='')
    ap.add_argument('--voice-gain', default=':'.join(S.VOICE_GAIN))
    ap.add_argument('--out', default=str(S.RESULTS_DIR / 'v4b'))
    ap.add_argument('--title', default='Part 2 evaluation, v4b (720 items)')
    ap.add_argument('--seed', type=int, default=S.BOOT_SEED, help='PS Appendix A seed (the released seed)')
    a = ap.parse_args()
    seed_everything(a.seed)
    systems = [s for s in a.systems.split(',') if (Path(a.details_dir) / f'details_{s}.csv').exists()]
    det = {s: pd.read_csv(Path(a.details_dir) / f'details_{s}.csv') for s in systems}
    comps = parse_triples(a.compare, S.COMPARISONS)
    ours, base = a.voice_gain.split(':')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    means = means_table(det, a.seed)
    paired = paired_table(det, comps, a.seed)
    per_pair = paired_table(det, comps, a.seed, by=('src', 'tgt'))
    vg = voice_gain_table(det, ours, base, a.seed)
    for name, t in (('means_ci', means), ('paired', paired), ('per_pair', per_pair), ('voice_gain', vg)):
        t.to_csv(out / f'{name}.csv', index=False)
    (out / 'REPORT.md').write_text(markdown(means, paired, per_pair, vg, systems, a.title))
    print((out / 'REPORT.md').read_text()[:4000])


if __name__ == '__main__':
    main()
