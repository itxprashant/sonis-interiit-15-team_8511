"""Redraws results/<lang>/confidence_curve.png from confidence_curve.csv (written by
experiments/03_filter_analyses/analysis/cer_filters.py), with the chosen confidence threshold marked on every panel:
the kept-clip and removed-clip CER at the threshold, the share of clips removed, and the hours kept.

The curve applies the cut to EVERY clip of the base set (Vaani-LID <= 0.5 and the 2 s gate), as the analysis did; the
pipeline exempts clips with a human transcript, so the delivered manifest keeps slightly more (its hours are printed
too, from results/<lang>/manifest_summary.json when present).

    python tools/plot_confidence_curve.py --language Bhojpuri
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from include import config as C        # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--language', required=True, choices=sorted(C.LANGUAGES))
    a = p.parse_args()
    res = C.FINAL / 'results' / a.language.lower()
    thr = C.LANGUAGES[a.language]['conf']
    c = pd.read_csv(res / 'confidence_curve.csv')
    row = c.loc[(c['threshold_mean_logprob'] - thr).abs().idxmin()]
    if abs(row['threshold_mean_logprob'] - thr) > 1e-9:
        raise SystemExit(f'threshold {thr} is not a row of confidence_curve.csv')
    base_cer = json.load(open(res / 'cer_other_language.json'))['base (vaani<=0.5 & 2s gate)']['CER']
    base_hours = json.load(open(res / 'filter_table_summary.json'))['combos']['vaani_s1<=0.5 & gate']['hours']
    summary = res / 'manifest_summary.json'
    manifest_hours = json.load(open(summary))['pipeline_manifest']['hours'] if summary.exists() else None
    n_ref = 11624 if a.language == 'Bhojpuri' else None

    kw = dict(color='C3', ls='--', lw=1.4)
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.4))
    x = c['threshold_mean_logprob']
    ax[0].plot(x, c['ref_kept_CER'], 'o-', ms=3, label='kept clips')
    ax[0].plot(x, c['ref_removed_CER'], 's-', ms=3, label='removed clips')
    ax[0].axhline(base_cer, color='grey', ls='--', lw=1, label=f'no filter ({base_cer:.3f})')
    ax[0].axvline(thr, **kw, label=f'chosen threshold {thr}')
    ax[0].plot([thr], [row['ref_kept_CER']], 'o', color='C3', ms=7)
    ax[0].plot([thr], [row['ref_removed_CER']], 's', color='C3', ms=7)
    ax[0].annotate(f"kept CER {row['ref_kept_CER']:.3f}", (thr, row['ref_kept_CER']), xytext=(10, -42),
                   textcoords='offset points', color='C3', fontweight='bold')
    ax[0].annotate(f"removed CER {row['ref_removed_CER']:.3f}", (thr, row['ref_removed_CER']), xytext=(8, 6),
                   textcoords='offset points', color='C3', fontweight='bold')
    ax[0].set(xlabel='drop clips with mean log-prob per token below', ylabel='corpus CER vs human transcript',
              title='CER vs confidence cut-off' + (f' ({n_ref:,} human-transcribed clips)' if n_ref else ''))
    ax[0].legend(loc='upper right')

    rm = row['pool_removed_share'] * 100
    ax[1].plot(c['pool_removed_share'] * 100, c['ref_kept_CER'], 'o-', ms=3)
    ax[1].axvline(rm, **kw)
    ax[1].plot([rm], [row['ref_kept_CER']], 'o', color='C3', ms=7)
    ax[1].annotate(f"threshold {thr}: {rm:.1f} % removed,\nkept CER {row['ref_kept_CER']:.3f}",
                   (rm, row['ref_kept_CER']), xytext=(10, 10), textcoords='offset points', color='C3',
                   fontweight='bold')
    ax[1].set(xlabel='% of clips removed', ylabel='corpus CER of kept clips', title='CER of kept set vs share removed')

    hk = row['pool_kept_hours']
    ax[2].plot(x, c['pool_kept_hours'], 'o-', ms=3, color='C2')
    ax[2].axvline(thr, **kw)
    ax[2].plot([thr], [hk], 'o', color='C3', ms=7)
    text = f'threshold {thr}: {hk:.2f} h kept\n(cut applied to every clip)'
    if manifest_hours is not None:
        text += f'\ndelivered manifest: {manifest_hours:.2f} h\n(human-transcribed clips exempt,\n repeated audio removed)'
    ax[2].annotate(text, (thr, hk), xytext=(12, -95), textcoords='offset points', color='C3', fontweight='bold')
    ax[2].set(xlabel='drop clips with mean log-prob per token below', ylabel='hours kept (full pool)',
              title=f'Hours kept on the full pool ({base_hours:.1f} h before this filter)')
    for axis in ax:
        axis.grid(alpha=.3)
    fig.suptitle(f'{a.language}: confidence selection on the ASR score, after Vaani-LID <= 0.5 and the 2 s gate '
                 f'(chosen threshold {thr})')
    fig.tight_layout()
    fig.savefig(res / 'confidence_curve.png', dpi=140)
    print(f'{a.language}: threshold {thr}: kept CER {row.ref_kept_CER:.4f}, removed CER {row.ref_removed_CER:.4f}, '
          f'{rm:.2f} % of pool removed, {hk:.2f} h kept on the curve, manifest {manifest_hours} h -> '
          f'{res / "confidence_curve.png"}')


if __name__ == '__main__':
    main()
