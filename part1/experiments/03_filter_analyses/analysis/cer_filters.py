"""CER of the pipeline's ASR text against Vaani's HUMAN transcripts (usable references only), to judge two filters:
(A) dropping clips whose Vaani-LID top-1 language is neither Bhojpuri nor Hindi;
(B) confidence selection on the ASR's own score (selected beam raw log-prob / generated tokens).

CER: PS normalisation (Unicode NFC -> lowercase -> strip punctuation -> collapse whitespace), corpus CER = total char
edits / total reference chars. Reference = the prepared, tag-cleaned human transcript of the 490 h pipeline.
Base set for both analyses = clips passing Vaani-LID s1 <= 0.5 (Hindi dropped) and the 2 s active-speech gate.
Outputs (results/): cer_by_top1.csv, cer_other_language.json, confidence_curve.csv, confidence_curve.png, per_clip.csv.
"""
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

OUT = Path('results')


def norm(text):
    text = unicodedata.normalize('NFC', str(text)).lower()
    text = ''.join(' ' if unicodedata.category(ch).startswith('P') else ch for ch in text)
    return re.sub(r'\s+', ' ', text).strip()


def cer(df):
    return float(df['edits'].sum() / df['ref_chars'].sum()) if len(df) else float('nan')


def boot_diff(a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    ea, ca, eb, cb = a['edits'].to_numpy(), a['ref_chars'].to_numpy(), b['edits'].to_numpy(), b['ref_chars'].to_numpy()
    d = [ea[i].sum() / ca[i].sum() - eb[j].sum() / cb[j].sum()
         for i, j in ((rng.integers(0, len(a), len(a)), rng.integers(0, len(b), len(b))) for _ in range(n))]
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True)
    t = pd.read_csv('../asr_all/all_transcripts.csv', dtype=str, keep_default_na=False,
                    usecols=['idx', 'asr_hypothesis', 'human_reference', 'human_reference_usable', 'duration_s'])
    f = pd.read_csv('../filters/filter_table.csv', dtype={'idx': str})
    d = t.merge(f[['idx', 'district', 'vaani_s1', 'vaani_top1', 'passes_2s_gate', 'asr_mean_logprob']], on='idx')
    d['duration_s'] = d['duration_s'].astype(float)
    base = (d['vaani_s1'] <= 0.5) & d['passes_2s_gate'].astype(bool)
    d['base'] = base
    d['top1_group'] = np.where(d['vaani_top1'].isin(['Bhojpuri', 'Hindi']), 'Bhojpuri/Hindi', 'other language')

    r = d[d['human_reference_usable'].str.lower().eq('true') & d['human_reference'].ne('')].copy()
    r['ref_n'], r['hyp_n'] = r['human_reference'].map(norm), r['asr_hypothesis'].map(norm)
    r = r[r['ref_n'] != '']
    r['ref_chars'] = r['ref_n'].str.len()
    r['edits'] = [Levenshtein.distance(x, y) for x, y in zip(r['ref_n'], r['hyp_n'])]
    r['clip_cer'] = r['edits'] / r['ref_chars']
    r.drop(columns=['human_reference', 'asr_hypothesis']).to_csv(OUT / 'per_clip.csv', index=False)

    # (A) other-language clips
    rb = r[r['base']]
    keep, other = rb[rb['top1_group'] == 'Bhojpuri/Hindi'], rb[rb['top1_group'] == 'other language']
    A = {'reference_clips': len(r), 'reference_hours': float(r['duration_s'].sum() / 3600),
         'all_reference_clips': {'clips': len(r), 'CER': cer(r)},
         'base (vaani<=0.5 & 2s gate)': {'clips': len(rb), 'CER': cer(rb)},
         'base & top1 Bhojpuri/Hindi (KEPT if we drop other-language)': {'clips': len(keep), 'CER': cer(keep)},
         'base & top1 other language (the clips we would DROP)': {'clips': len(other), 'CER': cer(other)},
         'ci95_CER_base_minus_kept': boot_diff(rb, keep),
         'ci95_CER_other_minus_kept': boot_diff(other, keep),
         'share_of_base_clips_other_language': float(len(other) / max(len(rb), 1))}
    (OUT / 'cer_other_language.json').write_text(json.dumps(A, indent=2) + '\n')
    by = (rb.groupby('vaani_top1').agg(clips=('idx', 'size'), hours=('duration_s', lambda s: s.sum() / 3600),
                                       edits=('edits', 'sum'), ref_chars=('ref_chars', 'sum'),
                                       median_clip_cer=('clip_cer', 'median'))
          .assign(CER=lambda x: x['edits'] / x['ref_chars']).sort_values('clips', ascending=False))
    by.drop(columns=['edits', 'ref_chars']).to_csv(OUT / 'cer_by_top1.csv')

    # (B) confidence curve on the base set
    pool = d[d['base']]
    rows = []
    for thr in np.round(np.arange(-0.40, -0.019, 0.01), 3):
        kr, kp = rb[rb['asr_mean_logprob'] >= thr], pool[pool['asr_mean_logprob'] >= thr]
        rows.append({'threshold_mean_logprob': thr,
                     'ref_removed_share': 1 - len(kr) / len(rb), 'ref_kept_CER': cer(kr),
                     'ref_removed_CER': cer(rb[rb['asr_mean_logprob'] < thr]),
                     'pool_removed_share': 1 - len(kp) / len(pool),
                     'pool_kept_hours': float(kp['duration_s'].sum() / 3600)})
    c = pd.DataFrame(rows)
    c.to_csv(OUT / 'confidence_curve.csv', index=False)
    qs = {f'pool_removed_{int(q*100)}pct_threshold': float(pool['asr_mean_logprob'].quantile(q)) for q in (.05, .1, .15, .2, .3)}

    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    ax[0].plot(c['threshold_mean_logprob'], c['ref_kept_CER'], 'o-', ms=3, label='kept clips')
    ax[0].plot(c['threshold_mean_logprob'], c['ref_removed_CER'], 's-', ms=3, label='removed clips')
    ax[0].axhline(cer(rb), color='grey', ls='--', lw=1, label=f'no filter ({cer(rb):.3f})')
    ax[0].set(xlabel='drop clips with mean log-prob per token below', ylabel='corpus CER vs human transcript',
              title=f'CER vs confidence cut-off ({len(rb):,} human-transcribed clips)')
    ax[1].plot(c['pool_removed_share'] * 100, c['ref_kept_CER'], 'o-', ms=3)
    ax[1].set(xlabel='% of clips removed', ylabel='corpus CER of kept clips', title='CER of kept set vs share removed')
    ax[2].plot(c['threshold_mean_logprob'], c['pool_kept_hours'], 'o-', ms=3, color='C2')
    ax[2].set(xlabel='drop clips with mean log-prob per token below', ylabel='hours kept (full pool)',
              title=f'Hours kept on the full pool ({pool["duration_s"].sum()/3600:.0f} h before this filter)')
    for x in ax:
        x.grid(alpha=.3)
    ax[0].legend()
    fig.suptitle('Confidence selection on the ASR score, after Vaani-LID <= 0.5 and the 2 s gate')
    fig.tight_layout()
    fig.savefig(OUT / 'confidence_curve.png', dpi=140)

    print(json.dumps(A, indent=2))
    print(by.drop(columns=['edits', 'ref_chars']).round(4).to_string())
    print(json.dumps(qs, indent=2))
    print(c.iloc[::3].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
