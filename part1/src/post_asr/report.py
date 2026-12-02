"""Measurements that set a language's thresholds, from the human-transcribed clips of its pool.

  confidence_by_quantile.csv/.png  CER (ASR text vs the human transcript) of the clips KEPT and REMOVED when every clip
                              below a confidence threshold is dropped, and the hours left in the whole pool. The
                              thresholds are the 0-50 % quantiles of the pool's confidence, so the curve works for any
                              ASR model's scale (SraVaani's log-probs are not on Canary's scale).
  cer_third_language.json     CER of clips whose Vaani-LID top-1 is the target or Hindi vs a third language.

Set = clips that pass the language filter, the amplitude step and the 2 s gate, with a usable human transcript.
CER: the PS normalisation (Unicode NFC -> lowercase -> punctuation removed -> whitespace collapsed); corpus CER = total
character edits / total reference characters. Reference = the transcript cleaned with the PS baseline recipe (English
words stay as spoken in Devanagari, like the ASR output).

    python -m src.post_asr.report --language Maithili        # -> results/maithili/
"""
import argparse
import re
import unicodedata

import numpy as np
import pandas as pd

from include import config as C
from include.fileio import write_json
from src.post_asr.manifest import load
from include.text import ps_baseline_clean


def ps_norm(text):
    text = unicodedata.normalize('NFC', str(text)).lower()
    text = ''.join(' ' if unicodedata.category(ch).startswith('P') else ch for ch in text)
    return re.sub(r'\s+', ' ', text).strip()


def corpus_cer(df):
    return float(df['edits'].sum() / df['ref_chars'].sum()) if len(df) else float('nan')


def main():
    from rapidfuzz.distance import Levenshtein
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--language', required=True, choices=sorted(C.LANGUAGES))
    a = p.parse_args()
    d = load(a.language)                           # inputs first: a failed run leaves no empty results folder
    out = C.FINAL / 'results' / a.language.lower()
    out.mkdir(parents=True, exist_ok=True)
    base = (d['s_hindi'] <= C.LID_MAX_HINDI) & d['amp_status'].eq('kept') & (d['active_s'] > C.MIN_ACTIVE_S)
    pool = d[base]
    if pool.empty:
        raise SystemExit(f'{a.language}: no clips pass the language-ID, amplitude and 2 s filters; nothing to report')
    r = pool[pool['has_transcript']].copy()
    r['ref'] = r['transcript'].map(lambda t: ps_norm(ps_baseline_clean(t) or ''))
    r = r[r['ref'] != '']
    r['ref_chars'] = r['ref'].str.len()
    r['edits'] = [Levenshtein.distance(x, ps_norm(y)) for x, y in zip(r['ref'], r['hypothesis'])]

    target = C.LANGUAGES[a.language]['lid_target']
    main_lang = r['top1'].isin([target, 'Hindi'])
    write_json(out / 'cer_third_language.json', {
        'reference_clips': len(r), 'CER_all': corpus_cer(r),
        'CER_top1_target_or_hindi': corpus_cer(r[main_lang]), 'clips_top1_target_or_hindi': int(main_lang.sum()),
        'CER_top1_third_language': corpus_cer(r[~main_lang]), 'clips_top1_third_language': int((~main_lang).sum()),
        'pool_hours_third_language': float(pool.loc[~pool['top1'].isin([target, 'Hindi']), 'duration_s'].sum() / 3600)})

    rows = []
    for q in np.arange(0, 0.501, 0.025):
        thr = float(pool['mean_logprob'].quantile(q))
        kr, kp = r[r['mean_logprob'] >= thr], pool[pool['mean_logprob'] >= thr]
        rows.append({'pool_removed_share': round(float(1 - len(kp) / len(pool)), 4), 'threshold': thr,
                     'ref_kept_CER': corpus_cer(kr), 'ref_removed_CER': corpus_cer(r[r['mean_logprob'] < thr]),
                     'pool_kept_hours': float(kp['duration_s'].sum() / 3600)})
    c = pd.DataFrame(rows)
    c.to_csv(out / 'confidence_by_quantile.csv', index=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(c['pool_removed_share'] * 100, c['ref_kept_CER'], 'o-', ms=3, label='kept')
    ax[0].plot(c['pool_removed_share'] * 100, c['ref_removed_CER'], 's-', ms=3, label='removed')
    ax[0].set(xlabel='% of pool removed by the confidence filter', ylabel='corpus CER vs human transcript',
              title=f'{a.language}: {len(r):,} human-transcribed clips')
    ax[1].plot(c['threshold'], c['pool_kept_hours'], 'o-', ms=3, color='C2')
    ax[1].set(xlabel='threshold (mean log-prob per token)', ylabel='hours kept')
    for x in ax:
        x.grid(alpha=.3)
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(out / 'confidence_by_quantile.png', dpi=140)
    print(c.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
