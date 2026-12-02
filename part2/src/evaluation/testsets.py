"""Test-set report (CPU), after generate / score / merge ran with --evalset gold|handwritten|hard.

    python -m src.evaluation.testsets [--systems final] [--out <P2_RESULTS_DIR>/testsets]

Per set x language x system: Whisper CER and main-ASR CER against the normalised text the system spoke, spelled-digit
recall, WavLM-SV, each with a 95 % PS bootstrap CI (key <set>/<measure>/<lang>); and the script-mismatch table: CER by
the share of Latin-script letters in the reference (the references keep English words in Latin script, the Indic ASRs
write them in native script, so main-ASR CER counts correctly spoken English words as errors).
Digit recall = min(1, heard / expected): expected = spelled digit words (zero / oh / one ... nine) in the text; heard =
digits the ASR wrote as numerals + digit words it wrote out (Whisper turns "seven nine one" into "791").
"""
import argparse
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from include.seeding import seed_everything  # noqa: E402
from include.text import norm_text  # noqa: E402
from src.evaluation import settings as S  # noqa: E402
from src.evaluation.bootstrap import ps_bootstrap  # noqa: E402

LATIN_BINS = ([-0.01, 0.0, 0.10, 0.25, 0.50, 1.0], ['0 %', '0-10 %', '10-25 %', '25-50 %', '> 50 %'])


def expected_digits(text):
    return sum(1 for w in re.findall(r'[A-Za-z]+', str(text)) if w.lower() in S.DIGITS)


def heard_digits(hyp):
    return len(re.findall(r'[0-9]', str(hyp))) + expected_digits(hyp)


def digit_recall(text, hyp):
    e = expected_digits(text)
    return min(1.0, heard_digits(hyp) / e) if e else np.nan


def latin_share(t):
    letters = [c for c in norm_text(str(t)) if c.isalpha() or unicodedata.category(c).startswith('M')]
    return sum(c.isascii() for c in letters) / max(1, len(letters))


def summarise(d, seed):
    rows = []
    for (tset, tgt, s), x in d.groupby(['tset', 'tgt', 'system']):
        row = {'tset': tset, 'tgt': tgt, 'system': s, 'n': len(x)}
        for m in ('cer', 'cer_main', 'digit_recall', 'sim'):
            v = x.set_index('key')[m].dropna().to_dict() if m in x else {}
            if len(v) >= S.MIN_ITEMS:
                row[m], row[f'{m}_lo'], row[f'{m}_hi'], row[f'{m}_n'] = ps_bootstrap(v, f'{tset}/{m}/{tgt}', seed)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--systems', default='final')
    ap.add_argument('--out', default=str(S.RESULTS_DIR / 'testsets'))
    ap.add_argument('--seed', type=int, default=S.BOOT_SEED)
    a = ap.parse_args()
    seed_everything(a.seed)
    import json
    parts = []
    for tset in S.TESTSETS:
        items = {it['key']: it for it in json.loads((S.EVAL_DIR / 'testsets' / f'items_{tset}.json').read_text())}
        for s in a.systems.split(','):
            f = S.details_path(s, tset)
            if f.exists():
                x = pd.read_csv(f)
                x['tset'], x['text'] = tset, [items[k]['text'] for k in x.key]
                parts.append(x)
    d = pd.concat(parts)
    d['digit_recall'] = [digit_recall(t, h) for t, h in zip(d.text, d.hyp.fillna(''))]
    d['latin_bin'] = pd.cut([latin_share(t) for t in d.text], LATIN_BINS[0], labels=LATIN_BINS[1])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summ = summarise(d, a.seed)
    summ.to_csv(out / 'summary.csv', index=False)
    hl = d[d.tgt.isin(['hi', 'ta', 'bho'])]
    mism = hl.groupby(['tgt', 'latin_bin'], observed=True).agg(n=('cer', 'size'), cer_main=('cer_main', 'mean'),
                                                               cer=('cer', 'mean')).reset_index()
    mism.to_csv(out / 'script_mismatch.csv', index=False)
    f = lambda v: '' if v is None or pd.isna(v) else f'{v:.3f}'  # noqa: E731
    md = ['# Test sentences', '', 'Input = the normalised text the system speaks. Automatic measures only; 95 % PS '
          'bootstrap CIs over items. Whisper writes digit strings as numerals, which inflates CER on number-heavy '
          'text; digit recall does not.', '',
          '| set | language | system | n | Whisper CER | main-ASR CER | digit recall | WavLM-SV |', '|---|---|---|---|---|---|---|---|']
    for r in summ.to_dict('records'):
        c = lambda m: f"{f(r.get(m))} [{f(r.get(m + '_lo'))}, {f(r.get(m + '_hi'))}]" if pd.notna(r.get(m)) else ''  # noqa: E731
        md.append(f"| {r['tset']} | {r['tgt']} | {r['system']} | {r['n']} | {c('cer')} | {c('cer_main')} | "
                  f"{c('digit_recall')} | {c('sim')} |")
    md += ['', '## Script mismatch: CER by share of Latin letters in the reference', '',
           '| language | Latin share | n | main-ASR CER | Whisper CER |', '|---|---|---|---|---|']
    md += [f'| {r.tgt} | {r.latin_bin} | {r.n} | {f(r.cer_main)} | {f(r.cer)} |' for r in mism.itertuples()]
    (out / 'REPORT.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
