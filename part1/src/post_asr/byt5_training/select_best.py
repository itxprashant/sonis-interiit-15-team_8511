"""Keep the better of the two ByT5 correctors of a language and install it as weights/byt5_<lang>/.

The two runs differ only in the starting point: google/byt5-small (work_scratch/) and the Bhojpuri corrector
(work_from_bhojpuri/). Each already chose its own change cap tau on the validation split (pipeline.py evaluate).
The winner is the run with the lower validation word error rate of its final output (light normalisation), the
criterion pipeline.py itself uses to choose tau; the test split is not looked at.

    python byt5_training/select_best.py --language Maithili
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import pandas as pd                                                    # noqa: E402
from include import config as C                                          # noqa: E402
import pipeline as P                                                   # noqa: E402  (the pipeline.py)


def dev_wer(data, work):
    d = P.load(data)
    conv = P.Conventions.load(work / 'conv3a.json')
    tau = json.loads((work / 'cap.json').read_text())['tau']
    clips = pd.read_csv(work / 'lb_clips.csv', keep_default_na=False, dtype={'key': str})
    pred = pd.read_csv(work / 'byt5_pred.csv', keep_default_na=False, dtype={'key': str})
    x = d[d.split != 'train'].reset_index(drop=True)
    x['src3a'], x['byt5'] = [conv.apply(h) for h in x.hypothesis], list(pred.byt5)
    dv = x[x.split == 'dev']
    final = [P.gate(i, o, tau) for i, o in zip(dv.src3a, dv.byt5)]
    return P.score(dv.reference_clean, final, 'light')[0], tau


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--language', required=True, choices=sorted(C.LANGUAGES))
    a = p.parse_args()
    base = C.lang_dir(a.language) / 'byt5_training'
    res = {name: dict(zip(('dev_wer_light', 'tau'), dev_wer(base / 'data.csv', base / name)))
           for name in ('work_scratch', 'work_from_bhojpuri')}
    best = min(res, key=lambda k: res[k]['dev_wer_light'])
    dest = C.BYT5_DIR / C.LANGUAGES[a.language]['byt5']
    if dest.exists():
        raise SystemExit(f'{dest} exists; not overwritten')
    (dest / 'artifacts').mkdir(parents=True)
    shutil.copytree(base / best / 'byt5_best', dest / 'byt5_best')
    for f in ('conv3a.json', 'cap.json', 'lexicon.json', 'report.md'):
        shutil.copy2(base / best / f, dest / 'artifacts' / f)
    (dest / 'artifacts/selection.json').write_text(json.dumps({'runs': res, 'chosen': best}, indent=2) + '\n')
    print(json.dumps({'runs': res, 'chosen': best, 'installed': str(dest)}, indent=2))


if __name__ == '__main__':
    main()
