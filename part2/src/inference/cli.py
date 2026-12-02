"""Command line of the Part 2 inference pipeline.

One item:
    python -m src.inference.cli --enroll E.wav --enroll-lang hi --text "..." --lang bho \
        --out out.wav [--key ITEM_ID] [--system final|voice_gain_baseline] [--seed 42] [--speed 1.0]
Batch (a CSV with columns enrollment, enroll_lang, text, lang, key and optionally out and inputs_dir; other columns
are ignored; a relative enrollment path is relative to <CSV folder>/<inputs_dir> (inputs_dir: written by
prepare_inputs; absent = the CSV's folder); a relative out is relative to --out-dir; out defaults to
<out-dir>/<safe(key)>.wav):
    python -m src.inference.cli --batch items.csv --out-dir DIR [--part J --parts N] [--system ...] [--seed 42] [--speed 1.0]

--speed sets OmniVoice's speaking-speed factor for every item (pace control, an optional direction: > 1 faster, < 1
slower; the long-text chunk length estimate scales with 1/speed). The default 1.0 is the evaluated system and leaves
every generation call unchanged.
--key sets the generation seed (seed_for(key) + chunk index); it defaults to the output file's name without .wav.
The inputs are only the enrollment audio, its language, the text (synthesised exactly as given) and the target
language: no enrollment transcript (the system transcribes the enrollment itself; an enrollment_text column of a
batch CSV is dropped), no gender.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from include import config as C  # noqa: E402
from include.seeding import add_seed_argument, seed_everything  # noqa: E402
from include.text import safe  # noqa: E402

REQUIRED = ('enrollment', 'enroll_lang', 'text', 'lang', 'key')
DROPPED = ('enrollment_text',)       # never passed to the system


def check(it):
    if it['lang'] not in C.LANGS:
        raise SystemExit(f"{it['key']}: lang must be one of {C.LANGS}, got {it['lang']!r}")
    if it['enroll_lang'] not in C.ENROLL_LANGS:
        raise SystemExit(f"{it['key']}: enroll_lang must be one of {C.ENROLL_LANGS}, got {it['enroll_lang']!r}")
    if not Path(it['enrollment']).exists():
        raise SystemExit(f"{it['key']}: enrollment not found: {it['enrollment']}")
    return it


def read_batch(path, out_dir):
    path = Path(path)
    with open(path, encoding='utf-8', newline='') as fh:
        rows = list(csv.DictReader(fh))
    miss = [c for c in REQUIRED if rows and c not in rows[0]]
    if miss:
        raise SystemExit(f'{path}: missing columns {miss}')
    items = []
    for r in rows:
        e = Path(r['enrollment'])
        o = Path(r.get('out') or f"{safe(r['key'])}.wav")
        base = path.parent / (r.get('inputs_dir') or '.')
        it = {**{k: v for k, v in r.items() if k not in DROPPED},
              'enrollment': str(e if e.is_absolute() else (base / e).resolve()),
              'out': str(o if o.is_absolute() else Path(out_dir) / o)}
        items.append(check(it))
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--system', default='final', choices=sorted(C.SYSTEMS))
    ap.add_argument('--enroll')
    ap.add_argument('--enroll-lang', choices=C.ENROLL_LANGS)
    ap.add_argument('--text')
    ap.add_argument('--lang', choices=C.LANGS)
    ap.add_argument('--key')
    ap.add_argument('--out')
    ap.add_argument('--batch')
    ap.add_argument('--out-dir')
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--parts', type=int, default=1)
    ap.add_argument('--speed', type=float, default=C.SPEED,
                    help='speaking-speed factor (default %(default)s = the evaluated system)')
    add_seed_argument(ap)
    a = ap.parse_args()
    if not a.speed > 0:
        ap.error('--speed must be > 0')
    seed_everything(a.seed)
    if a.batch:
        if not a.out_dir:
            ap.error('--batch needs --out-dir')
        items = read_batch(a.batch, a.out_dir)[a.part::a.parts]
    else:
        need = ['enroll', 'enroll_lang', 'text', 'lang', 'out']
        miss = [n for n in need if getattr(a, n) is None]
        if miss:
            ap.error('one item needs ' + ', '.join('--' + n.replace('_', '-') for n in miss))
        items = [check({'enrollment': str(Path(a.enroll).resolve()), 'enroll_lang': a.enroll_lang, 'text': a.text, 'lang': a.lang,
                        'key': a.key or Path(a.out).stem, 'out': a.out})]
    from src.inference.pipeline import run
    run(items, system=a.system, seed=a.seed, speed=a.speed)


if __name__ == '__main__':
    main()
