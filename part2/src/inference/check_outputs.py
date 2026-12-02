"""Completeness check of a folder of Part 2 outputs against its items CSV (the src.inference.cli batch contract).

    python -m src.inference.check_outputs --batch items.csv --out-dir DIR [--sr 24000] [--min-sec 0.3]
                                          [--max-sec 120] [--manifest manifest.csv]

Every item must have exactly one output file (the cli's out path: a relative out is under --out-dir, default
<out-dir>/<safe(key)>.wav), and no two items may share one. Each file must be a readable WAV, mono, 16-bit PCM, at
--sr Hz (the system and the zero-shot baseline both write 24 kHz), finite, not silent (peak >= 1e-3), and last between
--min-sec and --max-sec. WAV files in DIR that belong to no item are reported too. A duration far from the text's
estimate (chunking.weight x SPW; below 0.25 x or above 4 x + 3 s) is a warning, not a failure. Exit status 1 if any
problem, else 0. --manifest writes key, file (relative to DIR), lang, sec, sr, sha256 for every item.
"""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from include import config as C  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def check_file(path, sr, min_sec, max_sec):
    """-> (problems, info) for one output file."""
    import numpy as np
    import soundfile as sf
    try:
        info = sf.info(str(path))
        x, rate = sf.read(str(path), dtype='float32', always_2d=True)
    except Exception as e:  # noqa: BLE001  (any unreadable file is a problem to list, not a crash)
        return [f'unreadable ({type(e).__name__}: {e})'], {}
    p = []
    if info.format != 'WAV':
        p.append(f'format {info.format}, not WAV')
    if info.subtype != 'PCM_16':
        p.append(f'subtype {info.subtype}, not PCM_16')
    if rate != sr:
        p.append(f'sample rate {rate}, not {sr}')
    if x.shape[1] != 1:
        p.append(f'{x.shape[1]} channels, not mono')
    sec = x.shape[0] / rate if rate else 0.0
    if not np.all(np.isfinite(x)):
        p.append('non-finite samples')
    elif x.size == 0 or float(np.max(np.abs(x))) < 1e-3:
        p.append('silent (peak < 1e-3)')
    if not min_sec <= sec <= max_sec:
        p.append(f'duration {sec:.2f} s outside [{min_sec}, {max_sec}]')
    return p, {'sec': round(sec, 3), 'sr': rate}


def check(items, out_dir, sr=C.SR, min_sec=0.3, max_sec=120.0):
    """items: read_batch rows -> (problems [(key, text)], warnings [(key, text)], rows)."""
    from src.inference.chunking import weight
    problems, warnings, rows, seen = [], [], [], {}
    keys = {}
    for it in items:
        keys[it['key']] = keys.get(it['key'], 0) + 1
        seen.setdefault(str(Path(it['out']).resolve()), []).append(it['key'])
    problems += [(k, f'key appears {n} times') for k, n in keys.items() if n > 1]
    problems += [(ks[0], f'{len(ks)} items share one output file {f}: {ks}') for f, ks in seen.items() if len(ks) > 1]
    for it in items:
        f = Path(it['out'])
        if not f.exists():
            problems.append((it['key'], f'missing output {f}'))
            continue
        p, info = check_file(f, sr, min_sec, max_sec)
        problems += [(it['key'], f'{f}: {x}') for x in p]
        if info:
            est = weight(it['text']) * C.SPW
            if info['sec'] < 0.25 * est or info['sec'] > 4 * est + 3:
                warnings.append((it['key'], f"{f}: {info['sec']} s for a text of about {est:.1f} s"))
            try:
                rel = str(f.resolve().relative_to(Path(out_dir).resolve()))
            except ValueError:
                rel = str(f)
            rows.append({'key': it['key'], 'file': rel, 'lang': it['lang'], 'sec': info['sec'], 'sr': info['sr'],
                         'sha256': sha256(f)})
    for f in sorted(Path(out_dir).rglob('*.wav')) if Path(out_dir).exists() else []:
        if str(f.resolve()) not in seen:
            problems.append(('-', f'file of no item: {f}'))
    return problems, warnings, rows


def main():
    from src.inference.cli import read_batch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--batch', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--sr', type=int, default=C.SR)
    ap.add_argument('--min-sec', type=float, default=0.3)
    ap.add_argument('--max-sec', type=float, default=120.0)
    ap.add_argument('--manifest')
    a = ap.parse_args()
    items = read_batch(a.batch, a.out_dir)
    problems, warnings, rows = check(items, a.out_dir, a.sr, a.min_sec, a.max_sec)
    for k, w in warnings:
        print(f'WARNING {k}: {w}')
    for k, p in problems:
        print(f'PROBLEM {k}: {p}')
    if a.manifest:
        Path(a.manifest).parent.mkdir(parents=True, exist_ok=True)
        with open(a.manifest, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, ['key', 'file', 'lang', 'sec', 'sr', 'sha256'])
            w.writeheader()
            w.writerows(rows)
    ok = len(items) - len({k for k, _ in problems if k != '-'})
    print(f'{ok} of {len(items)} items OK; {len(problems)} problems, {len(warnings)} warnings')
    sys.exit(1 if problems else 0)


if __name__ == '__main__':
    main()
