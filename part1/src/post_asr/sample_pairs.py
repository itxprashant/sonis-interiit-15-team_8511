"""The PS's Appendix A, for Part 1: the seeded selection of the 200 pairs of each manifest that the organizers'
listeners check, and the bootstrap confidence interval of precision. No random-number library is used.

Selection: each candidate's key is SHA-256 of the UTF-8 text  seed|selection|item_id  (no spaces, no newline), read
as an unsigned hexadecimal integer; candidates are sorted by key, ties by item_id in ascending UTF-8 byte order; the
first m are taken. Part 1 uses selection = part1_pipeline_pairs / part1_baseline_pairs with m = 200 (all pairs if a
manifest has fewer), item_id = pair_id.

Bootstrap: items sorted by ID in UTF-8 byte order, positions 0..n-1; replicates r = 1..1000, draws j = 0..n-1; draw
(r, j) takes the item at position  int(SHA-256(seed|bootstrap|measure|r|j), 16) mod n. Part 1 precision uses the
measure keys precision_pipeline and precision_baseline.

    python -m src.post_asr.sample_pairs --language Maithili --seed <published seed> [--out DIR]
writes sampled_pipeline_pairs.csv and sampled_baseline_pairs.csv (the manifest rows, in selection order, with their
rank) for outputs.zip.
"""
import argparse
import hashlib
from pathlib import Path

import pandas as pd

from include import config as C

M_PAIRS = 200
REPLICATES = 1000
SELECTIONS = {'pipeline': ('pipeline_manifest.csv', 'part1_pipeline_pairs', 'precision_pipeline'),
              'baseline': ('baseline_pipeline_manifest.csv', 'part1_baseline_pairs', 'precision_baseline')}


def sha_int(text):
    return int(hashlib.sha256(text.encode('utf-8')).hexdigest(), 16)


def select(seed, selection, item_ids, m):
    """Appendix A random selection: the first m item_ids by SHA-256(seed|selection|item_id), ties by UTF-8 bytes."""
    if int(seed) < 0:
        raise ValueError('the seed is a nonnegative integer')
    s = str(int(seed))                                    # decimal, no leading zeros
    ranked = sorted(item_ids, key=lambda i: (sha_int(f'{s}|{selection}|{i}'), i.encode('utf-8')))
    return ranked[:m]


def bootstrap_indices(seed, measure, n, replicates=REPLICATES):
    """Appendix A bootstrap draws: for each replicate r = 1..R, the n positions drawn with replacement."""
    s = str(int(seed))
    return [[sha_int(f'{s}|bootstrap|{measure}|{r}|{j}') % n for j in range(n)] for r in range(1, replicates + 1)]


def ci_positions(replicates=REPLICATES, level=0.95):
    """Zero-based positions of the interval endpoints in the sorted replicate values. Appendix A: the 25th and 975th
    values of 1,000 replicates, i.e. positions 24 and 974, no interpolation. round() keeps float error (1 - 0.95 is
    0.050000000000000044) from shifting a position."""
    lo = round((1 - level) / 2 * replicates) - 1
    hi = round((1 + level) / 2 * replicates) - 1
    return max(0, lo), min(replicates - 1, hi)


def precision_ci(seed, measure, scores, replicates=REPLICATES, level=0.95):
    """Mean pair score and its percentile bootstrap interval. scores: {pair_id: share of listeners who marked it
    correct}. Items are ordered by ID in UTF-8 byte order before resampling, as Appendix A requires."""
    ids = sorted(scores, key=lambda i: i.encode('utf-8'))
    vals = [scores[i] for i in ids]
    n = len(vals)
    means = sorted(sum(vals[k] for k in draw) / n for draw in bootstrap_indices(seed, measure, n, replicates))
    lo_pos, hi_pos = ci_positions(replicates, level)
    return sum(vals) / n, means[lo_pos], means[hi_pos]


def sample(language, seed, out=None):
    man = C.MANIFESTS / language.lower()
    out = Path(out) if out else C.lang_dir(language) / 'outputs'
    out.mkdir(parents=True, exist_ok=True)
    for name, (csv, selection, _) in SELECTIONS.items():
        if not (man / csv).exists():
            raise SystemExit(f'missing input: {man / csv}\n  run src.post_asr.package first')
        m = pd.read_csv(man / csv, dtype=str, keep_default_na=False)
        chosen = select(seed, selection, list(m['pair_id']), M_PAIRS)
        rows = m.set_index('pair_id').loc[chosen].reset_index()
        rows.insert(0, 'rank', range(1, len(rows) + 1))
        rows.insert(1, 'pipeline', name)
        rows.to_csv(out / f'sampled_{name}_pairs.csv', index=False)
        missing = max(0, M_PAIRS - len(m))
        print(f'{language} {name}: {len(rows)} of {len(m)} pairs selected'
              + (f'; {missing} missing pairs count as incorrect' if missing else '') + f' -> {out}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--language', required=True, choices=sorted(C.LANGUAGES))
    p.add_argument('--seed', required=True, type=int, help='the seed published with the evaluation inputs')
    p.add_argument('--out')
    a = p.parse_args()
    sample(a.language, a.seed, a.out)


if __name__ == '__main__':
    main()
