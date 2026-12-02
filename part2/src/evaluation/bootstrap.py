"""PS Appendix A, exactly: hash-based random selection and the item bootstrap (no random-number library).

selection: candidates sorted by SHA-256("seed|selection|item_id") read as an unsigned integer (ties: ID in UTF-8 byte
order); the first m are taken.
bootstrap: items sorted by ID in UTF-8 byte order (positions 0..n-1); replicate r = 1..1000 draws j = 0..n-1 the item
at position int(SHA-256("seed|bootstrap|measure|r|j"), 16) mod n; the measure is recomputed on each replicate; the
1,000 values are sorted and the CI is (value[24], value[974]). Paired measures use identical draws for both systems
(the same measure key), so a paired difference is the bootstrap of per-item differences under that key.
"""
import hashlib

import numpy as np

from src.evaluation import settings as S


def _h(text):
    return int(hashlib.sha256(text.encode('utf-8')).hexdigest(), 16)


def ps_select(item_ids, selection, m, seed=S.BOOT_SEED):
    """The first m item IDs in PS selection order."""
    order = sorted(item_ids, key=lambda i: (_h(f'{seed}|{selection}|{i}'), i.encode('utf-8')))
    return order[:m]


def draws(n, measure, seed=S.BOOT_SEED, reps=S.BOOT_REPS):
    """(reps, n) int array of item positions; row r-1 = replicate r."""
    out = np.empty((reps, n), dtype=np.int64)
    for r in range(1, reps + 1):
        for j in range(n):
            out[r - 1, j] = _h(f'{seed}|bootstrap|{measure}|{r}|{j}') % n
    return out


def ci_positions(reps):
    """Zero-based CI endpoints: 24 and 974 for the PS's 1,000 replicates (2.5 % / 97.5 %, no interpolation)."""
    return (S.BOOT_LO, S.BOOT_HI) if reps == S.BOOT_REPS else (round(0.025 * reps) - 1, round(0.975 * reps) - 1)


def sorted_keys(keys):
    return sorted(keys, key=lambda k: k.encode('utf-8'))


def ps_bootstrap(value_by_key, measure, seed=S.BOOT_SEED, reps=S.BOOT_REPS):
    """Mean and 95 % CI of the per-item values (or paired differences) {item_id: value}. Returns (mean, lo, hi, n)."""
    keys = sorted_keys(value_by_key)
    x = np.array([value_by_key[k] for k in keys], float)
    n = len(x)
    if n == 0:
        return float('nan'), float('nan'), float('nan'), 0
    reps_v = np.sort(x[draws(n, measure, seed, reps)].mean(1))
    lo, hi = ci_positions(reps)
    return float(x.mean()), float(reps_v[lo]), float(reps_v[hi]), n


def ps_bootstrap_lang_mean(values_by_lang, measure_of_lang, seed=S.BOOT_SEED, reps=S.BOOT_REPS):
    """PS Part 2 cross-language value: each language resampled separately under its own key, then the language means
    averaged in each replicate. values_by_lang = {lang: {item_id: value}}. Returns (mean, lo, hi, n_total)."""
    means, reps_all, n_tot = [], [], 0
    for lang, vals in values_by_lang.items():
        keys = sorted_keys(vals)
        x = np.array([vals[k] for k in keys], float)
        means.append(x.mean())
        reps_all.append(x[draws(len(x), measure_of_lang(lang), seed, reps)].mean(1))
        n_tot += len(x)
    rv = np.sort(np.mean(reps_all, axis=0))
    lo, hi = ci_positions(reps)
    return float(np.mean(means)), float(rv[lo]), float(rv[hi]), n_tot


def measure_key(metric, lang):
    """PS key for the PS measures (part2_speaker_similarity/<lang>, part2_intelligibility/<lang>); <metric>/<lang>
    for the additional measures."""
    return f'{S.PS_KEY.get(metric, metric)}/{lang}'
