"""Character error rate with the PS normalisation (include.text.norm_text) applied to both sides."""
from include.text import norm_text


def edit_distance(a, b):
    """Levenshtein distance between two sequences (unit costs)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def cer(ref, hyp):
    """Edit distance / reference length on normalised characters; an empty reference gives 0 (empty hypothesis) or 1."""
    r, h = norm_text(ref), norm_text(hyp)
    if not r:
        return float(len(h) > 0)
    return edit_distance(r, h) / len(r)
