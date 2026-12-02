"""Appendix A of the problem statement: the required random selection and bootstrap (Track 1).

No random-number library is used. Every choice is a SHA-256 of a fixed text:
  selection  sha256("seed|selection|item_id"), candidates sorted by the hash read as an unsigned
             hexadecimal integer, ties by ID in ascending UTF-8 byte order; take the first m.
  bootstrap  1,000 replicates r = 1..1000, n draws j = 0..n-1 each; draw j selects the item at
             zero-based position sha256("seed|bootstrap|measure|r|j") mod n of the items sorted by ID
             (UTF-8 byte order). The CI is the 25th and 975th sorted values (positions 24 and 974),
             with no interpolation. No replicate is dropped or drawn again.
Text is UTF-8 with literal '|' separators, no spaces, no byte-order mark and no trailing newline;
integers are decimal without leading zeros.
"""
import hashlib

REPLICATES = 1000
CI_POSITIONS = (24, 974)


def _int(text):
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


def _seed(seed):
    seed = int(seed)
    if seed < 0:
        raise ValueError("the seed is a nonnegative integer")
    return str(seed)


def utf8_sorted(ids):
    """IDs in ascending UTF-8 byte order (case-sensitive)."""
    return sorted(ids, key=lambda s: s.encode("utf-8"))


def pooled_id(team_id, item_id):
    return f"{team_id}/{item_id}"


def pair_id(clip_a, clip_b):
    """ID of a ranking pair: its two pooled clip IDs in UTF-8 order, joined with '~'."""
    return "~".join(utf8_sorted([clip_a, clip_b]))


def select(seed, selection, ids, m):
    """The first m candidates by sha256(seed|selection|id)."""
    s = _seed(seed)
    ranked = sorted(ids, key=lambda i: (_int(f"{s}|{selection}|{i}"), i.encode("utf-8")))
    return ranked[:m]


def draws(seed, measure, r, n):
    """Zero-based item positions of replicate r (1-based) for n sorted items."""
    s = _seed(seed)
    return [_int(f"{s}|bootstrap|{measure}|{r}|{j}") % n for j in range(n)]


def ci(values):
    """95% CI endpoints from exactly 1,000 replicate values."""
    if len(values) != REPLICATES:
        raise ValueError(f"expected {REPLICATES} replicate values, got {len(values)}")
    v = sorted(values)
    return v[CI_POSITIONS[0]], v[CI_POSITIONS[1]]
