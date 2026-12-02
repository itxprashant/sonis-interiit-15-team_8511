"""Text helpers: the PS normalisation before CER, file-safe keys, hashes (sha, hkey) and the per-item generation
seed."""
import hashlib
import re
import unicodedata

from include import config as C


def norm_text(s):
    """PS normalisation before CER: Unicode NFC -> lowercase -> strip punctuation (Unicode category P*) -> collapse
    whitespace."""
    s = unicodedata.normalize('NFC', s).lower()
    s = ''.join(c for c in s if not unicodedata.category(c).startswith('P'))
    return re.sub(r'\s+', ' ', s).strip()


def safe(key):
    """A key as a file name: every run of characters outside [A-Za-z0-9_.-] becomes one underscore."""
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', key)


def sha(s):
    """SHA-256 hex digest of a string (UTF-8)."""
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def hkey(s):
    """A stable integer key of a string (first 12 hex digits of its SHA-256): seeded orders and shard assignment."""
    return int(sha(s)[:12], 16)


def seed_for(key, base=C.SEED):
    """Per-item generation seed, identical across systems: the first 8 hex digits of sha1("42|key")."""
    return int(hashlib.sha1(f'{base}|{key}'.encode()).hexdigest()[:8], 16)
