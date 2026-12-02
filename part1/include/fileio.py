"""Small file helpers: atomic CSV/JSON writes, a resumable JSON-lines journal, and K-of-N slicing."""
import csv
import hashlib
import json
from pathlib import Path


def require(*paths, hint=''):
    """Stop with a readable message (exit code 1) when an input file or folder is missing, instead of a traceback."""
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        raise SystemExit('missing input: ' + ', '.join(missing) + (f'\n  {hint}' if hint else ''))


def read_csv(path):
    require(path, hint='run the earlier pipeline step that writes it first (README, "Quick start")')
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path, fields, rows):
    """Write atomically: a crash never leaves a half-written table behind."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n')
    tmp.replace(path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def shard(rows, k, n):
    """Rows k, k+n, k+2n, ... -- the slice one job of n handles."""
    if not 0 <= k < n:
        raise ValueError(f'need 0 <= k < n, got k={k} n={n}')
    return rows[k::n]


class Journal:
    """Append-only JSON-lines record of finished items, keyed by 'idx', so an interrupted job resumes."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done = self.read_done(self.path)
        self._f = self.path.open('a', encoding='utf-8')

    @staticmethod
    def read_done(path):
        """The finished records of a journal (read only; a journal another process is writing is fine)."""
        done = {}
        path = Path(path)
        if path.exists():
            with path.open(encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:                       # a torn last line from a killed job is skipped
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        done[str(rec['idx'])] = rec
        return done

    def add(self, rec):
        self.done[str(rec['idx'])] = rec
        self._f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        self._f.flush()

    def close(self):
        self._f.close()
