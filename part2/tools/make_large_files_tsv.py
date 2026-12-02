"""Write large_files.tsv (read by fetch_large_files.py) from a large-files folder.

    python -m tools.make_large_files_tsv [--large DIR] [--out large_files.tsv] [--bucket s3://rime-weights/part2]

Walks every file under DIR (default: P2_LARGE_DIR, i.e. large/), in sorted order, and writes one row per file:
  path           large/<path inside DIR>  (relative to the repository root: where fetch_large_files.py puts it)
  bytes          file size
  sha256         SHA-256 of the file
  s3_uri         <bucket>/large/<path inside DIR>
  s3_version_id  empty: filled in after the upload (fetch_large_files.py skips rows without one)
  url            empty: filled in with the version (https://<bucket>.s3.ap-south-1.amazonaws.com/<key>?versionId=<id>,
                 the link fetch_large_files.py downloads)
Hashing reads every byte (several GB, thousands of files): run it as a batch job, not on a shared login node.
Nothing is uploaded.
"""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from include import config as C  # noqa: E402

FIELDS = ['path', 'bytes', 'sha256', 's3_uri', 's3_version_id', 'url']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def rows(large, bucket):
    """One dict per regular file under `large` (sorted by relative path; symlinks are followed)."""
    large = Path(large)
    for p in sorted(q for q in large.rglob('*') if q.is_file()):
        rel = p.relative_to(large).as_posix()
        yield {'path': f'large/{rel}', 'bytes': p.stat().st_size, 'sha256': sha256(p),
               's3_uri': f"{bucket.rstrip('/')}/large/{rel}", 's3_version_id': '', 'url': ''}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--large', default=str(C.LARGE_DIR), help='the large-files folder (default: P2_LARGE_DIR)')
    ap.add_argument('--out', default=str(C.FINAL / 'large_files.tsv'))
    ap.add_argument('--bucket', default='s3://rime-weights/part2')
    a = ap.parse_args()
    if not Path(a.large).is_dir():
        raise SystemExit(f'not a folder: {a.large}')
    n = size = 0
    with open(a.out, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, FIELDS, delimiter='\t', lineterminator='\n')
        w.writeheader()
        for r in rows(a.large, a.bucket):
            w.writerow(r)
            n, size = n + 1, size + r['bytes']
            if n % 500 == 0:
                print(f'{n} files hashed', flush=True)
    print(f'{n} files, {size / 2**30:.2f} GiB -> {a.out}')


if __name__ == '__main__':
    main()
