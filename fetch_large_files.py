"""Fetch the files that are too large for the git repository (listed in large_files.tsv) and check their SHA-256.

    python fetch_large_files.py            # download every missing file, verify every file
    python fetch_large_files.py --check    # verify only (exit 1 if a file is missing or differs)
    python fetch_large_files.py --only part1/ --only part3/   # only the rows whose path starts with a prefix

Files are stored in the S3 bucket named in large_files.tsv, at the exact object version listed there. The bucket is
publicly readable, so a file is downloaded over HTTPS at that version (no account or tool needed); if that fails, the AWS
CLI (`aws s3api get-object`) is tried with your credentials. A file that already exists is only verified; a download is
kept only if its SHA-256 matches.
"""
import argparse
import csv
import hashlib
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REGION = "ap-south-1"                    # region of the bucket in large_files.tsv (public HTTPS endpoint)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def download(r: dict, dest: Path) -> None:
    """HTTPS at the pinned object version, else the AWS CLI; written to a temporary name, kept only if the hash matches."""
    bucket, key = r["s3_uri"][len("s3://"):].split("/", 1)
    url = (f"https://{bucket}.s3.{REGION}.amazonaws.com/{urllib.parse.quote(key)}"
           f"?versionId={urllib.parse.quote(r['s3_version_id'])}")
    tmp = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {r['path']} ({int(r['bytes']) / 2**20:.1f} MiB)", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as f:
            for block in iter(lambda: resp.read(1 << 22), b""):
                f.write(block)
    except Exception as err:                                    # e.g. no network route: try the AWS CLI
        print(f"  HTTPS failed ({type(err).__name__}); trying the AWS CLI", flush=True)
        subprocess.run(["aws", "s3api", "get-object", "--bucket", bucket, "--key", key,
                        "--version-id", r["s3_version_id"], str(tmp)], check=True, stdout=subprocess.DEVNULL)
    if sha256(tmp) != r["sha256"]:
        tmp.unlink()
        raise SystemExit(f"downloaded {r['path']} but its SHA-256 differs from large_files.tsv; not kept")
    tmp.replace(dest)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="verify only, download nothing")
    ap.add_argument("--only", action="append", default=[], metavar="PREFIX",
                    help="only rows whose path starts with PREFIX (repeatable), e.g. part1/")
    a = ap.parse_args()
    bad = 0
    with open(ROOT / "large_files.tsv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if a.only:
        rows = [r for r in rows if r["path"].startswith(tuple(a.only))]
    for r in rows:
        dest = ROOT / r["path"]
        if not dest.exists() and not a.check:
            download(r, dest)
        if not dest.exists():
            print(f"MISSING  {r['path']}")
            bad += 1
        elif sha256(dest) != r["sha256"]:
            print(f"MISMATCH {r['path']}")
            bad += 1
        else:
            print(f"ok       {r['path']}")
    print(f"{len(rows) - bad} of {len(rows)} large files present and verified")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
