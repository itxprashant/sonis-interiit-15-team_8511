"""Fetch the Part 2 large files (trained weights and donor banks, listed in large_files.tsv) and check their SHA-256.

    python fetch_large_files.py              # download every missing file, verify every file
    python fetch_large_files.py --check      # verify only (exit 1 if a file is missing or differs)
    python fetch_large_files.py --jobs 32    # parallel downloads (default 16)

Every row of large_files.tsv is one file under large/ (the default P2_LARGE_DIR): large/weights/... (OmniVoice LoRA
and language prompts, Seed-VC, the voice-gain baseline's weights, the GOP recogniser), large/bank/... (the final
system's donor bank) and large/bank_voice_gain_baseline/... (the voice-gain baseline's donor bank). Files are stored
in the S3 bucket named in large_files.tsv, at the exact object version listed there. The bucket is publicly readable,
so a file is downloaded over HTTPS at that version (no account or tool needed); if that fails,
the AWS CLI (`aws s3api get-object`) is tried with your credentials. A file that already exists is only verified; a
download is kept only if its SHA-256 matches. Keep the files at these paths, or move the whole large/ folder elsewhere
and point P2_LARGE_DIR at it. Licences of these files: NOTICE.
"""
import argparse
import csv
import hashlib
import subprocess
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REGION = "ap-south-1"                    # region of the bucket in large_files.tsv (public HTTPS endpoint)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def download(r: dict, dest: Path) -> str | None:
    """HTTPS at the pinned object version, else the AWS CLI; written to a temporary name, kept only if the hash matches.
    Returns None on success, else the reason."""
    if not r.get("s3_version_id"):
        return "not uploaded (no s3_version_id in large_files.tsv)"
    bucket, key = r["s3_uri"][len("s3://"):].split("/", 1)
    url = (f"https://{bucket}.s3.{REGION}.amazonaws.com/{urllib.parse.quote(key)}"
           f"?versionId={urllib.parse.quote(r['s3_version_id'])}")
    tmp = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as f:
            for block in iter(lambda: resp.read(1 << 22), b""):
                f.write(block)
    except Exception:                                           # e.g. no network route: try the AWS CLI
        try:
            subprocess.run(["aws", "s3api", "get-object", "--bucket", bucket, "--key", key,
                            "--version-id", r["s3_version_id"], str(tmp)], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as err:
            tmp.unlink(missing_ok=True)
            return f"download failed (HTTPS and AWS CLI: {type(err).__name__})"
    if sha256(tmp) != r["sha256"]:
        tmp.unlink()
        return "downloaded, but its SHA-256 differs from large_files.tsv; not kept"
    tmp.replace(dest)
    return None


def one(r: dict, check_only: bool) -> tuple[str, str]:
    dest = ROOT / r["path"]
    if not dest.exists():
        if check_only:
            return "MISSING", r["path"]
        why = download(r, dest)
        if why:
            return "MISSING", f"{r['path']} ({why})"
    if dest.stat().st_size != int(r["bytes"]) or sha256(dest) != r["sha256"]:
        return "MISMATCH", r["path"]
    return "ok", r["path"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="verify only, download nothing")
    ap.add_argument("--jobs", type=int, default=16, help="parallel downloads and checks")
    a = ap.parse_args()
    if not (ROOT / "large_files.tsv").exists():
        sys.exit("large_files.tsv not found next to this script (it is written by tools/make_large_files_tsv.py)")
    with open(ROOT / "large_files.tsv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    todo = sum(not (ROOT / r["path"]).exists() for r in rows)
    print(f"{len(rows)} large files, {sum(int(r['bytes']) for r in rows) / 2**30:.2f} GiB; "
          f"{todo} {'missing' if a.check else 'to download'}", flush=True)
    bad, done = [], 0
    with ThreadPoolExecutor(max(1, a.jobs)) as ex:
        for status, what in ex.map(lambda r: one(r, a.check), rows):
            done += 1
            if status != "ok":
                bad.append(f"{status:<8} {what}")
                print(bad[-1], flush=True)
            elif done % 1000 == 0:
                print(f"  {done} of {len(rows)} done", flush=True)
    print(f"{len(rows) - len(bad)} of {len(rows)} large files present and verified")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
