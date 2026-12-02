"""HTTP fetch with SHA-256. Skip non-empty files unless force=True."""

from __future__ import annotations

import hashlib
import shutil
import ssl
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterable
from pathlib import Path

from dataset_generation.data.harvest.const import RAW, UA

_CTX = ssl.create_default_context()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get(url: str, dest: Path, *, force: bool = False, timeout: int = 300) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0 and not force:
        digest = sha256_file(dest)
        print(f"have {dest} ({dest.stat().st_size} bytes sha256={digest[:12]})")
        return {"ok": True, "url": url, "path": str(dest), "bytes": dest.stat().st_size, "sha256": digest, "cached": True}
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_CTX) as resp:
            data = resp.read()
            final = resp.geturl()
    except urllib.error.HTTPError as exc:
        print(f"FAIL {url}: HTTP {exc.code}", file=sys.stderr)
        return {"ok": False, "url": url, "path": str(dest), "error": f"HTTP {exc.code}"}
    except Exception as exc:  # noqa: BLE001 - a failing item is recorded, the run goes on
        print(f"FAIL {url}: {exc}", file=sys.stderr)
        return {"ok": False, "url": url, "path": str(dest), "error": str(exc)}
    dest.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    print(f"got  {dest} ({len(data)} bytes sha256={digest[:12]})")
    return {
        "ok": True,
        "url": url,
        "final_url": final,
        "path": str(dest),
        "bytes": len(data),
        "sha256": digest,
        "cached": False,
    }


def hf(repo: str, filename: str, dest: Path, *, revision: str = "main", force: bool = False) -> dict:
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}"
    rec = get(url, dest, force=force)
    if rec.get("ok"):
        return rec
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        rec["error"] = rec.get("error", "") + "; huggingface_hub missing"
        return rec
    try:
        local = hf_hub_download(
            repo_id=repo,
            filename=filename,
            repo_type="dataset",
            revision=revision,
            force_download=force,
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        if Path(local).resolve() != dest.resolve():
            shutil.copy2(local, dest)
        digest = sha256_file(dest)
        print(f"got  {dest} via huggingface_hub sha256={digest[:12]}")
        return {"ok": True, "url": url, "path": str(dest), "bytes": dest.stat().st_size, "sha256": digest, "via": "huggingface_hub"}
    except Exception as exc:  # noqa: BLE001 - a failing item is recorded, the run goes on
        print(f"FAIL hf {repo}/{filename}: {exc}", file=sys.stderr)
        return {"ok": False, "url": url, "path": str(dest), "error": str(exc)}


def unzip(src: Path, dest_dir: Path, *, members: Iterable[str] | None = None) -> list[str]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    with zipfile.ZipFile(src) as zf:
        names = list(members) if members is not None else sorted(zf.namelist())
        for name in names:
            if name.endswith("/") or name.startswith("__MACOSX"):
                continue
            stem = Path(name).name.lower()
            if "train" not in stem and any(p in stem for p in ("test", "valid", "dev")):
                continue
            target = dest_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(name))
            written.append(str(target))
    return written


def extract_tar_matching(src: Path, dest_dir: Path, pred) -> list[str]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    with tarfile.open(src, "r:*") as tf:
        for member in sorted(tf.getmembers(), key=lambda m: m.name):
            if not member.isfile() or not pred(member.name):
                continue
            target = dest_dir / Path(member.name).name
            src_f = tf.extractfile(member)
            if src_f is None:
                continue
            target.write_bytes(src_f.read())
            written.append(str(target))
    return written


def fetch_all(
    *,
    force: bool = False,
    skip: frozenset[str] | set[str] = frozenset(),
    only: frozenset[str] | set[str] | None = None,
) -> list[dict]:
    from dataset_generation.data.harvest.catalog import ARTIFACTS

    RAW.mkdir(parents=True, exist_ok=True)
    recs = []
    for art in ARTIFACTS:
        if only is not None and art["source"] not in only:
            recs.append({"ok": True, "skipped": True, "source": art["source"], "name": art["name"]})
            print(f"skip {art['source']}/{art['name']}")
            continue
        if art["source"] in skip:
            recs.append({"ok": True, "skipped": True, "source": art["source"], "name": art["name"]})
            print(f"skip {art['source']}/{art['name']}")
            continue
        dest = RAW / art["dest"]
        if art["kind"] == "http":
            rec = get(art["url"], dest, force=force, timeout=art.get("timeout", 300))
        elif art["kind"] == "hf":
            rec = hf(art["repo"], art["filename"], dest, revision=art.get("revision", "main"), force=force)
        else:
            rec = {"ok": False, "error": f"unknown kind {art['kind']}", "path": str(dest)}
        rec["source"] = art["source"]
        rec["name"] = art["name"]
        recs.append(rec)
        if rec.get("ok") and art.get("unzip"):
            unzip(dest, dest.parent / art["unzip"])
    return recs
