"""SHA-256 of every file of the shipped models, for freeze.txt (``eval/jobs/hash_models.sh`` calls this; stdlib only).

    python -m eval.release.hash_models hash  --out DIR NAME=PATH [NAME=PATH ...]   # PATH: a folder or one file
    python -m eval.release.hash_models merge --out DIR NAME [NAME ...]             # parts -> model_hashes.tsv + model_digests.tsv
    python -m eval.release.hash_models check --out DIR NAME=TABLE [--allow-absent] [--ignore F,..]  # a hashed model against a revision

``hash`` writes ``DIR/parts/<name>.tsv`` (relpath, bytes, sha256; sorted by relpath) and skips a model whose part exists.
A model's digest is the sha256 of its ``relpath<TAB>sha256`` lines (each ended by a newline), sorted by relpath. A single file
has the relpath ``<file name>``. ``.git`` and ``.cache`` folders are not hashed, nor repository metadata and documents
(``REPO_DOC_FILES``: ``.gitattributes``, ``.gitignore``, ``*.md``, ``LICENSE*``, ``LICENCE*``, at any depth): no code reads them,
``download_models`` never fetches them, and no digest or file count covers them (the rule of every part of the submission).

A Hugging Face cache folder (``models--org--name`` with ``refs/main`` and ``snapshots/``) is hashed as the snapshot ``refs/main``
names; a path inside ``snapshots/<40 hex>`` keeps that revision. ``hash`` writes it to ``DIR/parts/<name>.rev`` and ``merge`` lists
it in ``model_revisions.tsv``. ``check`` compares a part with a table of one revision's files (``eval/release/revisions/``:
relpath, bytes, sha256): every hashed file must be in the revision with the same sha256, and every file of the revision but
its docs must be there. ``--allow-absent`` accepts a copy that left out files it does not load (another framework's weights);
``--ignore`` names local files that are not the revision's (a note such as ``REVISION``).
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SKIP_DIRS = {".git", ".cache"}
CHUNK = 16 << 20
REPO_DOC_FILES = [".gitattributes", ".gitignore", "*.md", "LICENSE*", "LICENCE*"]   # never downloaded, hashed or counted


def is_doc(rel: str) -> bool:
    """a repository metadata or document file (``REPO_DOC_FILES``, matched on the file name)"""
    return any(fnmatch.fnmatchcase(rel.rsplit("/", 1)[-1], p) for p in REPO_DOC_FILES)
REV = re.compile(r"[0-9a-f]{40}")


def resolve_model(path: str | Path) -> tuple[Path, str | None]:
    """-> (folder or file to hash, Hugging Face revision or None). A cache root is replaced by the snapshot refs/main names."""
    path = Path(path)
    if (path / "refs" / "main").is_file() and (path / "snapshots").is_dir():
        rev = (path / "refs" / "main").read_text(encoding="utf-8").strip()
        return path / "snapshots" / rev, rev
    parts = path.resolve().parts
    for i, part in enumerate(parts[:-1]):
        if part == "snapshots" and REV.fullmatch(parts[i + 1]):
            return path, parts[i + 1]
    return path, None


def hash_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def list_files(root: str | Path) -> list[tuple[str, Path]]:
    """-> [(relpath with '/', path)] sorted by relpath; a file as root is one entry"""
    root = Path(root)
    if root.is_file():
        return [(root.name, root)]
    if not root.is_dir():
        raise FileNotFoundError(root)
    out = []
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in SKIP_DIRS]
        for fn in fns:
            if is_doc(fn):
                continue
            p = Path(dp) / fn
            if not p.is_file():                               # a link to a file counts (HF snapshots); a dangling one is an error
                raise FileNotFoundError(f"dangling link {p}")
            out.append((p.relative_to(root).as_posix(), p))
    return sorted(out)


def hash_tree(root: str | Path, workers: int = 8) -> list[tuple[str, int, str]]:
    """-> [(relpath, bytes, sha256)] sorted by relpath"""
    files = list_files(root)
    with ThreadPoolExecutor(workers) as ex:
        shas = list(ex.map(lambda rp: hash_file(rp[1]), files))
    return [(rel, p.stat().st_size, sha) for (rel, p), sha in zip(files, shas)]


def digest(rows: list[tuple[str, int, str]]) -> str:
    """sha256 of the sorted ``relpath<TAB>sha256`` lines of one model"""
    h = hashlib.sha256()
    for rel, _n, sha in sorted(rows):
        h.update(f"{rel}\t{sha}\n".encode())
    return h.hexdigest()


def write_part(out: Path, name: str, rows) -> Path:
    p = out / "parts" / f"{name}.tsv"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text("".join(f"{rel}\t{n}\t{sha}\n" for rel, n, sha in rows), encoding="utf-8")
    tmp.replace(p)
    return p


def read_part(path: Path) -> list[tuple[str, int, str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        rel, n, sha = line.split("\t")
        rows.append((rel, int(n), sha))
    return rows


def merge(out: Path, names: list[str]) -> list[tuple[str, int, int, str]]:
    """parts -> ``model_hashes.tsv`` (model, relpath, bytes, sha256), ``model_digests.tsv`` (model, files, bytes, digest) and
    ``model_revisions.tsv`` (model, Hugging Face revision or ``-``)"""
    hashes, digests, revs, res = ["model\trelpath\tbytes\tsha256\n"], ["model\tfiles\tbytes\tdigest\n"], ["model\trevision\n"], []
    for name in names:
        rows = read_part(out / "parts" / f"{name}.tsv")
        size, d = sum(n for _, n, _ in rows), digest(rows)
        hashes += [f"{name}\t{rel}\t{n}\t{sha}\n" for rel, n, sha in rows]
        digests.append(f"{name}\t{len(rows)}\t{size}\t{d}\n")
        rev = out / "parts" / f"{name}.rev"
        revs.append(f"{name}\t{rev.read_text(encoding='utf-8').strip() if rev.exists() else '-'}\n")
        res.append((name, len(rows), size, d))
    (out / "model_hashes.tsv").write_text("".join(hashes), encoding="utf-8")
    (out / "model_digests.tsv").write_text("".join(digests), encoding="utf-8")
    (out / "model_revisions.tsv").write_text("".join(revs), encoding="utf-8")
    return res


def read_table(path: str | Path) -> dict[str, tuple[int, str]]:
    """a revision table (``#`` lines are comments) -> {relpath: (bytes, sha256)}"""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            rel, n, sha = line.split("\t")
            out[rel] = (int(n), sha)
    return out


def check(rows: list[tuple[str, int, str]], table: dict[str, tuple[int, str]], ignore=()) -> dict[str, list[str]]:
    """-> {"match", "differ", "extra", "absent"}: hashed files equal to / different from / not in the revision, and the revision's
    non-doc files not hashed. The model is that revision when differ, extra and absent are all empty. ``ignore``: local files
    left out of the comparison."""
    have = {rel: sha for rel, _n, sha in rows if rel not in set(ignore)}
    res = {"match": [], "differ": [], "extra": [], "absent": []}
    for rel, sha in sorted(have.items()):
        res["extra" if rel not in table else "match" if table[rel][1] == sha else "differ"].append(rel)
    res["absent"] = sorted(r for r in table if r not in have and not is_doc(r))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hash"); h.add_argument("--out", required=True); h.add_argument("--workers", type=int, default=8)
    h.add_argument("models", nargs="+", help="NAME=PATH")
    m = sub.add_parser("merge"); m.add_argument("--out", required=True); m.add_argument("names", nargs="+")
    c = sub.add_parser("check"); c.add_argument("--out", required=True); c.add_argument("spec", help="NAME=TABLE")
    c.add_argument("--allow-absent", action="store_true", help="files of the revision the copy left out are not an error")
    c.add_argument("--ignore", default="", help="comma-separated local files that are not the revision's")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.cmd == "check":
        name, _, table = a.spec.partition("=")
        ignore = [x for x in a.ignore.split(",") if x]
        res = check(read_part(out / "parts" / f"{name}.tsv"), read_table(table), ignore)
        for k in ("differ", "extra", "absent"):
            for rel in res[k]:
                print(f"{'    ' if k == 'absent' and a.allow_absent else '!!!! '}{name}: {k} {rel}", file=sys.stderr)
        ok = not (res["differ"] or res["extra"] or (res["absent"] and not a.allow_absent))
        note = f" ({len(res['absent'])} files of the revision not in the copy)" if res["absent"] and a.allow_absent else ""
        print(f"{name}: {len(res['match'])} files match {table}{note}" + ("" if ok else "; NOT that revision"))
        return 0 if ok else 1
    if a.cmd == "merge":
        for name, n, size, d in merge(out, a.names):
            print(f"{name}\t{n} files\t{size} bytes\t{d}")
        return 0
    failed = 0
    for spec in a.models:
        name, _, path = spec.partition("=")
        if not name or not path:
            print(f"!!!! bad spec {spec!r}, want NAME=PATH", file=sys.stderr); failed += 1; continue
        if (out / "parts" / f"{name}.tsv").exists():
            print(f"{name}: done before, skipped"); continue
        try:
            root, rev = resolve_model(path)
            rows = hash_tree(root, a.workers)
        except OSError as e:
            print(f"!!!! {name}: {e}", file=sys.stderr); failed += 1; continue
        if not rows:
            print(f"!!!! {name}: no files under {path}", file=sys.stderr); failed += 1; continue
        write_part(out, name, rows)
        if rev:
            (out / "parts" / f"{name}.rev").write_text(rev + "\n", encoding="utf-8")
        print(f"{name}: {len(rows)} files, {sum(n for _, n, _ in rows)} bytes, digest {digest(rows)}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
