"""Download the public models Part 3's generation job reads, at the pinned revisions, and check every file's SHA-256.

    python -m eval.release.download_models [--dest DIR] [--with-baseline] [--with-measures] [--check] [--env-out FILE]

Each model goes to ``DIR/<folder>`` (default ``models/``, git-ignored). The folder names are the jobs' defaults under ``$M``, so the
``cluster.env`` lines printed at the end (``M``, ``MURIL_DIR``, ``XLIT_MODEL_DIR``) point ``eval/jobs/generate.sh`` at them:

    folder               source @ revision                                     used for
    muril-base-cased     google/muril-base-cased @ afd9f36c                     the spelling rerank's MLM (MURIL_DIR)
    indicxlit            IndicXlit v1.0 release zip (GitHub), unzipped          transliteration (XLIT_MODEL_DIR)
    gemma-4-e4b-it       google/gemma-4-E4B-it @ 3555bddc                       the fallback reader (FB_LLM = $M/gemma-4-e4b-it)
    sarvam-m             sarvamai/sarvam-m @ 01534a53 (~47 GB)                  the Appendix C baseline (--with-baseline)
    whisper-large-v3     openai/whisper-large-v3 @ 06f233fe                     the PS CER measure (--with-measures)
    wavlm-base-plus-sv   microsoft/wavlm-base-plus-sv @ feb593a6                the PS speaker similarity (--with-measures)

Gemma is gated on the Hugging Face Hub: accept its licence there and run ``hf auth login`` first (``HF_TOKEN`` also works). The trained
weights (the tagger C8L, L12, the tagger's MuRIL-large config) are not here: the team code.zip's ``fetch_large_files.py`` restores
them into ``weights/``. Part 2's models (the voice) come from Part 2's own download.

Every file recorded for the model in ``eval/release/hashes/model_hashes.tsv`` must be present with that SHA-256 (``REVISION`` notes
and the IndicXlit folder's pip tarball, which the code never reads, are not files of the download). Repository metadata and
documents (``hash_models.REPO_DOC_FILES``: ``.gitattributes``, ``*.md``, ``LICENSE*`` ...) are never fetched: no code reads them. A finished file is never fetched
again, so a rerun only completes what is missing. ``--check`` downloads nothing. Exit 1 on any missing or differing file.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

from eval.release.hash_models import REPO_DOC_FILES

ROOT = Path(__file__).resolve().parents[2]
HASHES = ROOT / "eval" / "release" / "hashes" / "model_hashes.tsv"
XLIT_ZIP = "https://github.com/AI4Bharat/IndicXlit/releases/download/v1.0/indicxlit-en-indic-v1.0.zip"
NOT_DOWNLOADED = {"REVISION", "ai4bharat-transliteration-1.1.3.tar.gz"}

# name in model_hashes.tsv -> (Hugging Face repo, revision) ; None: the IndicXlit release zip
MODELS = {
    "muril-base-cased": ("google/muril-base-cased", "afd9f36c7923d54e97903922ff1b260d091d202f"),
    "indicxlit": None,
    "gemma-4-e4b-it": ("google/gemma-4-E4B-it", "3555bddc93a623db8887dd2e52123facc45ade77"),
    "sarvam-m": ("sarvamai/sarvam-m", "01534a53c46f2788e392dbb3d994e0fa8f04d3fd"),
    "whisper-large-v3": ("openai/whisper-large-v3", "06f233fe06e710322aca913c1bc4249a0d71fce1"),
    "wavlm-base-plus-sv": ("microsoft/wavlm-base-plus-sv", "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"),
}
CORE = ["muril-base-cased", "indicxlit", "gemma-4-e4b-it"]
BASELINE = ["sarvam-m"]
MEASURES = ["whisper-large-v3", "wavlm-base-plus-sv"]


def recorded(name: str, table: Path = HASHES) -> dict[str, tuple[int, str]]:
    """{relpath: (bytes, sha256)} of one model, the files a download must give"""
    with open(table, encoding="utf-8", newline="") as f:
        return {r["relpath"]: (int(r["bytes"]), r["sha256"]) for r in csv.DictReader(f, delimiter="\t")
                if r["model"] == name and r["relpath"] not in NOT_DOWNLOADED}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def check(name: str, folder: Path) -> list[str]:
    """the problems of one model folder: missing or differing files ([] = complete and verified)"""
    bad = []
    for rel, (size, want) in sorted(recorded(name).items()):
        p = folder / rel
        if not p.is_file():
            bad.append(f"{name}: missing {rel}")
        elif p.stat().st_size != size or sha256(p) != want:
            bad.append(f"{name}: {rel} differs from its recorded SHA-256")
    return bad


def _hf(name: str, folder: Path) -> None:
    from huggingface_hub import snapshot_download
    repo, rev = MODELS[name]
    files = sorted(recorded(name))
    missing = [rel for rel in files if not (folder / rel).is_file()]
    if missing:
        snapshot_download(repo_id=repo, revision=rev, local_dir=str(folder), allow_patterns=missing, ignore_patterns=REPO_DOC_FILES)


def _xlit(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    z = folder / "indicxlit-en-indic-v1.0.zip"
    if not z.is_file():
        tmp = z.with_suffix(".part")
        urllib.request.urlretrieve(XLIT_ZIP, tmp)
        tmp.replace(z)
    want = recorded("indicxlit")
    if any(not (folder / rel).is_file() for rel in want if rel != z.name):
        with zipfile.ZipFile(z) as zf:
            for m in zf.infolist():
                rel = m.filename.split("/", 1)[1] if m.filename.count("/") and m.filename.split("/", 1)[0] not in ("corpus-bin", "transformer") else m.filename
                if rel in want and not (folder / rel).is_file():
                    (folder / rel).parent.mkdir(parents=True, exist_ok=True)
                    (folder / rel).write_bytes(zf.read(m))


BEGIN, END = "# >>> part3 models (eval.release.download_models) >>>", "# <<< part3 models <<<"


def env_lines(dest: Path, names: list[str]) -> list[str]:
    """the cluster.env lines that point the jobs at DEST (the jobs read FB_LLM / SARVAM / WHISPER_V3 / WAVLM_SV as $M/<folder>
    when unset; they are written out anyway)"""
    d = dest.resolve()
    out = [f"M={d}", f"MURIL_DIR={d / 'muril-base-cased'}", f"XLIT_MODEL_DIR={d / 'indicxlit'}", f"FB_LLM={d / 'gemma-4-e4b-it'}"]
    if "sarvam-m" in names:
        out.append(f"SARVAM={d / 'sarvam-m'}")
    if "whisper-large-v3" in names:
        out += [f"WHISPER_V3={d / 'whisper-large-v3'}", f"WAVLM_SV={d / 'wavlm-base-plus-sv'}"]
    return out


def write_env(path: Path, lines: list[str]) -> None:
    """put ``lines`` in ``path`` between this script's markers: an earlier block of ours is replaced, the rest of the file kept"""
    old = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    if BEGIN in old and END in old:
        i, j = old.index(BEGIN), old.index(END)
        old = old[:i] + old[j + 1:]
    while old and not old[-1].strip():
        old.pop()
    path.write_text("\n".join(old + ([""] if old else []) + [BEGIN, *lines, END]) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dest", type=Path, default=ROOT / "models", help="the models folder (default part3/models/)")
    ap.add_argument("--with-baseline", action="store_true", help="also Sarvam-M, the Appendix C baseline (~47 GB)")
    ap.add_argument("--with-measures", action="store_true", help="also whisper-large-v3 and wavlm-base-plus-sv (the PS measures)")
    ap.add_argument("--check", action="store_true", help="verify only, download nothing")
    ap.add_argument("--env-out", type=Path, help="write the model lines into this cluster.env (between markers; a rerun replaces them)")
    a = ap.parse_args(argv)
    names = CORE + (BASELINE if a.with_baseline else []) + (MEASURES if a.with_measures else [])
    problems = []
    for name in names:
        folder = a.dest / name
        if not a.check and check(name, folder):
            print(f"downloading {name} -> {folder}", flush=True)
            try:
                _xlit(folder) if MODELS[name] is None else _hf(name, folder)
            except Exception as e:  # noqa: BLE001 - reported with the model's name; the other models still run
                hint = " (gated: accept the licence on the Hub and run `hf auth login`)" if name.startswith("gemma") else ""
                problems.append(f"{name}: download failed: {type(e).__name__}: {e}{hint}")
                continue
        bad = check(name, folder)
        problems += bad
        print(f"{'ok      ' if not bad else 'PROBLEM '} {name} ({len(recorded(name))} files)", flush=True)
    for p in problems:
        print(p, file=sys.stderr)
    lines = env_lines(a.dest, names)
    if a.env_out:
        write_env(a.env_out, lines)
        print(f"wrote the model lines into {a.env_out}")
    print("cluster.env lines:\n" + "\n".join(lines))
    print(f"{len(names) - len({p.split(':', 1)[0] for p in problems})} of {len(names)} models present and verified")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
