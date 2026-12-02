"""Download every public checkpoint the Part 2 system reads, each at its pinned revision, into P2_MODELS_DIR, plus
the public Seed-VC and UTMOSv2 code at their pinned commits and (optionally) the DeepFilterNet 3 weights.

  python tools/download_models.py models [NAME ...]   # include.config.HF -> $P2_MODELS_DIR/<name> (all, or the names)
  python tools/download_models.py seedvc-code         # git clone + checkout SEEDVC_CODE_COMMIT -> $P2_SEEDVC_CODE
  python tools/download_models.py utmos-code          # git clone + checkout UTMOS_CODE_COMMIT -> $P2_UTMOS_CODE
  <dfn python> tools/download_models.py deepfilternet # DeepFilterNet3 into deepfilternet's cache (or
                                                      # $P2_DF_MODEL_DIR), then checks the checkpoint's SHA-256
Inference needs: omnivoice, whisper-large-v3, indic-transcribe-flex (enrollment transcripts, hi/ta), spkrec-ecapa-voxceleb,
seed-vc, campplus, bigvgan-v2-22khz-80band-256x, whisper-small (+ seedvc-code, deepfilternet). Evaluation adds
wavlm-base-plus-sv, indic-transcribe-core,
utmosv2, wav2vec2-base (+ utmos-code); training adds openvoice-v2-converter. The indic-transcribe repositories are
gated: accept their licence on Hugging Face and log in (`hf auth login`) first.
Silero VAD 5.1.2 ships its model inside the pip package (requirements.txt); nothing to download.
The trained weights and the donor bank are in the large-files folder (P2_LARGE_DIR), not fetched here.
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from include import config as C  # noqa: E402


def models(names=None):
    from huggingface_hub import snapshot_download
    unknown = sorted(set(names or []) - set(C.HF))
    if unknown:
        raise SystemExit(f'unknown model(s) {unknown}; choose from {sorted(C.HF)}')
    for name, (repo, rev, files, _lic) in C.HF.items():
        if names and name not in names:
            continue
        print(f'{repo}@{rev[:8]} -> {C.MODEL[name]}', flush=True)
        snapshot_download(repo_id=repo, revision=rev, local_dir=str(C.MODEL[name]), allow_patterns=files,
                          ignore_patterns=C.REPO_DOC_FILES)


def git_code(repo, commit, dst):
    """Clone repo into dst (if absent) and check out the pinned commit."""
    dst = Path(dst)
    if not dst.exists():
        subprocess.run(['git', 'clone', repo, str(dst)], check=True)
    subprocess.run(['git', '-C', str(dst), 'checkout', commit], check=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def deepfilternet():
    from df.enhance import maybe_download_model
    d = Path(maybe_download_model(C.DF_MODEL_NAME))
    if C.DF_MODEL_DIR:
        shutil.copytree(d, C.DF_MODEL_DIR, dirs_exist_ok=True)
        d = Path(C.DF_MODEL_DIR)
    for rel, want in C.DF_CHECKPOINT_SHA256.items():
        got = sha256(d / rel)
        print(f"{rel}: {'OK' if got == want else 'MISMATCH ' + got}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', choices=['models', 'seedvc-code', 'utmos-code', 'deepfilternet'])
    ap.add_argument('names', nargs='*', help='models: only these folders of include.config.HF (default: all)')
    a = ap.parse_args()
    if a.what == 'models':
        models(a.names)
    elif a.what == 'seedvc-code':
        git_code(C.SEEDVC_CODE_REPO, C.SEEDVC_CODE_COMMIT, C.SEEDVC_CODE)
    elif a.what == 'utmos-code':
        git_code(C.UTMOS_CODE_REPO, C.UTMOS_CODE_COMMIT, C.UTMOS_CODE)
    else:
        deepfilternet()
