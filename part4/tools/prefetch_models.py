"""Download, or only check, every pinned public checkpoint that the Part 4 system and its baselines load, so that the
runs can be offline afterwards (HF_HUB_OFFLINE=1). Every repository id, revision and file comes from the scorers' own
code; this tool pins nothing itself.

    python tools/prefetch_models.py --group core            # in the core environment (.venv)
    python tools/prefetch_models.py --group pron            # in the pronunciation environment (pronunciation/.venv)
    python tools/prefetch_models.py --group core --check    # download nothing; exit 1 if anything is missing
    python tools/prefetch_models.py --list                  # what each group holds (no network, no model code)

core  naturalness: facebook/mms-300m (e31_raw); speaker similarity: WeSpeaker CAM++ (ONNX) and SpeechBrain ECAPA
      (campp_ecapa); baselines: UTMOS22 strong (SHA-256 checked against scoring/run_part4_baseline.py) and
      microsoft/wavlm-base-plus-sv
pron  IndicConformer-600m (Hindi, Tamil P6 and the baseline; gated: accept its terms on the Hugging Face Hub and log in
      with `hf auth login` first), MMS-1b-all (only the files the scorer loads: model, configs, Hindi and Tamil
      adapters), CDAC w2v-BERT Tamil (P6), and the IndicConformer tokenizers of the scorer and of the baseline
      (SHA-256 checked); --with_ablation adds the earlier Hindi phoneme model (xnpx, not used by the frozen routing)

Caches: Hugging Face models go to $HF_HOME (default ~/.cache/huggingface), UTMOS22 to $TORCH_HOME/hub/checkpoints
(default ~/.cache/torch), the tokenizers next to the code (pronunciation/.cache/, baselines/.cache/).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MMS_FILES = ["*.json", "model.safetensors", "adapter.tam.safetensors", "adapter.hin.safetensors"]
LIST = {
    "core": ["facebook/mms-300m", "Wespeaker/wespeaker-voxceleb-campplus (voxceleb_CAM++.onnx)",
             "speechbrain/spkrec-ecapa-voxceleb", "UTMOS22 strong (github tarepan/SpeechMOS v1.0.0)",
             "microsoft/wavlm-base-plus-sv"],
    "pron": ["ai4bharat/indic-conformer-600m-multilingual (gated)", "facebook/mms-1b-all (model, configs, hin/tam adapters)",
             "cdactvm/w2v-bert-tamil_new", "IndicConformer tokenizers hi/ta (scorer and baseline)",
             "(--with_ablation) xnpx/wav2vec2-large-xlsr-ipa-phonemes"],
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def hf_items(group: str, with_ablation: bool) -> list[tuple[str, str, str, object]]:
    """(label, repo, revision, files) with files = None (whole snapshot), a list of patterns, or one file name."""
    if group == "core":
        from naturalness.models import ENCODERS
        from speaker_similarity.embedders import EcapaSB
        from speaker_similarity.wavlm_sv import MODEL_ID, REVISION
        from speaker_similarity.wespeaker_onnx import SPECS
        repo, rev = ENCODERS["mms-300m"]
        c_repo, c_rev, c_file = SPECS["wespeaker_campp"]
        return [("naturalness MMS-300m", repo, rev, None),
                ("speaker CAM++", c_repo, c_rev, c_file),
                ("speaker ECAPA", EcapaSB.model_id, EcapaSB.revision, None),
                ("baseline WavLM-SV", MODEL_ID, REVISION, None)]
    from pronunciation.models import IC_ID, IC_REV, MMS_ID, MMS_REV, XNPX_ID, XNPX_REV
    from pronunciation.p6_tamil import CDAC_ID, CDAC_REV
    items = [("pronunciation IndicConformer (gated)", IC_ID, IC_REV, None),
             ("pronunciation MMS-1b-all", MMS_ID, MMS_REV, MMS_FILES),
             ("pronunciation CDAC w2v-BERT Tamil", CDAC_ID, CDAC_REV, None)]
    if with_ablation:
        items.append(("ablation xnpx phonemes", XNPX_ID, XNPX_REV, None))
    return items


def fetch_hf(repo: str, rev: str, files, check: bool) -> str:
    from huggingface_hub import hf_hub_download, snapshot_download
    if isinstance(files, str):
        return hf_hub_download(repo, files, revision=rev, local_files_only=check)
    return snapshot_download(repo, revision=rev, allow_patterns=files, local_files_only=check,
                             ignore_patterns=[".gitattributes", ".gitignore", "*.md", "LICENSE*", "LICENCE*"])  # repo docs


def utmos(check: bool) -> str:
    from scoring.run_part4_baseline import UTMOS22_SHA256, UTMOS22_URL, utmos_checkpoint
    path = utmos_checkpoint()
    if not path.exists():
        if check:
            raise FileNotFoundError(path)
        import torch
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(UTMOS22_URL, str(path), progress=False)
    got = sha256(path)
    if got != UTMOS22_SHA256:
        raise ValueError(f"{path.name} has SHA-256 {got}, expected {UTMOS22_SHA256}")
    return str(path)


def tokenizers(check: bool) -> str:
    from baselines import pron_indicconformer_gop as base
    from pronunciation import models as pm
    done = []
    for lang in ("hi", "ta"):
        for want, path_of, cache in ((pm.IC_TOK_SHA[lang], pm.ic_tokenizer_path, ROOT / "pronunciation" / ".cache" / "tok"),
                                     (base.TOK_SHA[lang], base.tokenizer_path, base.CACHE)):
            p = cache / f"{lang}.model"
            if check:
                if not p.exists() or sha256(p) != want:
                    raise FileNotFoundError(f"{p} missing or wrong SHA-256")
            else:
                p = Path(path_of(lang))                       # downloads once from the pinned commit, checks SHA-256
            done.append(p.name)
    return f"{len(done)} files"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", choices=["core", "pron"])
    ap.add_argument("--check", action="store_true", help="download nothing; report what is missing (exit 1 if anything is)")
    ap.add_argument("--with_ablation", action="store_true", help="pron: also the earlier Hindi phoneme model")
    ap.add_argument("--list", action="store_true", help="print what each group holds and exit")
    a = ap.parse_args(argv)
    if a.list:
        for g, names in LIST.items():
            print(f"{g}:")
            for n in names:
                print(f"  {n}")
        return 0
    if not a.group:
        ap.error("--group is required (or --list)")
    jobs = [(label, (lambda r=repo, v=rev, f=files: fetch_hf(r, v, f, a.check)), f"{repo} @ {rev[:8]}")
            for label, repo, rev, files in hf_items(a.group, a.with_ablation)]
    if a.group == "core":
        jobs.append(("baseline UTMOS22", lambda: utmos(a.check), "tarepan/SpeechMOS v1.0.0"))
    else:
        jobs.append(("tokenizers", lambda: tokenizers(a.check), "AI4Bharat/IndicVoices tokenizers"))
    bad = 0
    for label, job, what in jobs:
        try:
            job()
            print(f"ok       {label:38s} {what}", flush=True)
        except Exception as err:                                  # report every item, then fail once
            bad += 1
            print(f"{'MISSING' if a.check else 'FAILED'}  {label:38s} {what}  ({type(err).__name__}: {str(err)[:120]})",
                  flush=True)
    print(f"{len(jobs) - bad} of {len(jobs)} {'present' if a.check else 'ready'} ({a.group})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
