#!/usr/bin/env python3
"""Write or check pronunciation/freeze.txt: what exactly the frozen Part 4 pronunciation scorer runs.

  python -m pronunciation.freeze            # write freeze.txt (after the models are downloaded once)
  python -m pronunciation.freeze --check    # verify the local checkpoints against freeze.txt

freeze.txt lists, for the frozen system and for the declared baselines:
  - every checkpoint file of every model at its pinned revision, with its SHA-256 (from the local Hugging Face cache)
  - the IndicConformer SentencePiece tokenizers (pinned commit, SHA-256)
  - where the code is: the commit named at the top of the team freeze.txt (part4/ of the team repository is exported
    from the Part 4 development repository), and the development commit that last changed the pronunciation code
    (this folder without freeze.txt, freeze.py and the *.md docs)
  - the Python / library versions, the exact commands, the fixed settings
Nothing is trained and nothing is random at inference (torch.manual_seed(0), deterministic algorithms, no sampling).
"""
import argparse
import fnmatch
import hashlib
import platform
import subprocess
import sys
from pathlib import Path

from .models import (IC_ID, IC_REV, IC_TOK_COMMIT, IC_TOK_SHA, MMS_ID, MMS_REV, EXPLAIN_GOP,
                     EXPLAIN_TOP, TAIL_FRACTION, TAIL_MIN, ic_tokenizer_path)
from .p6_tamil import CDAC_ID, CDAC_REV, IC_REVS

HERE = Path(__file__).resolve().parent
OUT = HERE / "freeze.txt"
P6_CHOICE = HERE / "p6_tamil_choice.json"   # the frozen P6 constants (models, scales, shifts, worst fraction)
RANKER = HERE / "ranker_model.json"         # the Hindi clip-score constants (feature weights, standardisation stats)
MODELS = [  # (role, repo id, revision, files used); no colon in a role (freeze --check splits on ": ")
    ("FROZEN  Hindi ear (option C), Tamil P6 ear 3 (CTC head) and the declared baseline", IC_ID, IC_REV,
     "assets/{preprocessor.ts,encoder.onnx,ctc_decoder.onnx,language_masks.json,vocab.json}"),
    ("FROZEN  Tamil P6 ear 1 and Tamil predicted_word (mms_tam)", MMS_ID, MMS_REV,
     "config, model.safetensors, adapter.tam.safetensors, processor files"),
    ("FROZEN  Tamil P6 ear 2 (cdac_ta)", CDAC_ID, CDAC_REV, "all files"),
]
assert IC_REV in IC_REVS, "P6 must accept the IndicConformer revision this freeze pins"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def snapshot(repo, rev):
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo, revision=rev, local_files_only=True))


# a repository's own metadata and documents: not hashed (no code reads them; tools/prefetch_models.py does not fetch them)
REPO_DOC_FILES = (".gitattributes", ".gitignore", "*.md", "LICENSE*", "LICENCE*")


def is_doc(name):
    return any(fnmatch.fnmatch(name, g) for g in REPO_DOC_FILES)


def model_lines():
    out = []
    for role, repo, rev, used in MODELS:
        try:
            snap = snapshot(repo, rev)
        except Exception as err:                      # not downloaded on this machine
            out.append(f"{role}: {repo} @ {rev}  NOT IN LOCAL CACHE ({type(err).__name__})")
            continue
        out.append(f"{role}: {repo} @ {rev}  ({used})")
        for f in sorted(p for p in snap.rglob("*") if p.is_file() and not is_doc(p.name)):
            if repo == MMS_ID and f.name.startswith("adapter.") and f.name not in ("adapter.tam.safetensors", "adapter.hin.safetensors"):
                continue
            out.append(f"  {sha256(f)}  {f.stat().st_size:>12}  {f.relative_to(snap)}")
    return out


def tokenizer_lines():
    out = [f"FROZEN  Hindi ear tokenizers: AI4Bharat/IndicVoices @ {IC_TOK_COMMIT}, artifacts/tokenizers/<lang>_256"]
    for lang, want in IC_TOK_SHA.items():
        got = sha256(ic_tokenizer_path(lang))          # downloads once if missing; raises on a wrong hash
        out.append(f"  {got}  {lang}.model  {'OK' if got == want else 'MISMATCH'}")
    return out


# the pronunciation code: this folder minus this record, its generator (this file) and the docs
CODE_PATHS = [".", ":(exclude)freeze.txt", ":(exclude)freeze.py", ":(exclude)*.md"]


def code_line():
    """The "code:" line. Judges see only the team repository, whose freeze.txt names the frozen commit; this record adds
    the commit of the Part 4 development repository that last changed the pronunciation code (run this in that
    repository). freeze --check reads only the hashes, not this line."""
    def git(*a):
        r = subprocess.run(["git", "-C", str(HERE), *a, "--", *CODE_PATHS], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else ""
    commit = git("log", "-1", "--format=%H") or "unknown (no git repository found)"
    dirty = git("status", "--porcelain")
    return ("code: the commit named at the top of the team freeze.txt (part4/ is exported from the Part 4 development "
            f"repository; pronunciation code unchanged since development commit {commit})"
            + (" (+ uncommitted changes to the pronunciation code at freeze time)" if dirty else ""))


def write():
    import numpy, onnxruntime, pandas, scipy, sentencepiece, soundfile, torch, transformers  # noqa: E401
    lines = [
        "# Part 4 pronunciation scorer: freeze record (written by `python -m pronunciation.freeze`)",
        code_line(),
        "system (final, branch part4/finalhybrid; per-language routing):",
        "  Hindi (option C engine): IndicConformer-600m CTC, BPE pieces; score (--aggregate ranker_rescaled, the default) =",
        "    rescaled z-scored mean GOP with worst-sound, transcript-mismatch and noise-floor penalties (pronunciation/ranker.py;",
        "    constants in ranker_model.json); --aggregate worst1 = the 2026-11-28 score (sigmoid(GOP) of the single worst sound)",
        "  Tamil (P6, default --tamil_method p6): MMS-1b-all letters (tam adapter) + CDAC w2v-BERT Tamil letters + IndicConformer",
        "    CTC head (word pieces); each model's GOP scaled, averaged per edit, shifted per contrast type; clip score =",
        "    exp(mean log q of the worst 3% of positions) (pronunciation/p6_tamil.py; constants in p6_tamil_choice.json)",
        "  Tamil, --tamil_method optionc: MMS-1b-all letters, scored like Hindi (the 2026-11-28 Tamil system: --aggregate worst1)",
        "  GOP_i = log P(text) - max log P(text with one PS-contrast edit at i)",
        "  predicted_word = target_word or contrast by the higher CTC log-likelihood (Tamil: the mms_tam model);",
        "    'unclear' only when the audio of a minimal-pair row is non-speech, silent or under 0.1 s (else tau = 0)",
        "  neutral fallback = 0.5",
        f"  explanations: GOP < {EXPLAIN_GOP}, top {EXPLAIN_TOP};  ablation worst10 = lowest {TAIL_FRACTION:.0%}, at least {TAIL_MIN}",
        f"  P6 IndicConformer: this freeze pins {IC_REV}; P6 also accepts {[r for r in IC_REVS if r != IC_REV][0]}, whose",
        "    files are byte-identical to it for every file present in that snapshot (checked 2026-12-01)",
        f"  P6 constants: {P6_CHOICE.name} sha256 {sha256(P6_CHOICE)}",
        f"  Hindi score constants: {RANKER.name} sha256 {sha256(RANKER)}",
        "commands:",
        "  python -m pronunciation.score --input_manifest inputs/manifest.csv --output_scores scores.csv [--details d.csv]"
        " [--explanations e.csv] [--tamil_method p6|optionc]",
        "  python -m baselines.pron_indicconformer_gop --input_manifest inputs/manifest.csv --output_scores ic_baseline.csv",
        "  python -m baselines.pron_mms_roundtrip --input_manifest inputs/manifest.csv --output_scores mms_baseline.csv",
        "  all of Part 4 (system and baselines): python -m scoring.make_part4_outputs (README section 3.5)",
        "determinism: torch.manual_seed(0); torch.use_deterministic_algorithms(True); CPU; no sampling, no training",
        "  (Tamil P6 scores can differ by about 1e-6 between runs; scoring/validation/README.md)",
        f"python {sys.version.split()[0]}; torch {torch.__version__}; transformers {transformers.__version__}; "
        f"onnxruntime {onnxruntime.__version__}; sentencepiece {sentencepiece.__version__}; numpy {numpy.__version__}; "
        f"pandas {pandas.__version__}; scipy {scipy.__version__}; soundfile {soundfile.__version__}",
        f"platform {platform.platform()}",
        "",
        "checkpoints (SHA-256, bytes, path inside the Hugging Face snapshot):",
        *model_lines(),
        *tokenizer_lines(),
    ]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


def check():
    bad, n, snap, tok, ablation, absent = 0, 0, None, False, False, 0
    for line in OUT.read_text(encoding="utf-8").splitlines():
        if line.startswith(("FROZEN", "ABLATION")) and "tokenizers" in line:
            snap, tok = None, True
        elif tok and line.startswith("  ") and len(line.split()) >= 2 and len(line.split()[0]) == 64:
            want, name = line.split()[:2]
            got = sha256(ic_tokenizer_path(name.split(".")[0]))
            n += 1
            if got != want:
                bad += 1
                print(f"MISMATCH tokenizer {name}")
        elif line.startswith(("FROZEN", "ABLATION")) and " @ " in line:
            tok, ablation = False, line.startswith("ABLATION")
            repo, rev = line.split(": ", 1)[1].split()[0], line.split(" @ ")[1].split()[0]
            try:
                snap = snapshot(repo, rev)
            except Exception:
                snap = None
                print(f"not downloaded: {repo}@{rev}")
        elif line.startswith("  ") and snap is not None and len(line.split()) == 3 and len(line.split()[0]) == 64:
            want, _, rel = line.split()
            if not (snap / rel).is_file():                  # a frozen file missing fails; an ablation file is only noted
                absent += 1
                bad += 0 if ablation else 1
                print(f"{'not downloaded (ABLATION)' if ablation else 'MISSING'} {rel}")
                continue
            got = sha256(snap / rel)
            n += 1
            if got != want:
                bad += 1
                print(f"MISMATCH {rel}")
    print(f"checked {n} checkpoint files: {'all match' if not bad else f'{bad} mismatches or missing'}"
          + (f"; {absent} files not present" if absent else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    check() if ap.parse_args().check else write()
