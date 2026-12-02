"""Download everything the pipeline reads, each at the revision every result was produced with.

  python tools/download.py models                    # the public checkpoints -> $P1_MODELS_DIR (default models/)
  python tools/download.py gemma                     # Gemma-4-31B-it, only needed to RE-LABEL romanization
  python tools/download.py vaani Bhojpuri [Magahi ...]   # the pinned Vaani pool(s) -> $P1_VAANI_DIR (data/vaani)

Vaani, indic-transcribe-core, indic-transcribe-flex and SraVaani-1.0 are gated on Hugging Face: accept their terms with
your account and log in (`hf auth login`) first.
Nothing here needs the trained weights of this repository; those ship in weights/.
"""
import argparse
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from include import config as C            # noqa: E402

# name: (repo, full revision, files to fetch -- None = whole repository)
MODELS = {
    'indic-transcribe-core': ('bodhan-ai/indic-transcribe-core', 'e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537', None),
    'indic-transcribe-flex': ('bodhan-ai/indic-transcribe-flex', 'ecba9bac9013c0340fe814b336897ee51ed80be9', None),
    'sravaani-1.0': ('ARTPARK-IISc/SraVaani-1.0', 'f5dd5358325a5208775b91dad98918e079ea2b27', None),
    'vaani-lid-v0': ('ARTPARK-IISc/Vaani-LID_v0', 'df5a1394996671df3234ee23257d3259a40058fd', None),
    # Vaani-LID builds its Whisper encoder from this config; the Whisper weights themselves are not needed
    'whisper-large-v3-turbo': ('openai/whisper-large-v3-turbo', '41f01f3fe87f28c78e2fbf8b568835947dd65ed9',
                               ['config.json', 'preprocessor_config.json', 'generation_config.json']),
    'byt5-small': ('google/byt5-small', '68377bdc18a2ffec8a0533fef03b1c513a4dd49d',
                   ['config.json', 'generation_config.json', 'pytorch_model.bin', 'special_tokens_map.json',
                    'tokenizer_config.json']),
}
GEMMA = ('google/gemma-4-31B-it', '3548789868c5356dbf307c98e6f609007b82b3eb', None)
VAANI = ('ARTPARK-IISc/Vaani', C.VAANI_REVISION)


# a repository's own metadata and documents: not fetched (no code reads them; freeze.txt does not hash them)
REPO_DOC_FILES = ['.gitattributes', '.gitignore', '*.md', 'LICENSE*', 'LICENCE*']


def fetch(repo, rev, dest, patterns=None, repo_type='model'):
    print(f'{repo}@{rev[:8]} -> {dest}', flush=True)
    snapshot_download(repo_id=repo, revision=rev, local_dir=str(dest), allow_patterns=patterns, repo_type=repo_type,
                      ignore_patterns=REPO_DOC_FILES if repo_type == 'model' else None)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=['models', 'gemma', 'vaani'])
    p.add_argument('languages', nargs='*', help='for vaani: Bhojpuri, Chhattisgarhi, Magahi and/or Maithili')
    a = p.parse_args()
    if a.what == 'models':
        for name, (repo, rev, files) in MODELS.items():
            fetch(repo, rev, C.MODELS_DIR / name, files)
    elif a.what == 'gemma':
        fetch(*GEMMA[:2], C.GEMMA['path'])
    else:
        langs = a.languages or list(C.LANGUAGES)
        unknown = [L for L in langs if L not in C.LANGUAGES]
        if unknown:
            raise SystemExit(f'unknown language(s) {unknown}; choose from {sorted(C.LANGUAGES)}')
        fetch(VAANI[0], VAANI[1], C.VAANI_DIR, [f'audio/{L}/*.parquet' for L in langs], repo_type='dataset')


if __name__ == '__main__':
    main()
