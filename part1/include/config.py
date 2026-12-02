"""Every path, model revision, threshold and per-language setting of the Part 1 pipeline, in one place.

A setting is either a constant here or a command-line argument whose default is the constant here. Locations come
from environment variables, with defaults inside this folder:

  P1_VAANI_DIR    the pinned Vaani snapshot; holds audio/<Language>/*.parquet          (default: data/vaani)
  P1_MODELS_DIR   the public checkpoints, one folder per model (tools/download.py fills it; default: models)
  P1_WORK_DIR     stage outputs, one folder per language                                 (default: work)
  P1_GEMMA_DIR    the Gemma checkpoint used for romanization       (default: <P1_MODELS_DIR>/gemma-4-31b-it)
  P1_AUDIO_DIR    where the manifests' WAVs are written, one sub-folder per language
                                                                (default: manifests/<language>/audio)
"""
import os
from pathlib import Path

# ---------------------------------------------------------------------------------------------- locations
FINAL = Path(__file__).resolve().parents[1]                  # the repository root
_env = lambda name, default: Path(os.environ.get(name) or default)
VAANI_DIR = _env('P1_VAANI_DIR', FINAL / 'data/vaani')
VAANI = VAANI_DIR / 'audio'                                  # ARTPARK-IISc/Vaani, audio/<Language>/*.parquet
VAANI_REVISION = '9e6ed4f94f7060e633cbc500480623ae7521522c'  # pinned by the PS
MODELS_DIR = _env('P1_MODELS_DIR', FINAL / 'models')
RUNS = _env('P1_WORK_DIR', FINAL / 'work')                   # stage outputs, one folder per language
MANIFESTS = FINAL / 'manifests'                              # delivered manifests, one folder per language
RESULTS = FINAL / 'results'
AUDIO_DIR = os.environ.get('P1_AUDIO_DIR')                   # where package/fetch_audio put the WAVs (see audio_dir)

# ---------------------------------------------------------------------------------------------- models
# name: (local folder, Hugging Face repo, pinned revision, licence). tools/download.py fetches these.
HF = {
    'indic-transcribe-core': ('bodhan-ai/indic-transcribe-core', 'e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537',
                              'Indic Open Model License v1.0 (Bodhan AI)'),
    'indic-transcribe-flex': ('bodhan-ai/indic-transcribe-flex', 'ecba9bac9013c0340fe814b336897ee51ed80be9',
                              'Indic Open Model License v1.0 (Bodhan AI)'),
    'sravaani-1.0': ('ARTPARK-IISc/SraVaani-1.0', 'f5dd5358325a5208775b91dad98918e079ea2b27', 'MIT'),
    'vaani-lid-v0': ('ARTPARK-IISc/Vaani-LID_v0', 'df5a1394996671df3234ee23257d3259a40058fd', 'MIT'),
    'whisper-large-v3-turbo': ('openai/whisper-large-v3-turbo', '41f01f3fe87f28c78e2fbf8b568835947dd65ed9', 'MIT (config only)'),
    'byt5-small': ('google/byt5-small', '68377bdc18a2ffec8a0533fef03b1c513a4dd49d', 'Apache-2.0'),
    'gemma-4-31b-it': ('google/gemma-4-31B-it', '3548789868c5356dbf307c98e6f609007b82b3eb', 'Apache-2.0'),
}
MODELS = {name: (MODELS_DIR / name, rev, lic) for name, (_, rev, lic) in HF.items()}
MODELS['whisper-large-v3-turbo-config'] = MODELS['whisper-large-v3-turbo']
BYT5_DIR = FINAL / 'weights'                                 # weights/byt5_<language>/{byt5_best,artifacts}

# ---------------------------------------------------------------------------------------------- audio stage
TARGET_PEAK_DBFS = -3.0       # peak normalisation target
MAX_GAIN = 4.0                # never boost more than 4x (+12 dB)
MIN_PEAK_DBFS = -25.0         # removed if the peak is still below this after the gain
MAX_CLIPPED_FRACTION = 0.01   # removed if more than 1 % of input samples are at full scale (|x| >= 0.999)
SAMPLE_RATE = 16000
ACTIVE_FRAME_S, ACTIVE_HOP_S = 0.025, 0.010   # active-speech frames
ACTIVE_DB = 35.0              # a frame is active if within 35 dB of the loudest frame
MIN_ACTIVE_S = 2.0            # 2 s gate: kept only if active speech > 2 s

# ---------------------------------------------------------------------------------------------- ASR stage
ASR_BEAMS = 10                # beam width = number of scored candidates
ASR_MAX_SECONDS = 30.0        # clips longer than this are not transcribed (none in Vaani Part 1 pools)
ASR_MAX_NEW_TOKENS = 512
ASR_WORKERS_PER_GPU = 8       # calibrated in the 490 h run: 8 processes x 2 threads per A100

# ---------------------------------------------------------------------------------------------- LID stage
LID_HINDI_GROUP = ('Hindi',)    # s1 of the LID study: Hindi alone (beat Hindi+Khariboli+Urdu on held-out speakers)
LID_MAX_HINDI = 0.5           # dropped if P(Hindi) / (P(Hindi) + P(target)) > 0.5
LID_BATCH = 16
LID_WATCH = ['Hindi', 'Bhojpuri', 'Khariboli', 'Magahi', 'Maithili', 'Bajjika', 'Angika', 'Chhattisgarhi', 'Urdu',
             'Sadri', 'Khortha', 'Surgujia', 'Halbi']

# ---------------------------------------------------------------------------------------------- post-ASR stage
BYT5_SEED = 42                # seeded random half of ALL clips gets spelling rules + ByT5
BYT5_FRACTION = 0.5
BYT5_BATCH, BYT5_MAXLEN, BYT5_CHUNK = 4, 768, 64

# ---------------------------------------------------------------------------------------------- romanization stage
# google/gemma-4-31B-it, an open model (so allowed for generated labels), served with vLLM on the job's GPUs.
# P1_VLLM_PYTHON: the Python of an environment with requirements-vllm.txt (default: python on PATH).
GEMMA = {'path': _env('P1_GEMMA_DIR', MODELS_DIR / 'gemma-4-31b-it'),
         'revision': HF['gemma-4-31b-it'][1],
         'vllm_python': os.environ.get('P1_VLLM_PYTHON', 'python')}
ROMANIZATION_LEXICONS = FINAL / 'weights/romanization'      # <language>_lexicon.tsv: the labels, shipped
ROMANIZE_BATCH_PASS1 = 25     # words per request, pass 1 (each with its shortest line)
ROMANIZE_BATCH_PASS2 = 20     # words per request, pass 2 (each with up to 3 example sentences)
ROMANIZE_CLIENTS_PER_GPU = 16 # concurrent label clients per vLLM server, so vLLM batches the requests

# ---------------------------------------------------------------------------------------------- per language
# asr: backend, model, language code. conf: minimum mean log-prob per generated token for ASR-text clips (None =
# not chosen yet: read it off results/<lang>/confidence_curve.png first). byt5: folder under weights/.
LANGUAGES = {
    'Bhojpuri':      {'asr': ('canary', 'indic-transcribe-core', 'bho'), 'lid_target': 'Bhojpuri',
                      'conf': -0.28, 'byt5': 'byt5_bhojpuri'},
    'Maithili':      {'asr': ('canary', 'indic-transcribe-core', 'mai'), 'lid_target': 'Maithili',
                      'conf': -0.215, 'byt5': 'byt5_maithili'},   # drops ~10 % like the others (user, 2026-11-27)
    'Chhattisgarhi': {'asr': ('canary', 'indic-transcribe-flex', 'hne'), 'lid_target': 'Chhattisgarhi',
                      'conf': -0.382, 'byt5': 'byt5_chhattisgarhi'},   # flex scale: drops ~10 % (user, 2026-11-27)
    'Magahi':        {'asr': ('sravaani', 'sravaani-1.0', None), 'lid_target': 'Magahi',
                      'conf': -0.382, 'byt5': 'byt5_magahi'},   # SraVaani scale: drops ~10 % (user, 2026-11-27)
}


def audio_dir(language):
    """The folder that holds a language's audio/clip_<id>.wav files (manifests use the relative path audio/...)."""
    return Path(AUDIO_DIR) / language.lower() if AUDIO_DIR else MANIFESTS / language.lower() / 'audio'


def lang_dir(language):
    if language not in LANGUAGES:
        raise SystemExit(f'unknown language {language!r}; expected one of {sorted(LANGUAGES)}')
    return RUNS / language.lower()
