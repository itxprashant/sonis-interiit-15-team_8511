"""Locations, the system switch and every constant of the Part 2 TRAINING pipeline (values = the ones the shipped
weights were trained with). Locations come from include/config.py (P2_MODELS_DIR, P2_DATA_DIR, P2_WORK_DIR,
P2_SEEDVC_CODE, P2_LARGE_DIR); two more inputs have their own variables:

  P2_PART1_MANIFESTS  folder with the Part 1 Bhojpuri manifests pipeline_manifest_full.csv and
                      baseline_pipeline_manifest.csv              (default: <P2_DATA_DIR>/part1_manifests/bhojpuri)
  P2_HELDOUT_DIR      held-out evaluation material never trained on: texts.txt (one sentence per line) and
                      speakers.txt (one speaker id per line)      (default: src/training/heldout, the lists the shipped
                      weights were trained with: 66 texts of the evaluation items and enrollments, never trained on, and
                      36 evaluation speakers, kept out of the round-3 targets)

Work layout (all under <P2_WORK_DIR>/training):
  shared/                 hi / ta / en data used by both systems: census/, manifests/, alt_text/, wav/ (decoded clips),
                          tokens/target/, codebook/ (hi/ta/en donor candidates, trials, embeddings), bank_scores/,
                          vaani_bho_index.parquet
  final/                  the final system: census/bho.parquet, manifests/, bank/, prompts/, conv/, tokens/, pairs/,
                          long/ (round-3 long targets), clean/ (round-4 cleaning), runs/ (checkpoints)
  voice_gain_baseline/    the same layout, Bhojpuri from the Part 1 BASELINE manifest

The ONE switch between the two systems is --system final|voice_gain_baseline: it picks the Part 1 manifest
(pipeline_manifest_full.csv vs baseline_pipeline_manifest.csv) and the system's data root; nothing else changes.
"""
import os
from pathlib import Path

from include import config as C

REPO = C.FINAL
MODELS_DIR, DATA_DIR, WORK_DIR, LARGE_DIR = C.MODELS_DIR, C.DATA_DIR, C.WORK_DIR, C.LARGE_DIR
SEEDVC_CODE = C.SEEDVC_CODE
TRAINING = WORK_DIR / 'training'
SHARED = TRAINING / 'shared'
CONFIGS = Path(__file__).resolve().parent / 'configs'
PART1_MANIFESTS = Path(os.environ.get('P2_PART1_MANIFESTS') or DATA_DIR / 'part1_manifests' / 'bhojpuri')
HELDOUT_DIR = Path(os.environ.get('P2_HELDOUT_DIR') or Path(__file__).resolve().parent / 'heldout')
GOP_RECOGNIZER = LARGE_DIR / 'weights' / 'gop_recognizer'     # model.pt + vocab.json (frozen, shipped in P2_LARGE_DIR)

SYSTEMS = ('final', 'voice_gain_baseline')
PART1_SOURCE = {'final': 'pipeline_manifest_full.csv', 'voice_gain_baseline': 'baseline_pipeline_manifest.csv'}


def system_root(system):
    if system not in SYSTEMS:
        raise SystemExit(f'unknown system {system!r}; expected one of {SYSTEMS}')
    return TRAINING / system


def add_system_argument(parser):
    parser.add_argument('--system', choices=SYSTEMS, default=os.environ.get('P2_SYSTEM') or 'final',
                        help='final (Part 1 pipeline manifest) | voice_gain_baseline (Part 1 baseline manifest)')
    return parser


# ---------------------------------------------------------------------------------------------- public models
MODEL = {name: MODELS_DIR / name for name in (
    'omnivoice', 'whisper-large-v3', 'whisper-small', 'spkrec-ecapa-voxceleb', 'indic-transcribe-flex', 'seed-vc',
    'campplus', 'bigvgan-v2-22khz-80band-256x', 'openvoice-v2-converter', 'utmosv2', 'wav2vec2-base')}
AUDIO_TOKENIZER = MODEL['omnivoice'] / 'audio_tokenizer'
SEEDVC_PRETRAINED = MODEL['seed-vc'] / 'DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth'
SEEDVC_SE_DB = MODEL['seed-vc'] / 'se_db.pt'                  # Seed-VC repo file (OpenVoice speaker-embedding bank)
OPENVOICE = MODEL['openvoice-v2-converter'] / 'converter'
CAMPPLUS = MODEL['campplus'] / 'campplus_cn_common.bin'
UTMOS_CKPT = MODEL['utmosv2'] / 'fold0_s42_best_model.pth'
UTMOS_CODE = Path(os.environ.get('P2_UTMOS_CODE') or REPO / 'third_party' / 'UTMOSv2')

# ---------------------------------------------------------------------------------------------- audio
SR = C.SR                      # 24 kHz: OmniVoice, decoded clips, prompts
GAP_S = C.GAP_S                # 0.3 s between prompt parts / bank clips

# ---------------------------------------------------------------------------------------------- 1. census + selection
SELECT_SEED = 0
DEV_SPEAKERS, DEV_PER_SPEAKER = 50, 6
CAP_OMNI, CAP_OMNI_EN, CAP_VC = 150, 400, 100      # clips per speaker
OMNI_DUR, VC_DUR = (2.0, 15.0), (1.5, 15.0)        # seconds
TEMPERATURE = 0.5                                  # per-language hours share ~ hours ** 0.5
MAX_HOURS_OMNI, MAX_HOURS_VC = 800.0, 1200.0
LIBRI_SHARE = 0.05                                 # LibriTTS-R share of the Seed-VC hours (Seed-VC only)
BAD_QUALITY = {'bad', 'poor', 'reject', 'rejected', 'unusable'}
IVR_MIN_SNR, IVR_MIN_C50, IVR_MAX_CER = 25.0, 25.0, 0.1
EVAL_SPEAKER_TAGS = ('gujarati', 'bengali', 'hindi', 'tamil')   # IndicTTS-English artists held out (eval voices)
RETRANSCRIBE_DATASETS, RETRANSCRIBE_MAX_CER = ('vaani',), 0.15
CENSUS_WORKERS = 15

# ---------------------------------------------------------------------------------------------- 2. Bhojpuri
VAANI_BHO = Path('vaani') / 'audio' / 'Bhojpuri'   # relative to P2_DATA_DIR (pinned Vaani revision)
BHO_SEED = 0
BHO_VERIFY = 200                                    # rows re-hashed from the parquet (0 = all)

# ---------------------------------------------------------------------------------------------- 3. donor bank
CB_LANGS = ('hi', 'ta', 'en')
CB_NATIVE = {'hi': {'uttarpradesh', 'madhyapradesh', 'bihar', 'rajasthan', 'delhi', 'nctofdelhi', 'haryana',
                    'uttarakhand', 'jharkhand', 'chhattisgarh', 'himachalpradesh', 'chandigarh'},
             'ta': {'tamilnadu', 'puducherry', 'pondicherry'}}
CB_REGION_SETS = {'indicvoices': 'speaker_id', 'indicvoices_r': 'speaker_id', 'vaani': 'speakerID'}
CB_EN_SETS = {'svarah', 'indictts_english'}
CLIP_MIN, CLIP_MAX = 3.0, 10.0                     # clips of a native part
NATIVE_MAX, NATIVE_MIN, ALT_MIN = 10.0, 6.0, 4.0   # native part <= 10 s, kept if >= 6 s; trial segment >= 4 s
CB_BANK_MAX = 5000                                 # candidates per language (seeded hash order "42|bank|<speaker>")
CB_TRIAL_SPK, CB_NONTARGET_PER, CB_EER_SEED = 300, 20, 42
BANK_PER_GENDER = 500                              # k-means medoids per language x gender
BANK_UTMOS_FLOOR = 0.30                            # the worst 30 % by UTMOSv2 (predicted MOS) dropped first
BANK_KMEANS_SEED, BANK_KMEANS_N_INIT = 0, 4
# same-person guard: (threshold language, kind); Bhojpuri has no trial set and uses Hindi's FAR 0.1 % threshold
BANK_GUARD = {'hi': ('hi', 'far0.1'), 'ta': ('ta', 'far0.1'), 'en': ('en', 'eer'), 'bho': ('hi', 'far0.1')}

# ---------------------------------------------------------------------------------------------- 4. prompts + pairs
PROMPT_SEED, PROMPT_TOPK, CONVERT_PARTS = 0, 5, 40
REF_MAX_S = 25                                     # conversion reference = real_0 + 0.3 s + real_1, <= 25 s
PAIRS_SEED, NUM_SHARDS, FRAME_RATE = 0, 16, 25.0
LAYOUT_PROBS = {'nat': 0.40, 'xl': 0.25, 'real': 0.20, 'plain': 0.15}
LAYOUT_FALLBACK = {'xl': ['xl', 'nat', 'real'], 'nat': ['nat', 'real'], 'real': ['real']}
REPEAT = {'en': 4}                                 # round-2 pairs (a_nn): English x4
P_ALT = 0.5                                        # second-script transcript drawn with p = 0.5

# ---------------------------------------------------------------------------------------------- 5. long targets
LONG_SEED, LONG_GAP = 0, 0.35
NAT_LONG, CAT_LONG = (15.0, 30.0), (18.0, 40.0)
CAP_NAT_LONG, CAP_CAT_LONG = 30, 20

# ---------------------------------------------------------------------------------------------- 6. round-4 cleaning
CLEAN_SHARDS, CLEAN_PROMPT_SHARDS, CLEAN_GROUPS = 240, 40, 16
CER_MAX = 0.3                                      # hi / ta / en clips with CER > 0.3 on the processed audio dropped
ASR_MAX_NEW_TOKENS, ASR_MAX_SECONDS, ASR_THREADS = 512, 30.0, 2
WHISPER_MAX_NEW_TOKENS = 220

# ---------------------------------------------------------------------------------------------- 7. tokens
TARGET_PEAK = 0.9
TARGET_MIN_S, LONG_MIN_S = 0.5, 1.0
PROMPT_MIN_RMS = 0.1
PROMPT_SILENCE_MS = (200, 100, 200)                # remove_silence(mid, lead, trail)

# ---------------------------------------------------------------------------------------------- 8. GOP recogniser
GOP = {'per_lang': 60000, 'lr': 3e-4, 'noise': 0.0, 'steps': 60000, 'minutes': 75.0, 'max_frames': 24000,
       'min_count': 50, 'seed': 0, 'stop_at': 51247}   # stop_at: the step the shipped final recogniser stopped at
