"""Every location, model revision and constant of the Part 2 system, in one place.

Locations come from environment variables, with defaults inside this repository:

  P2_MODELS_DIR        public checkpoints, one folder per model (tools/download_models.py fills it; default: models)
  P2_LARGE_DIR         the large-files folder: trained weights (weights/) and the donor banks (bank/,
                       bank_voice_gain_baseline/)                                                 (default: large)
  P2_DATA_DIR          public datasets (training and evaluation only; inference does not read it)  (default: data)
  P2_WORK_DIR          outputs and intermediate files                                             (default: work)
  P2_SEEDVC_CODE       the public Seed-VC repository at SEEDVC_CODE_COMMIT                (default: third_party/seed-vc)
  P2_BANK_DIR          the final system's donor bank                     (default: <P2_LARGE_DIR>/bank)
  P2_VG_BANK_DIR       the voice-gain baseline's donor bank   (default: <P2_LARGE_DIR>/bank_voice_gain_baseline)
  P2_DENOISE_PYTHON    the Python of the DeepFilterNet environment (requirements-denoise.txt)     (default: python3.10)
  P2_DF_MODEL_DIR      optional: a local DeepFilterNet3 folder (config.ini + checkpoints/); unset = deepfilternet's
                       own cache, filled on first use
  P2_SEEDVC_PYTHON     the Python of the Seed-VC environment (requirements-seedvc.txt)            (default: python)
  P2_ECAPA_SAVEDIR     speechbrain's working folder for the ECAPA model    (default: <P2_WORK_DIR>/cache/ecapa)
  P2_SEED              the global seed of every entry point (include/seeding.py)                  (default: 42)
  P2_UTMOS_CODE        the public UTMOSv2 repository at UTMOS_CODE_COMMIT (training bank scores, evaluation)
                                                                                    (default: third_party/UTMOSv2)

Everything else below is a constant of the final pipeline; changing one changes the outputs.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------------------------------------- locations
FINAL = Path(__file__).resolve().parents[1]                  # the repository root
_env = lambda name, default: Path(os.environ.get(name) or default)   # noqa: E731
MODELS_DIR = _env('P2_MODELS_DIR', FINAL / 'models')
LARGE_DIR = _env('P2_LARGE_DIR', FINAL / 'large')
DATA_DIR = _env('P2_DATA_DIR', FINAL / 'data')
WORK_DIR = _env('P2_WORK_DIR', FINAL / 'work')
SEEDVC_CODE = _env('P2_SEEDVC_CODE', FINAL / 'third_party' / 'seed-vc')
BANK_DIR = _env('P2_BANK_DIR', LARGE_DIR / 'bank')
VG_BANK_DIR = _env('P2_VG_BANK_DIR', LARGE_DIR / 'bank_voice_gain_baseline')
ECAPA_SAVEDIR = _env('P2_ECAPA_SAVEDIR', WORK_DIR / 'cache' / 'ecapa')
DENOISE_PYTHON = os.environ.get('P2_DENOISE_PYTHON') or 'python3.10'
DF_MODEL_DIR = os.environ.get('P2_DF_MODEL_DIR') or None
SEEDVC_PYTHON = os.environ.get('P2_SEEDVC_PYTHON') or 'python'
GIT_STUB_DIR = FINAL / 'src' / 'inference' / 'nogit'          # a `git` that exits 128 (DeepFilterNet asks git for its version)
SEEDVC_STUBS = FINAL / 'src' / 'inference' / 'seedvc_stubs'   # minimal `munch` and `dac` modules Seed-VC v1 imports

# ---------------------------------------------------------------------------------------------- seeds
SEED = int(os.environ.get('P2_SEED') or 42)   # global seed (seed_everything) AND the base of seed_for(key)

# ---------------------------------------------------------------------------------------------- systems
# The two systems run the same code with the same constants; each has its own trained weights and its own donor bank
# (the banks share the hi / ta / en speakers; the Bhojpuri speakers come from each system's Bhojpuri training data).
#   final                the full Part 2 system (Bhojpuri training data = the Part 1 pipeline manifest)
#   voice_gain_baseline  the same recipe trained with the Part 1 BASELINE manifest (PS 7-step recipe) for Bhojpuri
# Released names (the Higgs Audio 2 licence asks for "Higgs Audio 2" first; NOTICE): the system is "Higgs Audio 2
# Cross-Lingual Voice Cloning"; its OmniVoice weights are "Higgs Audio 2 OmniVoice LoRA (final)" and "Higgs Audio 2
# OmniVoice LoRA (voice-gain baseline)"; weights/gop_recognizer is "Higgs Audio 2 GOP Recogniser".
SYSTEMS = {
    'final': {'omnivoice': LARGE_DIR / 'weights' / 'omnivoice_lora',            # adapter/ + prompts/
              'seedvc': LARGE_DIR / 'weights' / 'seedvc' / 'ema-8000.pth',
              'bank': BANK_DIR},
    'voice_gain_baseline': {'omnivoice': LARGE_DIR / 'weights' / 'voice_gain_baseline' / 'omnivoice_lora',
                            'seedvc': LARGE_DIR / 'weights' / 'voice_gain_baseline' / 'seedvc' / 'ema-8000.pth',
                            'bank': VG_BANK_DIR},
}

# ---------------------------------------------------------------------------------------------- public models
# A repository's own metadata and documents: never downloaded, never hashed (no code reads them).
REPO_DOC_FILES = ['.gitattributes', '.gitignore', '*.md', 'LICENSE*', 'LICENCE*']
# local folder: (Hugging Face repo, pinned revision, files (None = whole repository), licence). tools/download_models.py
_INDIC_TRANSCRIBE_FILES = [
    'config.json', 'configuration_indic_canary.py',
    'feature_extraction_indic_canary.py', 'feature_extractor.safetensors', 'generation_config.json',
    'indic_transcribe.py', 'inference.py', 'lid.py', 'long_form.py', 'model.safetensors',
    'modeling_indic_canary.py', 'requirements.txt', 'tokenization_indic_canary.py', 'tokenizer_config.json',
    'tokenizer_multilingual.model', 'tokenizer_spl_tokens.model']
HF = {
    'omnivoice': ('k2-fsa/OmniVoice', 'c5fdb5ccb189668d56333f77ba2629f4cd7535f4', None,
                  'CC-BY-NC (weights), Apache-2.0 (code); audio_tokenizer/ (Higgs audio tokenizer): '
                  'Boson Higgs Audio 2 Community License (NOTICE)'),
    'whisper-large-v3': ('openai/whisper-large-v3', '06f233fe06e710322aca913c1bc4249a0d71fce1', None, 'Apache-2.0'),
    'wavlm-base-plus-sv': ('microsoft/wavlm-base-plus-sv', 'feb593a6c23c1cc3d9510425c29b0a14d2b07b1e', None,
                           'CC-BY-SA-3.0 (microsoft/UniSpeech LICENSE, linked from the model card)'),
    'spkrec-ecapa-voxceleb': ('speechbrain/spkrec-ecapa-voxceleb', '0f99f2d0ebe89ac095bcc5903c4dd8f72b367286', None,
                              'Apache-2.0'),
    'seed-vc': ('Plachta/Seed-VC', '257283f9f41585055e8f858fba4fd044e5caed6e',
                ['DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth',
                 'se_db.pt'], 'GPL-3.0'),                       # se_db.pt: Seed-VC training only (timbre perturbation)
    'campplus': ('funasr/campplus', 'e4b6ede7ce16997aff4ae69fbca1f0175e2afede',
                 ['campplus_cn_common.bin'], 'Apache-2.0'),
    'bigvgan-v2-22khz-80band-256x': ('nvidia/bigvgan_v2_22khz_80band_256x', '633ff708ed5b74903e86ff1298cf4a98e921c513',
                                     ['bigvgan_generator.pt', 'config.json'], 'MIT'),
    'whisper-small': ('openai/whisper-small', '973afd24965f72e36ca33b3055d56a652f456b4d',
                      ['model.safetensors', 'config.json', 'generation_config.json', 'preprocessor_config.json',
                       'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'normalizer.json',
                       'special_tokens_map.json', 'added_tokens.json'], 'Apache-2.0'),
    # indic-transcribe: gated (accept the licence on Hugging Face first); HF-format files only.
    # -flex: inference (enrollment transcript, hi / ta), evaluation (main-ASR CER), training (CER filter)
    'indic-transcribe-flex': ('bodhan-ai/indic-transcribe-flex', 'ecba9bac9013c0340fe814b336897ee51ed80be9',
                              _INDIC_TRANSCRIBE_FILES, 'Indic Open Model License v1.0'),
    # ---- training and evaluation only (inference reads none of these) ----
    'indic-transcribe-core': ('bodhan-ai/indic-transcribe-core', 'e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537',
                              _INDIC_TRANSCRIBE_FILES, 'Indic Open Model License v1.0'),
    'openvoice-v2-converter': ('myshell-ai/OpenVoiceV2', 'f36e7edfe1684461a8343844af60babc2efbb727',
                               ['converter/checkpoint.pth', 'converter/config.json'], 'MIT'),   # Seed-VC training
    'utmosv2': ('sarulab-speech/UTMOSv2', '506474f2b33dc77c234d668cc419be1861899cad',
                ['fold0_s42_best_model.pth'], 'MIT'),                            # predicted MOS
    'wav2vec2-base': ('facebook/wav2vec2-base', '0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8', None,
                      'Apache-2.0'),                                                          # UTMOSv2's SSL backbone
}
MODEL = {name: MODELS_DIR / name for name in HF}
SEEDVC_CODE_REPO = 'https://github.com/Plachtaa/seed-vc'
SEEDVC_CODE_COMMIT = '51383efd921027683c89e5348211d93ff12ac2a8'
UTMOS_CODE_REPO = 'https://github.com/sarulab-speech/UTMOSv2'      # code of UTMOSv2 (P2_UTMOS_CODE)
UTMOS_CODE_COMMIT = 'cc2700db57bb83ee13dc31ebe1b868c254e15d09'
UTMOS_CODE = _env('P2_UTMOS_CODE', FINAL / 'third_party' / 'UTMOSv2')
# DeepFilterNet 3 as fetched by deepfilternet 0.5.6 on first use (its own download URL is not pinned to a commit, so
# the checkpoint is pinned by hash instead; tools/download_models.py checks it).
DF_MODEL_NAME = 'DeepFilterNet3'
DF_CHECKPOINT_SHA256 = {'checkpoints/model_120.ckpt.best': '23b92884f63ccf54bb026014604625ab231657b6480df65db4095c4c171e6003',
                        'config.ini': '415eb925d44990d938fb739f514aa3662c1ec0ea836cff044fa1291b82cb4290'}

# ---------------------------------------------------------------------------------------------- audio
SR = 24000                    # OmniVoice / pipeline sample rate
SR_16K = 16000                # ECAPA, WavLM, Whisper, Silero VAD
PEAK = 0.9                    # load24 peak-normalises every clip to 0.9
GAP_S = 0.3                   # silence between prompt parts (enrollment | donor) and between converted donor clips
LANGS = ('hi', 'ta', 'en', 'bho')
ENROLL_LANGS = ('hi', 'ta', 'en')
WHISPER_LANG = {'hi': 'hi', 'ta': 'ta', 'en': 'en', 'bho': 'hi'}   # Whisper has no Bhojpuri: forced to Hindi

# ---------------------------------------------------------------------------------------------- step 0: denoise
DF_ATTEN_LIM_DB = None        # full suppression (DeepFilterNet's atten_lim_db)

# ---------------------------------------------------------------------------------------------- step 1: loudness
# phrase stage: pulls every phrase louder than the file's median momentary loudness down to that median (hard cap)
PHRASE_SPEECH_DB = 30.0       # a 10 ms frame is speech when within this many dB of the clip's 95th-percentile level
PHRASE_MIN_PAUSE = 0.15       # s; a pause at least this long ends a phrase
PHRASE_MIN_LEN = 0.15         # s; speech runs shorter than this are dropped
PHRASE_SPEECH_FRAC = 0.7      # a 400 ms window is speech when this share of its 10 ms frames is speech
PHRASE_MIN_WINDOWS = 5        # a file needs this many speech windows to have a reference (else unchanged)
PHRASE_T = 0.0                # dB a phrase may sit above the median before it is reduced
PHRASE_RATIO = float('inf')   # inf = hard cap; reduction = (excess - T) * (1 - 1/ratio)
PHRASE_ATTACK, PHRASE_RELEASE, PHRASE_LOOKAHEAD = 0.025, 0.25, 0.075   # s
# event stage: caps short, very loud 50 ms events relative to the whole-file median
EVENT_WIN = 0.05              # s, window of the event-stage level (10 ms hop)
EVENT_H = 10.0                # dB above the median at which a window counts as an event
EVENT_CAP = 7.0               # dB above the median at which events are capped
EVENT_PAD = 0.02              # s added on both sides of an event
EVENT_LOOKAHEAD, EVENT_ATTACK, EVENT_RELEASE = 0.025, 0.008, 0.10   # s
EVENT_SPEECH_DB = 30.0        # windows within this many dB of the 95th-percentile window level are speech
EVENT_MIN_SPEECH = 30         # fewer speech windows than this: unchanged
EVENT_MAX_GAP = 3             # event windows separated by up to this many windows form one event
# make-up stage: one constant gain so the integrated loudness is >= the ORIGINAL enrollment's, then a peak limiter
MAKEUP_CEILING = 0.9
MAKEUP_LIMITER_LOOKAHEAD, MAKEUP_LIMITER_RELEASE = 0.005, 0.05   # s
MAKEUP_MAX_EXTRA_GAIN_DB = 12.0
MAKEUP_BISECTION_STEPS = 14
MAKEUP_TOLERANCE_LU = 1e-3
CONTROL_RATE = 1000.0         # Hz, control rate of the gain curves

# ---------------------------------------------------------------------------------------------- step 2: donor

# ---------------------------------------------------------------------------------------------- step 3: Seed-VC
SEEDVC_SR_OUT = 24000
SEEDVC_STEPS, SEEDVC_CFG = 30, 0.7        # diffusion steps, classifier-free guidance rate
SEEDVC_REF_MAX_S = 25                     # the reference (enrollment) is truncated to 25 s
SEEDVC_SRC_MAX_S = 30                     # a donor clip must be <= 30 s
SEEDVC_HOP, SEEDVC_OVERLAP_FRAMES, SEEDVC_CTX_S = 256, 16, 30
SEEDVC_PEAK = 0.95                        # converted audio is limited to peak 0.95

# ---------------------------------------------------------------------------------------------- step 4: joined prompt
PART_MAX_S = 7.5              # each prompt part (enrollment, converted donor) is <= 7.5 s
# The enrollment transcript is never an input: the system transcribes the processed enrollment itself (step 4 input,
# src/inference/transcript.py) with the best ASR of the enrollment language. A longer enrollment is cut (Whisper word
# timestamps place the cut) and the cut audio is transcribed again with the same ASR (prompt.py). The donor part is
# whole converted clips with their bank transcripts.
# Prompt sanity guard: characters (whitespace excluded) per second of a prompt part's audio must lie in
# [CPS_MIN, CPS_MAX[lang]], else the part is not used (prompt.py). PROVISIONAL bounds (2026-12-01), set wide so that
# only gross text/audio mismatches trip them; to be checked against the measured distribution.
CPS_MIN = 4.0
CPS_MAX = {'hi': 24.0, 'ta': 26.0, 'en': 22.0, 'bho': 24.0}
ENROLL_ASR = {'hi': 'indic-transcribe-flex', 'ta': 'indic-transcribe-flex', 'en': 'whisper-large-v3'}
INDIC_ASR_BEAMS = 10          # indic-transcribe: 10 beams, the candidate with the highest raw log-probability wins
INDIC_ASR_MAX_NEW_TOKENS = 512
INDIC_ASR_MAX_SECONDS = 30.0  # longer audio is refused by indic-transcribe (then Whisper's words are the transcript)

# ---------------------------------------------------------------------------------------------- step 5: OmniVoice
OMNIVOICE_VERSION = '0.2.1'
ADAPTER_BETA = 0.75           # adapter blend-back: LoRA scaling and the deep language prompts (layers >= 1) x 0.75
NUM_STEP = 32                 # OmniVoice decoding steps
DENOISE_FLAG = True           # OmniVoice's own `denoise` style token
SPEED = 1.0
# long text: split at punctuation into chunks of estimated length <= 10 s, generated separately
SPW = 0.062                   # seconds per weight unit (Latin letter 1.0, Indic letter 1.8, mark 0, punct 0.5, space 0.2)
MAX_SEC = 10.0
MAX_W = MAX_SEC / SPW
PAUSE = {'major': 0.25, 'minor': 0.15, 'word': 0.075}   # s after . ? ! । ॥  /  , ; :  /  a word cut of an over-long phrase
MAJOR, MINOR = set('।.?!॥'), set(',;:')

# ---------------------------------------------------------------------------------------------- step 6: joining
ALIGN_MAX_GAIN_DB = 4.0       # level alignment: each chunk's active RMS moved to the median, at most +-4 dB
ALIGN_MAX_EQ_DB = 3.0         # timbre alignment: per band toward the clip mean, at most +-3 dB
ALIGN_ACTIVE_DB = -35.0       # frames within 35 dB of the chunk's 95th percentile are active speech
BANDS = (80.0, 10000.0, 25)   # geomspace edges: 24 bands, 80 Hz - 10 kHz
N_FFT, STFT_HOP = 1024, 256
FRAME_S = 0.010               # 10 ms frames for levels
FADE_S = 0.010                # raised-cosine fades at both ends of every chunk
JOIN_HEAD_S, JOIN_TAIL_S = 0.060, 0.100   # kept before the first / after the last speech of a chunk
JOIN_MAX_PAUSE_S = 0.300      # non-speech inside a chunk longer than this is shortened to it
JOIN_XFADE_S = 0.010          # crossfade where an inner pause was shortened
JOIN_PEAK = 0.99              # the joined clip is scaled down if its peak exceeds this
SILERO_VAD_VERSION = '5.1.2'
