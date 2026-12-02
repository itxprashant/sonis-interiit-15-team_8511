"""Every setting of the evaluation (paths from environment variables, defaults inside the repository).

Shared paths and models come from include.config; only evaluation-specific values live here.
"""
import os
from pathlib import Path

from include import config as C

# ------------------------------------------------------------------------------------------------ locations
EVAL_DIR = Path(os.environ.get('P2_EVAL_DIR') or C.WORK_DIR / 'eval')        # items, generated audio, details
RESULTS_DIR = Path(os.environ.get('P2_RESULTS_DIR') or C.FINAL / 'results')  # aggregate reports (no per-item rows)
# inputs of the evaluation-set builder (round-1 held-out dev manifest, Bhojpuri held-out manifests, training texts)
DEV_MANIFEST = Path(os.environ.get('P2_EVAL_DEV_MANIFEST') or C.WORK_DIR / 'train' / 'manifests' / 'dev.parquet')
BHO_DEV_MANIFEST = Path(os.environ.get('P2_EVAL_BHO_DEV') or C.WORK_DIR / 'train' / 'manifests' / 'dev_all.parquet')
BHO_BASELINE_CENSUS = Path(os.environ.get('P2_EVAL_BHO_BASELINE') or
                           C.WORK_DIR / 'train_voice_gain_baseline' / 'census' / 'bho.parquet')
TRAIN_TEXT_MANIFESTS = [Path(p) for p in (os.environ.get('P2_EVAL_TRAIN_TEXTS') or '').split(':') if p]
TESTSET_DIR = Path(os.environ.get('P2_TESTSET_DIR') or C.DATA_DIR / 'test_sentences')   # <set>_sentences.csv
TESTSETS = ('gold', 'handwritten', 'hard')

# ------------------------------------------------------------------------------------------------ evaluation sets
# v4 (hi / ta / en): 2 female + 2 male held-out dev speakers per enrollment language, enrollment = their clips joined
# with 0.3 s gaps to 10-25 s; 10 sentences per target language (5-20 words, no digits; hi / ta no Latin) from OTHER
# held-out speakers -> 12 x 3 x 10 = 360 items. v4b adds 12 enrollees x 30 held-out Bhojpuri sentences = 360 items.
V4_SEED = 4
V4_PER_GENDER, V4_N_SENT = 2, 10
ENR_MIN_S, ENR_MAX_S = 10.0, 25.0
DEV_CLIP_S = (1.5, 15.0)
SENT_WORDS = (5, 20)
BHO_N_SENT, BHO_SEED = 30, 0          # 15 with a Latin-script word, 15 without; draw order sha256("0|bho_sent|clip")
TESTSET_SEED = 0                      # enrollee rotation (gold) and 2 f + 2 m draw (handwritten / hard)

# ------------------------------------------------------------------------------------------------ scoring
MAIN_ASR = {'hi': ('indic-transcribe-flex', 'hi'), 'ta': ('indic-transcribe-flex', 'ta'),
            'bho': ('indic-transcribe-core', 'bho')}        # en: Whisper is the main ASR
ASR_BEAMS = 10                        # indic-transcribe: 10 beams, the candidate with the highest raw log-probability
ASR_MAX_NEW_TOKENS = 512
ASR_MAX_SECONDS = 30.0
SEG_MAX_S = 28.0                      # ASR input longer than this is cut at silences into <= 28 s pieces
SEG_HOP_S = 0.02                      # energy frames for the cut search (20 ms, smoothed over 10 frames = 200 ms)
SEG_SMOOTH = 10
UTMOS_CKPT = C.MODELS_DIR / 'utmosv2' / 'fold0_s42_best_model.pth'   # UTMOSv2 fusion_stage3, fold 0, seed 42
UTMOS_SSL = C.MODELS_DIR / 'wav2vec2-base'
UTMOS_CODE = Path(os.environ.get('P2_UTMOS_CODE') or C.FINAL / 'third_party' / 'UTMOSv2')
UTMOS_SEED = 42                       # seed_everything once per scoring process: UTMOSv2 draws random crops from NumPy's
                                      # global state, so a clip's value depends on its shard position (README "Seeds")

# ------------------------------------------------------------------------------------------------ bootstrap (PS App. A)
BOOT_SEED = int(os.environ.get('P2_BOOTSTRAP_SEED') or 0)   # the released seed replaces 0 for the end-term report
BOOT_REPS = 1000
BOOT_LO, BOOT_HI = 24, 974
MIN_ITEMS = 5                         # fewer paired items than this: no interval
PS_KEY = {'sim': 'part2_speaker_similarity', 'cer': 'part2_intelligibility'}
VOICE_GAIN_KEY = 'part1_voice'

# ------------------------------------------------------------------------------------------------ systems + reports
# Systems the evaluation generates (inference systems of include.config.SYSTEMS, plus the PS Part 2 baseline:
# zero-shot k2-fsa/OmniVoice cloning the enrollment directly, nothing trained).
EVAL_SYSTEMS = tuple(C.SYSTEMS) + ('zero_shot',)
METRICS = ['sim', 'cer', 'cer_main', 'cer_rom', 'ecapa', 'sim_den', 'ecapa_den', 'utmos', 'dur']
LOWER_IS_BETTER = {'cer', 'cer_main', 'cer_rom'}
HIGHER_IS_BETTER = {'sim', 'ecapa', 'sim_den', 'ecapa_den', 'utmos'}       # duration: no direction
LABEL = {'sim': 'WavLM-SV (PS)', 'cer': 'Whisper CER (PS)', 'cer_main': 'main-ASR CER', 'cer_rom': 'Whisper CER vs romanized',
         'ecapa': 'ECAPA cosine', 'sim_den': 'WavLM-SV vs denoised enrollment (extra)',
         'ecapa_den': 'ECAPA vs denoised enrollment (extra)', 'utmos': 'UTMOSv2 (predicted MOS)', 'dur': 'duration (s)'}
# extra speaker-similarity reference: the denoised enrollments (<file id>.wav, as inference step 0 names them)
DENOISED_DIR = Path(os.environ['P2_EVAL_DENOISED_DIR']) if os.environ.get('P2_EVAL_DENOISED_DIR') else None
COMPARISONS = [('final', 'zero_shot', 'ps_baseline'), ('final', 'voice_gain_baseline', 'voice_gain')]
VOICE_GAIN = ('final', 'voice_gain_baseline')
DIGITS = ('zero', 'oh', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine')


def details_path(system, evalset='v4b'):
    return EVAL_DIR / evalset / 'details' / f'details_{system}.csv'
