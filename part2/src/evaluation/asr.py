"""Per-language main ASR and UTMOSv2.

IndicASR  include.models.IndicASR (indic-transcribe-flex for hi, ta / indic-transcribe-core for bho; 10 beams, the
          candidate with the highest raw log-probability, native script, language fixed) bound to the evaluation
          settings' beams, token and length limits. The inference pipeline uses the same class (enrollment transcript).
UTMOS     UTMOSv2 (fusion_stage3, fold 0) from local weights: a PREDICTED MOS, not a human MOS.
Whisper-large-v3 (the PS tool) is include.models.Whisper.
"""
from include.models import IndicASR as _IndicASR
from include.models import UTMOS as _UTMOS
from include.models import pick_best  # noqa: F401  (re-exported: tests and callers import it from here)
from src.evaluation import settings as S


class IndicASR(_IndicASR):
    """include.models.IndicASR with the evaluation settings (S.ASR_BEAMS, S.ASR_MAX_NEW_TOKENS, S.ASR_MAX_SECONDS)."""

    def __init__(self, model_dir, threads=2, beams=S.ASR_BEAMS):
        super().__init__(model_dir, threads=threads, beams=beams, max_new_tokens=S.ASR_MAX_NEW_TOKENS,
                         max_seconds=S.ASR_MAX_SECONDS)


class UTMOS(_UTMOS):
    """include.models.UTMOS with the evaluation settings' checkpoint, SSL folder and code location."""

    def __init__(self, device='cuda:0'):
        super().__init__(S.UTMOS_CKPT, S.UTMOS_SSL, S.UTMOS_CODE, device)
