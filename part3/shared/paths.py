"""Where things live. Every component reaches files through these constants, never through hard-coded strings.

Layout rule (docs/maintaining.md): each top-level component has its code, ``data/``, ``tests/`` and ``experiments/``. Run artefacts
that are not datasets go to ``outputs/<component>/``.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# dataset_generation
DATASET_GENERATION = ROOT / "dataset_generation"
TAGGING_POOL = DATASET_GENERATION / "data" / "tagging_pool"      # gitignored: pool, lid, train/val/test, raw dumps
SYNTHETIC = DATASET_GENERATION / "data" / "synthetic"            # templates + markup specs for synthetic replies (obsolete p3 markup)
GEMMA_V1 = TAGGING_POOL / "gemma_v1.jsonl.gz"                   # Gemma-tagged real rows (411k; splits train/dev/test_in/test_b/test_c); copied from the cluster
GEMMA_TRAIN = DATASET_GENERATION / "data" / "gemma_labels" / "out" / "train" / "gemma_v1.jsonl.gz"  # gitignored
RETRIEVAL_DATA = DATASET_GENERATION / "data" / "retrieval_research"
EDITOR_DATA = DATASET_GENERATION / "data" / "pronunciation_editor"

# tagger
TAGGER = ROOT / "tagger"
TOKEN_GOLD = TAGGER / "data" / "token_gold_425"     # 425-row token-level gold (the tagger's benchmark data)


# frontend
FRONTEND = ROOT / "frontend"
READING_RULES = FRONTEND / "common" / "reading" / "rules"       # the reading library's rule files (Starlark) and resolvers
RENDERER_RULES = FRONTEND / "renderer" / "rules"                 # the v5 renderer's rule files (Starlark): grammars, lexicons, readers
FRONTEND_DATA = FRONTEND / "data"                                # every lookup table (TSV), numerals.json; third_party/ = NeMo / Kenpath copies
BRIDGE = FRONTEND / "bridge"                                   # the voice-system bridge (delivery of the spoken text); data/calibration.json = its calibration texts
HANDWRITTEN_EVAL = FRONTEND / "common" / "reading" / "tests" / "handwritten_eval"   # old 500 replies: synthetic checks and scorer tests

# eval
EVAL = ROOT / "eval"                                             # the eval sets, their generator and the benchmark
REF_VOICES = EVAL / "runner" / "ref_voices"                    # FLEURS clips the TTS stage clones (ref_hi / ref_ta: .wav + .txt)
EVAL_DATA = EVAL / "data"                                        # sets: raw/, raw_balance/, clean/ (current), handwritten/, reviews/
LABELS_V7 = EVAL_DATA / "labels_v7"                               # v7 gold overlays of every eval set (eval/curation/labels_v7.py)
LABELS_V7N = EVAL_DATA / "labels_v7n"                             # labels_v7 + the NAME pass (convention #9, NAME = any proper noun): eval/curation/labels_v7n.py
APPENDIX_B = EVAL / "scoring" / "appendix_b.md"                  # PS Appendix B + the facts rule, verbatim: the LLM judge's rules

# machine-local, all gitignored
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"
THIRD_PARTY = ROOT / "third_party"
SYNTH_V4_RUNS = OUTPUTS / "synth_v4"                             # cache of synthetic/v4/{acronyms,english_words}.py (kept for frontend/experiments/rule_audit)


def outputs_for(component: str) -> Path:
    return OUTPUTS / component

