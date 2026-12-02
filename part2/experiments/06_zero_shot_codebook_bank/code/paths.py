"""Paths of the codebook experiment. part2_cascade is imported read-only (its common.py, scoring/, OmniVoice loader,
v4 eval set); everything this experiment writes stays under this folder."""
import os
import sys
from pathlib import Path

CB = Path(__file__).resolve().parent
P2C = Path(os.environ.get("P2C", CB.parent / "part2_cascade"))
if str(P2C) not in sys.path:
    sys.path.insert(1, str(P2C))

from common import DATA, MODELS, SEED_VC_DIR  # noqa: E402,F401

CACHE = CB / "cache"
BANK = CACHE / "bank"                    # bank.parquet, trials.parquet, raw/ and alt/ native parts, emb_*.npy
WAV = CACHE / "wav"                      # clips decoded here (24 kHz) when part2_cascade's export does not have them
OUT = CB / "outputs"
PVC = OUT / "v4"                         # pvc_cb_<variant>/ prompt sets
RES = CB / "results"

P2C_TRAIN = P2C / "cache" / "train"      # census, manifests (omni.parquet = the training pool, dev speakers excluded)
P2C_WAV = P2C_TRAIN / "wav"              # clips part2_cascade already exported (read only)
V4_ITEMS = P2C / "assets" / "v4" / "items.json"
V4_MIX = P2C / "outputs" / "v4" / "pvc_prompts" / "pvc_prompts.json"   # current donor: the IndicTTS artist
