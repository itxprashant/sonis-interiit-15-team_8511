"""Paths of the training pipeline (all under part2_cascade, git-ignored except code and configs)."""
import os
from pathlib import Path

from common import ROOT

BASE_TRAIN = ROOT / "cache" / "train"                                 # round-1 data root (census, prompts, tokens)
TRAIN = Path(os.environ.get("P2C_TRAIN", BASE_TRAIN))                  # census, manifests, wavs, tokens, shards
RUNS = Path(os.environ.get("P2C_RUNS", ROOT / "runs"))                # checkpoints
CONFIGS = ROOT / "train" / "configs"
LANGS = ["hi", "ta", "en"]
