"""Unit tests of the release, run from the repository root as python -m tests.<module> (or under pytest). They run on
the CPU and need no model file and no dataset."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src, include, tools live at the repository root
