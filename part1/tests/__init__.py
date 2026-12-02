"""This package holds the unit tests of the release, which run from the repository root as
python -m tests.<module>.

test_core.py holds the unit tests, which run on the CPU and need no model file and no dataset.
"""
import sys
from pathlib import Path

# the pipeline packages (src, include, tools) live at the repository root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
