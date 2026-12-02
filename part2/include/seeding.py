"""One helper that seeds every random number generator an entry point may touch.

seed_everything(seed) seeds Python's `random`, NumPy's global generator, torch (CPU and every CUDA device) and sets
PYTHONHASHSEED for any subprocess started afterwards (the running interpreter's own hash seed is fixed at start-up and
cannot be changed from inside it). Every entry point calls it once at start, with include.config.SEED unless --seed
is given.

deterministic=True also sets torch.backends.cudnn.deterministic = True and benchmark = False. It is OFF by default:
the system's reported outputs were produced without it, and it can change which cuDNN kernels run (and so the last
bits of convolution outputs). The per-chunk generation seeds (seed_for(key) + i), the room-tone seeds and every other
explicit seed in the pipeline are set where they are used and do not depend on this call.
"""
import os
import random

import numpy as np


def seed_everything(seed, deterministic=False):
    """Seed random, numpy, torch (+ all CUDA devices) and PYTHONHASHSEED (for subprocesses). Returns the seed."""
    seed = int(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    try:
        import torch
    except ImportError:          # the CPU-only helpers never need torch
        return seed
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return seed


def add_seed_argument(parser):
    """--seed (default include.config.SEED) on an argparse parser."""
    from include import config as C
    parser.add_argument('--seed', type=int, default=C.SEED, help=f'global seed (default {C.SEED}, env P2_SEED)')
    return parser
