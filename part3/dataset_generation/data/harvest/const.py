"""Pinned harvest constants. Changing a quota here changes the pool; bump nothing else."""

from __future__ import annotations

from shared.paths import TAGGING_POOL
from shared.rng import SEED as HARVEST_SEED  # noqa: F401 - re-exported

LID_TARGET = 80_000
INJECT_N = 2_000
CELL_FLOOR = 80
MIN_WORDS = 5
MAX_WORDS = 40

DATA = TAGGING_POOL
RAW = DATA / "raw"
PARSED = DATA / "parsed"
POOL_PATH = DATA / "pool.jsonl"
LID_PATH = DATA / "lid.jsonl"
CANDIDATES_PATH = DATA / "candidates.jsonl"
TRAIN_PATH = DATA / "train.jsonl"
VAL_PATH = DATA / "val.jsonl"
TEST_PATH = DATA / "test.jsonl"
BY_SLICE = DATA / "by_slice"
MANIFEST_PATH = DATA / "manifest.json"
STATS_PATH = DATA / "stats.json"
AUDIT_PATH = DATA / "audit"
PACK_PATH = DATA / "pack"
PACK_TAR = DATA / "rime-tn-carriers.tar.gz"

MIX_N = 3_000
MIX_MODEL = "facebook/nllb-200-distilled-600M"
MIX_SRC_LANG = "tam_Taml"
MIX_TGT_LANG = "eng_Latn"
MIX_DONORS: tuple[str, ...] = ("civicdex", "massive", "naamapadam")
# Naamapadam train is ~986k hi / ~498k ta; this is the seeded take before quotas.
NAAMAPADAM_PARSE_N = 50_000

VAL_FRAC = 0.05
TEST_FRAC = 0.10
# Cells thinner than this go train-only (5%+10% would be noise).
SPLIT_CELL_MIN = 20

UA = "corpus-harvest/0.5"

# 110.4k pool. Native-script bulk: en/latin, hi/deva, ta/tamil. Mix is the tail.
# Mixed-tamil-latin natural ceiling is 422; ta_mix fills the rest.
SLICE_SCRIPT_QUOTA: tuple[tuple[str, str, int], ...] = (
    ("en", "latin", 20_000),
    ("hi", "deva", 32_000),
    ("ta", "tamil", 32_000),
    ("hi-en", "latin", 6_000),
    ("hi-en", "mixed-deva-latin", 12_000),
    ("ta-en", "latin", 5_000),
    ("ta-en", "mixed-tamil-latin", 3_400),
)
POOL_TARGET = sum(n for _, _, n in SLICE_SCRIPT_QUOTA)

# Manual audit keep-list. Weight 3 = goat/gold/lovely, 2 = good, 1 = ok.
# Dropped: l3cube, hiner, hi-en/latin mucs, hi-en mixed massive (no NSW),
# dravidian (subset of tanglish), bho (parked).
KEEP_CELLS: tuple[tuple[str, str, str, int], ...] = (
    ("en", "latin", "massive", 3),
    ("en", "latin", "cucom", 2),
    ("hi", "deva", "naamapadam", 3),
    ("hi", "deva", "massive", 2),
    ("hi", "deva", "comi_lingua", 2),
    ("hi", "deva", "cucom", 2),
    ("hi", "deva", "mucs", 2),
    ("ta", "tamil", "naamapadam", 3),
    ("ta", "tamil", "massive", 2),
    ("ta", "tamil", "civicdex", 2),
    ("hi-en", "latin", "cucom", 4),
    ("hi-en", "latin", "setu", 3),
    ("hi-en", "mixed-deva-latin", "comi_lingua", 2),
    ("hi-en", "mixed-deva-latin", "cucom", 1),
    ("hi-en", "mixed-deva-latin", "mucs", 3),
    ("hi-en", "mixed-deva-latin", "naamapadam", 2),
    ("ta-en", "latin", "tanglish", 3),
    ("ta-en", "latin", "civicdex", 2),
    ("ta-en", "mixed-tamil-latin", "civicdex", 2),
    ("ta-en", "mixed-tamil-latin", "massive", 2),
    ("ta-en", "mixed-tamil-latin", "naamapadam", 2),
    ("ta-en", "mixed-tamil-latin", "ta_mix", 3),
)
KEEP_SOURCES = frozenset(src for _, _, src, _ in KEEP_CELLS)

NSW_PRIORITY: tuple[str, ...] = (
    "money",
    "date",
    "time",
    "year",
    "phone",
    "id",
    "electronic",
    "letters",
    "measure",
    "ordinal",
    "range",
    "score",
    "cardinal",
    "name",
    "mix-only",
)

# LID remainder after the pool is frozen. Dropped audit sources are not filled.
LID_TAKE: dict[str, int] = {
    "tanglish": 20_000,
    "naamapadam": 16_000,
    "comi_lingua": 12_000,
    "mucs": 12_000,
    "cucom": 10_000,
    "massive": 8_000,
    "setu": 2_000,
}

# Frozen processing order for logs and candidate files. Sampling uses per-source RNGs.
SOURCE_ORDER: tuple[str, ...] = (
    "cucom",
    "massive",
    "indiccmix",
    "setu",
    "civicdex",
    "comi_lingua",
    "dravidian_codemix",
    "mucs",
    "l3cube",
    "hiner",
    "naamapadam",
    "ta_mix",
    "bhltr",
    "codemixed_bho",
    "vaani_bho",
    "ud_bho",
    "tanglish",
    "blue_machines",
    "sentimix",
)

LICENCE: dict[str, str] = {
    "cucom": "Apache-2.0",
    "massive": "CC-BY-4.0",
    "indiccmix": "gated-check-card",
    "setu": "MIT",
    "civicdex": "MIT",
    "comi_lingua": "CC-BY-4.0",
    "dravidian_codemix": "CC-BY-4.0",
    "mucs": "CC-BY-SA-4.0",
    "l3cube": "CC-BY-NC-SA-4.0",
    "hiner": "CC-BY-SA-4.0",                 # the card; its public files leave out the ILCI portion (licensed apart)
    "naamapadam": "CC0-1.0",
    "ta_mix": "derived-nllb",
    "bhltr": "CC-BY-NC-SA-4.0",
    "codemixed_bho": "check-zenodo",
    "vaani_bho": "CC-BY-4.0",
    "ud_bho": "CC-BY-SA",
    "tanglish": "CC-BY-4.0",
    "blue_machines": "other",
    "sentimix": "check-task",
}

SCORER_SOURCES_BLOCKED = frozenset(
    {"nemo_hi", "nemo_en", "svara", "proteno_ta", "proteno_en", "handwritten"}
)
