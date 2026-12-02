"""Part 3 eval set: slices, sizes, quotas, splits, paths. Strategy: eval/generator/PLAN.md."""
import math
import os
from pathlib import Path

SEED = 4                                   # every RNG goes through shared.rng.rng_for(..., seed=SEED)
# Every seeded choice here is rng_for("eval_set", ...): "eval_set" is the namespace the sets were first built under and is kept so reruns are identical.
MAX_WORDS = 40                             # PS: a reply has at most 40 words
PAIRS = ("hi-en", "ta-en")

# Official Part 3 facts (Appendix B: amount, date, time, ID) in the 14-tag set (docs/components/tags.md). NAME is scored apart.
FACT_CLASSES = ("MONEY", "DATETIME", "PHONE", "ID", "EMAIL", "RANGE")
# Everything else a voice must verbalise is an "other" span (pipeline score, not the official facts score).
# Kinds of an "other" span = the tagger's 14 classes (shared/semiotic.py TAGGER_CLASSES) minus the fact classes and NAME.
# ID covers non-official codes (station codes with digits, dose patterns, versions, model numbers); PLAIN a bare symbol
# that is still spoken ("=", "+"). validate.base_kind maps the v1 kinds (ABBREV, CODE, PRODUCT, ...) onto these.
OTHER_KINDS = ("CARDINAL", "ORDINAL", "FRACTION", "MEASURE", "LETTERS", "ABBREVIATION", "ID", "PLAIN")

# Final slice sizes per pair (hi-en, ta-en), 400 + 400, AFTER the human cleaning pass. We generate OVERSAMPLE times as
# many so cleaning can drop weak rows without leaving holes; the trap catalogue is scaled per trap (traps.py n x OVERSAMPLE).
TARGET = {
    "real":   (110, 100),   # verbatim held-out real text from gemma_v1, densest rows, source quotas
    "legacy": (60,  50),    # densest of the 500 LLM-written replies, markup stripped, relabelled from scratch
    "grid":   (100, 120),   # Gemma writes the carrier around code-sampled facts: domain x register x fact kind
    "trap":   (80,  80),    # Gemma writes the carrier around a designed hard case (traps.py, our own catalogue)
    "abbr":   (50,  50),    # Gemma writes the carrier around rare-but-valid abbreviations (abbreviations.py)
}
OVERSAMPLE = float(os.environ.get("EVAL_SET_OVERSAMPLE", "1.5"))


def scaled(n):
    return math.ceil(n * OVERSAMPLE)


def _trap_totals():
    from .traps import TRAPS
    return tuple(sum(scaled(t["n"][i]) for t in TRAPS if t["n"][i]) for i in (0, 1))


SLICES = {k: (_trap_totals() if k == "trap" else (scaled(a), scaled(b))) for k, (a, b) in TARGET.items()}
# legacy is capped by what exists: ~108 hi-en / ~72 ta-en replies have >= 2 facts (select_seeds takes what is there)

# Real-slice source caps per pair. A source with too few dense rows leaves its share to REAL_FALLBACK, in order.
REAL_QUOTA = {pair: {src: scaled(n) for src, n in q.items()} for pair, q in {
    "hi-en": {"cucom_agent": 35, "comi_lid_test": 18, "cucom_user": 15, "comi": 14, "naamapadam_hi": 8, "setu": 8,
              "hinglish_top": 7, "phinc": 3, "cmu_dog": 2},
    "ta-en": {"sangraha_ta": 50, "tanglish": 25, "naamapadam_ta": 15, "massive_ta": 6, "civicdex": 4},
}.items()}
REAL_FALLBACK = {"hi-en": ["cucom_agent", "comi_lid_test", "comi", "cucom_user"],
                 "ta-en": ["sangraha_ta", "tanglish", "naamapadam_ta"]}
HELD_OUT = ("test_in", "test_b", "test_c", "dev")     # gemma_v1 splits the tagger never trained on
OFF_POLICY_SCRIPT = {"hi-en": "devanagari", "ta-en": "latin"}   # PS: hi-en Latin; ta-en Tamil script + Latin English
OFF_POLICY_SHARE = 0.25

# Splits per (slice, pair) stratum, seeded. midterm only from PS-format slices; gemma_v1-dev rows always go to dev.
MIDTERM_SLICES = ("legacy", "grid", "trap", "abbr")
SPLIT_SHARE = {"midterm": 0.20, "dev": 0.30}          # test = the rest
CLEAN_TEST_SHARE = 0.30                                 # data/clean: 30 % test, 70 % validation, stratified by span class x pair

# Paths. On the cluster the job sets these; locally they default to the scratch layout below.
REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("EVAL_SET_OUT", REPO / "eval" / "out"))
GEMMA_V1 = os.environ.get("GEMMA_V1", "/path/to/workdir/member_b/rime-train/out/train/gemma_v1.jsonl.gz")
TAG_PROMPT = os.environ.get("TAG_PROMPT", "/path/to/workdir/member_b/rime-train/tag/prompt.py")
VLLM_URL = os.environ.get("VLLM_URL", "http://127.0.0.1:8000/v1")
MODEL = os.environ.get("MODEL", "google/gemma-4-31B-it")
TRAIN_TEMPLATES = REPO / "dataset_generation" / "data" / "synthetic" / "templates_all.jsonl"   # dedupe against these
