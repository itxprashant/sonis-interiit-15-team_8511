"""pytest frontend/common/tests/test_function_words.py: the function-word table is well formed and unambiguous."""
import unicodedata

from shared.paths import FRONTEND_DATA

# spellings with two readings INSIDE the tagged language (main = मैं / में, kam = कम / काम): the reranker decides them.
# English look-alikes (to, do) are fine: the table is consulted only for words the tagger marked hi / ta.
AMBIGUOUS = {"main", "me", "the", "kam", "kat", "mane", "badal", "bandh", "hal", "karan", "mei", "pathu", "ketta", "maari",
             "mari", "pani", "sikh", "saman", "satta"}


def rows():
    for line in (FRONTEND_DATA / "function_words.tsv").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#") and not line.startswith("roman\t"):
            yield line.split("\t")


def test_rows_well_formed():
    seen = set()
    for roman, lang, native, source, *_ in rows():
        assert lang in ("hi", "ta"), roman
        assert roman == roman.lower() and roman.isascii() and roman.isalpha(), roman
        assert native and native == unicodedata.normalize("NFC", native), roman
        assert not any(c.isascii() and c != " " for c in native), (roman, native)   # native script only (kardo -> कर दो is fine)
        assert source in ("hand", "pool+review", "dakshina"), (roman, source)
        assert (roman, lang) not in seen, roman
        seen.add((roman, lang))


def test_no_ambiguous_spellings():
    assert not {r for r, *_ in rows()} & AMBIGUOUS


def test_loader_matches_table():
    pytest = __import__("pytest")
    X = pytest.importorskip("frontend.common.xlit_rerank")           # needs torch
    fw = X.function_words()
    assert fw["hi"]["nahi"] == "नहीं" and fw["hi"]["aise"] == "ऐसे" and fw["ta"]["illa"] == "இல்ல"
    assert sum(len(v) for v in fw.values()) == sum(1 for _ in rows())
