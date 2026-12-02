"""spoken_lang.py (the spoken-as relabel pass) and c5_filter.py: which flips are kept, where shards live, which C5 rows pass."""
from dataset_generation.data.final_v7 import c5_filter, spoken_lang as S


def test_only_english_to_native_flips_are_kept():
    row = {"tokens": ["Is", "2", "Paneer", "bro", "dose", "Hb", "bahut", "account-la"],
           "langs": ["en", "en", "hi", "en", "hi", "en", "ta", "ta"],
           "spoken": {"status": "ok", "changed": [[0, "Is", "hi", "en"], [2, "Paneer", "en", "hi"], [3, "bro", "ta", "en"],
                                                  [4, "dose", "en", "hi"], [5, "Hb", "hi", "en"], [6, "bahut", "hi", "ta"],
                                                  [7, "account-la", "en", "ta"]]}}
    out = S.filter_row(row)
    assert out["langs"] == ["hi", "en", "hi", "ta", "en", "hi", "hi", "en"]   # only Paneer moved: en -> hi
    assert out["spoken"]["changed"] == [[2, "Paneer", "en", "hi"]] and len(out["spoken"]["reverted"]) == 6
    assert S.filter_row(out)["langs"] == out["langs"]                         # idempotent (a re-merge gives the same rows)


def test_protected_and_short_tokens():
    assert not S.keep_flip("main", "en", "hi") and not S.keep_flip("k", "en", "hi")
    assert S.keep_flip("ji", "en", "hi") and S.keep_flip("challan", "en", "hi")


def test_shards_never_sit_beside_the_merged_file():
    p = S.shard_path("/x/spoken", "/x", "/x/data_c2f/swaps/count.jsonl", 0, 8)
    assert p == "/x/spoken_shards/data_c2f/swaps/count.jsonl.s0of8.jsonl"     # a swaps/*.jsonl glob under /x/spoken cannot match it


def test_asked_words_are_plain_latin_only():
    r = {"pair": "hi-en", "tokens": ["2", "Paneer", "ticket-ஐ", "पनीर", "Naan."], "tags": ["CARDINAL", "PLAIN", "PLAIN", "PLAIN", "PLAIN"]}
    assert S.asked(r) == [1, 4]


def test_c5_filter():
    ok = {"pair": "hi-en", "tokens": ["2", "Paneer", "and", "Butter", "Naan."], "tags": ["CARDINAL"] + ["PLAIN"] * 4,
          "langs": ["en", "hi", "en", "en", "hi"]}
    assert c5_filter.check(ok) is None
    assert c5_filter.check(dict(ok, langs=["en", "en", "en", "en", "hi"])) == "indian_word_not_native"
    assert c5_filter.check(dict(ok, langs=["en", "hi", "en", "hi", "hi"])) == "english_word_not_en"
