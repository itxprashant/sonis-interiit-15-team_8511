import pytest

from .audio_probe import clip_requests, select_cases


def requests():
    return [{"id": f"{i:012x}_{option}", "pair": pair, "lang": lang, "text": text}
            for i, pair, lang, text in [(1, "hi-en", "hi", "दस डॉलर"), (2, "hi-en", "hi", "दस डॉलर"),
                                        (3, "ta-en", "ta", "பத்து டாலர்"), (4, "ta-en", "ta", "இருபது டாலர்")]
            for option in ("A", "B")]


def test_compatibility_cap_keeps_both_options_and_is_independent_of_input_order():
    rows = requests()
    selected = select_cases(rows, per_pair=1)
    assert selected == select_cases(list(reversed(rows)), per_pair=1)
    assert len(selected) == 4
    assert {r["pair"] for r in selected} == {"hi-en", "ta-en"}
    assert all({r["id"][-1] for r in selected if r["pair"] == pair} == {"A", "B"} for pair in ("hi-en", "ta-en"))
    clips, mapping = clip_requests(select_cases(rows))
    assert len(mapping) == 8 and len(clips) == 3  # identical text really shares audio
    assert all(m["clip"] in clips and m["wav"] == f"wav/{m['clip']}.wav" for m in mapping)


def test_audio_probe_rejects_partial_pairs_duplicates_and_wrong_language():
    rows = requests()
    with pytest.raises(ValueError, match="both matched"):
        select_cases(rows[:-1])
    with pytest.raises(ValueError, match="unique"):
        select_cases(rows+[rows[0]])
    with pytest.raises(ValueError, match="native Hindi/Tamil"):
        select_cases([dict(rows[0], lang="ta"), *rows[1:]])
    with pytest.raises(ValueError, match="native Hindi/Tamil"):
        select_cases([dict(rows[0], id="../outside_A"), *rows[1:]])
