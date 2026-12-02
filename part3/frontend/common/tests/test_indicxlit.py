"""IndicXlit in plain PyTorch == the fairseq package. Needs the weights: RIME_XLIT_DIR=<unzipped indicxlit-en-indic-v1.0>
(skipped otherwise). Reference: fairseq beam-8 output of the package (custom_interactive.Transliterator), base-2 scores."""
import os
import unicodedata

import pytest

XLIT = os.environ.get("RIME_XLIT_DIR")
REF = {  # word -> (lang, fairseq top-3 with scores)
    "sammanit": ("hi", [("सम्मानित", -0.010643326677381992), ("संमानित", -0.5781474709510803), ("सम्मनित", -0.8106582760810852)]),
    "athava": ("hi", [("अठावा", -0.32780733704566956), ("अथावा", -0.33692577481269836), ("अथवा", -0.4336802363395691)]),
    "islamiya": ("ta", [("இஸ்லாமியா", -0.02047979272902012), ("இஸ்லாமிய", -0.4074098765850067), ("இசுலாமியா", -0.5573089122772217)]),
    "vagaiyaagum": ("ta", [("வகையாகும்", -2.2769801944377832e-05), ("வடையாகும்", -1.8533658981323242), ("வகையேகும்", -1.8715382814407349)]),
}


@pytest.mark.skipif(not XLIT, reason="set RIME_XLIT_DIR to the IndicXlit weights")
def test_matches_fairseq():
    from frontend.common.indicxlit import IndicXlit
    xl = IndicXlit(XLIT, "cpu")
    nfc = lambda s: unicodedata.normalize("NFC", s)
    for word, (lang, ref) in REF.items():
        got = xl.nbest([word], lang, 8)[0][:3]
        assert [nfc(c) for c, _ in got] == [nfc(c) for c, _ in ref], (word, got)
        assert all(abs(a - b) < 1e-3 for (_, a), (_, b) in zip(got, ref)), (word, got)
