"""MuRIL short-form meanings (frontend/planner/sense_mlm.py): which words it reads (the tagger guard), how a pick is written
(dot, glued ending, plural, the reply's last word), the margin, and the seam in SpanFrontend. Hand-written contexts, not dev-S
rows. The fake scorer gives each candidate word a fixed score; the real-MuRIL test is skipped when the model is not cached."""
import pytest

from frontend.planner.sense_mlm import TAU, SenseRanker, apply, left_as_written
from frontend.renderer.pipeline import SpanFrontend, StoredTags, StoredXlit


class Labels:
    """the tag seam (tagger/__init__.py) with fixed labels"""
    def __init__(self, labs): self.labs = labs
    def decode(self, word_lists, pairs, ids=None): return [{"labels": self.labs} for _ in word_lists]


class Fake(SenseRanker):
    def __init__(self, prefs: dict[str, float], tau: float = TAU):
        super().__init__(None, tau)
        self.prefs = prefs

    def score(self, items):
        return [self.prefs.get(text[cs:ce].lower(), -10.0) for text, cs, ce in items]


def picks(text, labels, prefs, pair="hi-en"):
    return {i: p["word"] for i, p in Fake(prefs).pick(text.split(), labels.split(), pair).items()}


@pytest.mark.parametrize("text,labels,prefs,want", [
    # read: SHORT / TITLE (v14 ABBREVIATION), LETTERS only with its dot
    ("₹500 Dr entry", "B-MONEY.en B-SHORT.en EN", {"debit": 0}, {1: "Debit"}),
    ("Dr. Mehta se milo", "B-TITLE.en B-NAME.hi HI HI", {"doctor": 0}, {0: "Doctor"}),
    ("passbook mein Dr entry", "EN HI B-ABBREVIATION.en EN", {"debit": 0}, {2: "Debit"}),
    ("MG St. pe aao", "B-LETTERS.en I-LETTERS.en HI HI", {"street": 0}, {1: "Street"}),
    # not read: a plain word, LETTERS without a dot, a lowercase st after a number, a form with no family
    ("dr lag raha hai", "HI HI HI HI", {"doctor": 0}, {}),
    ("Dr ko dikhao", "EN HI HI", {"doctor": 0}, {}),
    ("DR site ready hai", "B-LETTERS.en EN HI HI", {"drive": 0}, {}),
    ("21 st century", "B-CARDINAL.en B-SHORT.en EN", {"street": 0}, {}),
    ("Rev. Pet. file karo", "B-SHORT.en B-SHORT.en HI HI", {"review": 0}, {}),
    ("Dr.Mehta se milo", "B-TITLE.en HI HI", {"doctor": 0}, {}),
    # below the margin: no pick (the rules decide)
    ("Pt. ko bukhar", "B-SHORT.en HI HI", {"patient": 0, "point": -1.5}, {}),
    ("Pt. ko bukhar", "B-SHORT.en HI HI", {"patient": 0, "point": -TAU}, {0: "Patient"}),
    # written shapes: dot dropped, punctuation and glued endings kept, plural spelling, the last word keeps its full stop
    ("Dr., aap aaiye", "B-TITLE.en HI HI", {"doctor": 0}, {0: "Doctor,"}),
    ("500 Cr-ஐ கட்டுங்க", "B-CARDINAL.en B-SHORT.en TA", {"crore": 0}, {1: "Crore-ஐ"}),
    ("(Sec. 144) lagu hai", "B-SHORT.en B-CARDINAL.en HI HI", {"section": 0}, {0: "(Section"}),
    ("30 secs ruko", "B-CARDINAL.en B-SHORT.en HI", {"seconds": 0, "second": -1}, {1: "seconds"}),
    ("baat karo Col.", "HI HI B-TITLE.en", {"colonel": 0}, {2: "Colonel."}),
    ("DT. 5 June", "B-SHORT.en B-DATETIME.en I-DATETIME.en", {"dated": 0}, {0: "Dated"}),
])
def test_pick(text, labels, prefs, want):
    assert picks(text, labels, prefs) == want


def test_apply_splits_the_span_the_form_began():
    words, labels = apply(["Sr.", "No.", "5"], ["B-SHORT.en", "I-SHORT.en", "B-CARDINAL.en"],
                          {0: {"word": "Serial", "sense": "serial", "margin": 3.0, "written": "Sr."}})
    assert words == ["Serial", "No.", "5"] and labels == ["EN", "B-SHORT.en", "B-CARDINAL.en"]


def test_span_frontend_seam():
    labs = ["B-SHORT.en", "HI", "HI"]
    fe = SpanFrontend(Labels(labs), None, sanitize=False, sense=Fake({"patient": 0}))
    tr = {}
    assert fe("Pt. ko bukhar", "hi-en", trace=tr) == "Patient ko bukhar"
    assert tr["sense"] == [{"i": 0, "word": "Patient", "sense": "patient", "margin": 10.0, "written": "Pt."}]
    assert {k: fe.meta()["sense"][k] for k in ("forms", "left", "picked")} == {"forms": 1, "left": 1, "picked": 1}
    assert SpanFrontend(Labels(labs), None, sanitize=False)("Pt. ko bukhar", "hi-en") == "Pt ko bukhar"


@pytest.mark.parametrize("text,labels,prefs,want", [
    ("Dr. Mehta se milo", "B-TITLE.en B-NAME.hi HI HI", {"drive": 0}, "Doctor"),               # the TITLE reader read it: MuRIL not asked
    ("Sep ki statement mein Dr entry sahi hai", "HI HI EN HI B-SHORT.en EN HI HI", {"doctor": 0}, "debit"),   # D13's ledger cue
    ("Pt. ko bukhar", "B-SHORT.en HI HI", {"patient": 0}, "Patient"),                          # no cue: said as written -> MuRIL
])
def test_rules_first(text, labels, prefs, want):
    labs = labels.split()
    fe = SpanFrontend(Labels(labs), None, sanitize=False, sense=Fake(prefs))
    out = fe(text, "hi-en")
    assert want in out, out


def test_left_as_written_reads_the_trace():
    tr = {"rendered": [{"i": 0, "j": 1, "text": "Doctor"}, {"i": 2, "j": 3, "text": "D R"}, {"i": 4, "j": 5, "text": "Sr number"}]}
    words = ["Dr.", "Mehta", "Dr", "ko", "Sr.", "No."]
    assert not left_as_written(tr, 0, words[0])
    assert left_as_written(tr, 2, words[2]) and left_as_written(tr, 4, words[4])
    tr["plan"] = {"decisions": [{"at": 2, "decision": "D13"}], "src": [0, 1, 2, 3, 4, 5]}
    assert not left_as_written(tr, 2, words[2])


def test_stored_xlit_does_not_bring_the_form_back():
    """the bench's stored transliteration holds the old word at the picked index; the picked word wins"""
    tags = StoredTags({"r": ["HI", "B-SHORT.en", "HI"]})
    x = StoredXlit({"r": {"words": ["मरीज़", "Pt.", "को"], "names": {}}})
    fe = SpanFrontend(tags, xlit=x, sanitize=False, sense=Fake({"patient": 0}))
    assert fe.render_item("r", "mareez Pt. ko", "hi-en") == "मरीज़ Patient को"


@pytest.mark.parametrize("mode, loads", [("rerank", []), ("top1", ["/local/muril"]), ("none", ["/local/muril"])])
def test_build_frontend_reads_muril_from_the_mlm_given(monkeypatch, mode, loads):
    """RIME_SENSE=l2r: build_frontend's sense ranker shares the reranker's MuRIL under rerank and loads the MLM folder it was given under top1 /
    none (the modes that load no reranker); it never falls back to the hub name when a folder is given (compute nodes are offline)"""
    import sys
    import types

    from frontend.renderer import pipeline

    class StubXlit:                                                   # the reranker's MuRIL is its scorer (None under top1 / none)
        def __init__(self, xlit_dir, mlm=None, device=None):
            self.scorer = "scorer" if mlm else None

    import tagger
    loaded = []
    monkeypatch.setattr(tagger, "load", lambda *a, **k: None)                                                  # no torch, no checkpoint
    monkeypatch.setitem(sys.modules, "frontend.common.xlit_rerank", types.SimpleNamespace(Transliterator=StubXlit))
    monkeypatch.setattr(SenseRanker, "load", classmethod(lambda cls, name, device=None: loaded.append(name) or cls(None)))
    fe = pipeline.build_frontend("ckpt.pt", "xdir", mlm="/local/muril", fallback=False, sense="l2r", xlit=mode)
    assert loaded == loads and fe.sense is not None


# ------------------------------------------------------------------------------------------------------------ real MuRIL
@pytest.fixture(scope="module")
def muril():
    pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    try:
        tok = tr.AutoTokenizer.from_pretrained("google/muril-base-cased", local_files_only=True)
        model = tr.AutoModelForMaskedLM.from_pretrained("google/muril-base-cased", local_files_only=True).eval()
    except OSError:
        pytest.skip("MuRIL not cached")
    from frontend.common.mlm_scorer import MaskedLMScorer
    return SenseRanker(MaskedLMScorer(tok, model))


@pytest.mark.parametrize("text,labels,i,sense", [
    ("Kal subah Dr. Verma ke clinic jaana hai", "HI HI B-TITLE.en B-NAME.en HI EN HI HI", 2, "doctor"),
    ("Ye OTP sirf 30 sec ke liye valid hai", "HI B-LETTERS.en HI B-CARDINAL.en B-SHORT.en HI HI EN HI", 4, "second"),
    ("Project ki cost 500 Cr hai", "EN HI EN B-CARDINAL.en B-SHORT.en HI", 4, "crore"),
    ("Sec 144 lagu hai shehar mein", "B-SHORT.en B-CARDINAL.en HI HI HI HI", 0, "section"),
    ("Sr. No. 5 dekhiye", "B-SHORT.en B-SHORT.en B-CARDINAL.en HI", 0, "serial"),
    ("MG Road St. Mary's church ke paas", "B-LETTERS.en EN B-TITLE.en B-NAME.en EN HI HI", 2, "saint"),
])
def test_real_muril(muril, text, labels, i, sense):
    got = muril.pick(text.split(), labels.split(), "hi-en")
    assert got[i]["sense"] == sense


def test_real_muril_dr_before_a_name_is_doctor(muril):
    """'clinic band hai, Dr. Verma': with dear among Dr's meanings doctor led by only 1.2 nats (no pick, the TITLE reader said
    Doctor); since dear left short_senses.tsv (2 Dec) doctor leads clearly. Either way the reply says Doctor, never Dear"""
    text = "Sharma ji ka clinic band hai, Dr. Verma se mil lijiye"
    got = muril.pick(text.split(), ["B-NAME.en", "HI", "HI", "EN", "HI", "HI", "B-TITLE.en", "B-NAME.en", "HI", "HI", "HI"], "hi-en")
    assert got.get(6, {"sense": "doctor"})["sense"] == "doctor"
