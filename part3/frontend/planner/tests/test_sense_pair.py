"""The six-scorer short-form chooser (frontend/planner/sense_pair.py): the mix (mean of per-part log-probabilities over the form's
meanings), the rule against the rules' reading (left as written: the mix's meaning; read: only over the margin and only when it
differs), the spelling written, the rules' meaning off the trace, and the seam in SpanFrontend. Fake scorers give fixed
scores; hand-written contexts, not dev rows. No weights are loaded."""
import math

import pytest

from frontend.planner.sense_mlm import rules_sense
from frontend.planner.sense_pair import SensePair, check_dir
from frontend.renderer.pipeline import SpanFrontend, StoredTags


class FakePart:
    """scores each meaning (and spelling) of every form with fixed numbers; unknown meanings get -10"""

    def __init__(self, by: dict[str, float], spell: dict[str, float] | None = None):
        self.by, self.spell = by, spell or {}

    def scores(self, views):
        return [({c["sense"]: self.by.get(c["sense"], -10.0) for c in v["cands"]},
                 {c["word"].lower(): self.spell.get(c["word"].lower(), -10.0) for c in v["cands"]} if self.spell else {}) for v in views]


def ranker(*parts, margin=0.6):
    return SensePair(list(parts), margin)


def trace_saying(text, i=0, j=1):
    return {"rendered": [dict(i=i, j=j, text=text)]}


def test_mix_is_the_mean_log_probability():
    a, b = FakePart({"doctor": 2.0, "drive": 0.0}), FakePart({"doctor": 0.0, "drive": 1.0})
    words, labels = "Dr. Mehta se milo".split(), "B-TITLE.en B-NAME.hi HI HI".split()
    got = ranker(a, b).pick(words, labels, "hi-en")
    lse = lambda xs: math.log(sum(math.exp(x) for x in xs))     # Dr's meanings: doctor, debit, drive (short_senses.tsv)
    doc = ((2 - lse([2, -10, 0])) + (0 - lse([0, -10, 1]))) / 2
    drive = ((0 - lse([2, -10, 0])) + (1 - lse([0, -10, 1]))) / 2
    assert got == {0: dict(word="Doctor", sense="doctor", margin=round(doc - drive, 2), written="Dr.", rules=None)}


def test_dr_is_never_read_as_dear():
    """2 Dec: "Dear" is no meaning of Dr. any more (L12-large read "Dr. Surya" as "Dear Surya"); a part that prefers it cannot pick it"""
    from frontend.planner.sense_mlm import families
    assert "dear" not in families()["dr"]
    got = ranker(FakePart({"dear": 50.0, "doctor": 1.0}), margin=0.0).pick("Dr. Mehta se milo".split(), "B-TITLE.en B-NAME.hi HI HI".split(), "hi-en")
    assert got[0]["sense"] == "doctor"


@pytest.mark.parametrize("said,margin_wins,want", [
    ("Pt", False, "Patient"),            # the rules left it as written: the mix's meaning, whatever the margin
    ("P T", False, "Patient"),           # letters said one by one are the written form too
    ("Point", False, None),              # the rules read it: under the margin their meaning stands
    ("Point", True, "Patient"),          # ... over the margin the mix's meaning is written
    ("Patient", True, None),             # the same meaning as the rules': nothing to write
    ("pee tee jee", True, "Patient"),    # said as no meaning of the table ('other'): over the margin
])
def test_rule_against_the_rules(said, margin_wins, want):
    part = FakePart({"patient": 0.0, "point": -5.0 if margin_wins else -0.1, "pandit": -10.0})
    words, labels = "Pt. ko bukhar".split(), "B-SHORT.en HI HI".split()
    got = ranker(part).pick(words, labels, "hi-en", trace=trace_saying(said))
    assert (got[0]["word"] if got else None) == want


def test_no_trace_writes_the_mix_meaning():
    part = FakePart({"patient": 0.0, "point": -0.1})
    assert ranker(part).pick("Pt. ko bukhar".split(), "B-SHORT.en HI HI".split())[0]["sense"] == "patient"


def test_d13_decision_is_the_rules_meaning():
    tr = {"plan": dict(decisions=[dict(at=4, decision="D13", meaning="debit")], src=list(range(8))),
          "rendered": [dict(i=4, j=5, text="debit")]}
    words = "Sep ki statement mein Dr entry sahi hai".split()
    labels = "HI HI EN HI B-SHORT.en EN HI HI".split()
    assert rules_sense(tr, 4, words[4]) == "debit"
    assert ranker(FakePart({"doctor": 0.0, "debit": -0.3})).pick(words, labels, "hi-en", trace=tr) == {}
    assert ranker(FakePart({"doctor": 0.0, "debit": -3.0})).pick(words, labels, "hi-en", trace=tr)[4]["rules"] == "debit"


def test_rules_sense_reads_the_trace():
    words = "Dr. Mehta Dr ko Sr. No. Col".split()
    tr = {"rendered": [dict(i=0, j=1, text="Doctor"), dict(i=2, j=3, text="D R"), dict(i=4, j=6, text="Serial number"),
                       dict(i=6, j=7, text="सी ओ एल")]}
    assert rules_sense(tr, 0, words[0]) == "doctor"
    assert rules_sense(tr, 2, words[2]) is None
    assert rules_sense(tr, 4, words[4]) == "serial"
    assert rules_sense(tr, 6, words[6]) == "other"
    tr["plan"] = dict(decisions=[], src=[0, 1, 3, 4, 5, 6])          # the planner moved word 2
    assert rules_sense(tr, 2, words[2]) == "other"
    assert rules_sense(tr, 6, words[6]) == "serial"                 # word 6 is the plan's word 5: inside the Serial number span


def test_spelling_and_shape():
    pair_part = FakePart({"second": 0.0, "section": -5.0}, spell={"second": -1.0, "seconds": 0.0, "section": -5.0})
    got = ranker(pair_part).pick("30 secs ruko".split(), "B-CARDINAL.en B-SHORT.en HI".split(), "hi-en")
    assert got[1]["word"] == "seconds"
    got = ranker(FakePart({"colonel": 0.0})).pick("baat karo Col.".split(), "HI HI B-TITLE.en".split(), "hi-en")
    assert got[2]["word"] == "Colonel."                             # the reply's last word keeps its full stop
    got = ranker(FakePart({"section": 0.0})).pick("(Sec. 144) lagu hai".split(), "B-SHORT.en B-CARDINAL.en HI HI".split())
    assert got[0]["word"] == "(Section"


def test_tagger_guard():
    part = FakePart({"doctor": 0.0})
    assert ranker(part).pick("Dr ko dikhao".split(), "EN HI HI".split()) == {}             # a plain word: the tagger's call
    assert ranker(part).pick("Dr.Mehta se milo".split(), "B-TITLE.en HI HI".split()) == {}  # not one form


def test_span_frontend_seam():
    labs = "B-SHORT.en HI HI".split()
    sp = ranker(FakePart({"patient": 0.0, "point": -0.1}))
    fe = SpanFrontend(StoredTags({0: labs}), None, sanitize=False, sense=sp)
    tr = {}
    assert fe("Pt. ko bukhar", "hi-en", trace=tr) == "Patient ko bukhar"
    assert tr["sense"][0]["sense"] == "patient" and tr["sense"][0]["rules"] is None
    m = fe.meta()["sense"]
    assert (m["system"], m["forms"], m["left"], m["picked"], m["over_rules"]) == ("pair", 1, 1, 1, 0)


def test_missing_weights_fail_before_loading(tmp_path, monkeypatch):
    monkeypatch.setenv("SENSE_PAIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="SENSE_PAIR"):
        check_dir()
    from frontend.renderer import pipeline
    with pytest.raises(FileNotFoundError, match="SENSE_PAIR"):
        pipeline.build_frontend("no_such_ckpt.pt", None, fallback=False, sense="pair")


def test_missing_lora_weights_name_their_variable(tmp_path, monkeypatch):
    monkeypatch.setenv("SENSE_LORA", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="SENSE_LORA"):
        check_dir(kind="lora")
    from frontend.renderer import pipeline
    with pytest.raises(FileNotFoundError, match="SENSE_LORA"):
        pipeline.build_frontend("no_such_ckpt.pt", None, fallback=False, sense="lora")


# ------------------------------------------------------------------------------- LoRA folder (tiny random BERT, CPU)
def _tiny_lora_folder(root, n_span=2, n_pair=2):
    """a weights folder as ``RIME_SENSE=lora`` reads it: ``base/`` (a tiny BERT + tokenizer), one peft adapter + ``heads.pt``
    per part, ``manifest.json``"""
    import json

    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    tr = pytest.importorskip("transformers")
    from frontend.planner.sense_mlm import families
    chars = sorted({c for fam in families().values() for sps in fam.values() for sp in sps for c in sp.lower() + sp.upper()}
                   | set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.\"'"))
    vocab = root / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + chars + [f"##{c}" for c in chars]) + "\n")
    tok = tr.BertTokenizerFast(str(vocab), do_lower_case=False)
    torch.manual_seed(4)
    cfg = tr.BertConfig(vocab_size=tok.vocab_size, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64)
    tr.BertModel(cfg, add_pooling_layer=False).save_pretrained(root / "base")
    tok.save_pretrained(root / "base")
    senses = sorted({s for fam in families().values() for s in fam})
    parts = []
    for k in range(n_span + n_pair):
        arch = "span" if k < n_span else "pair"
        d = root / f"{arch}_r{k}"
        lcfg = peft.LoraConfig(r=4, lora_alpha=8, lora_dropout=0.1, target_modules=["query", "key", "value", "dense"])
        m = peft.get_peft_model(tr.BertModel.from_pretrained(root / "base", add_pooling_layer=False), lcfg)
        with torch.no_grad():                                    # LoRA B starts at zero: give every adapter its own weights
            for n, p in m.named_parameters():
                if "lora_" in n:
                    p.normal_(0, 0.5)
        m.save_pretrained(d)
        tok.save_pretrained(d)
        if arch == "span":
            st = dict(arch="span", pool="span", mask_form=True, senses=senses, proto=torch.randn(len(senses), 32),
                      log_scale=torch.tensor(2.0))
        else:
            st = dict(arch="pair", head={"weight": torch.randn(1, 32), "bias": torch.randn(1)}, log_scale=torch.tensor(2.0))
        torch.save(st, d / "heads.pt")
        parts.append(dict(dir=d.name, head="proto" if arch == "span" else "cls", mark=arch == "pair"))
    (root / "manifest.json").write_text(json.dumps(dict(margin=1.0, base="base", parts=parts)))
    return parts


def test_lora_parts_score_as_each_adapter_alone(tmp_path):
    """one base carrying every adapter's update (stacked) scores each part as peft does with that adapter alone on a fresh
    base (the study's chooser.Part), part by part in any order and in the grouped forward ``read`` runs"""
    parts = _tiny_lora_folder(tmp_path)
    from peft import PeftModel
    from transformers import AutoModel

    from frontend.planner.sense_mlm import _target
    from frontend.planner.sense_pair import _Part, _view
    sp = SensePair.load(tmp_path, device="cpu", kind="lora")
    assert sp.system == "lora" and len(sp.parts) == 4 and len({id(p.bert) for p in sp.parts}) == 1
    assert sp.groups == [slice(0, 2), slice(2, 4)]                          # span parts, pair parts: one forward each
    words, labels = "kal Dr. Mehta se milo aur Pt. ko dekho".split(), "HI B-TITLE.en B-NAME.hi HI HI HI B-SHORT.en HI HI".split()
    views = [_view(words, i, _target(words, labels, i)) for i in (1, 6)]
    shared = [p.scores(views) for p in reversed(sp.parts)][::-1]          # run in the other order: the switch must hold
    grouped = sp._each(views)
    for spec, got, together in zip(parts, shared, grouped):
        alone = PeftModel.from_pretrained(AutoModel.from_pretrained(tmp_path / "base", add_pooling_layer=False),
                                          tmp_path / spec["dir"]).eval()
        want = _Part(tmp_path / spec["dir"], spec["head"], spec["mark"], bert=alone).to("cpu").scores(views)
        for run in (got, together):
            for (g, gs), (w, ws) in zip(run, want):
                assert g.keys() == w.keys() and all(abs(g[s] - w[s]) < 1e-5 for s in g), (spec, g, w)
                assert gs.keys() == ws.keys() and all(abs(gs[s] - ws[s]) < 1e-5 for s in gs), (spec, gs, ws)
    first = [p.scores(views) for p in sp.parts]
    assert first != [p.scores(views) for p in sp.parts[:1]] * 4                # the adapters differ: the switch matters
    picks = sp.pick(words, labels, "hi-en")
    assert set(picks) == {1, 6} and sp.summary()["system"] == "lora"


# ------------------------------------------------------------------------------- the 2 Dec review of L12's wiring (anonymised)
def test_label_repairs_are_not_the_rules_meaning():
    """a D19-D27 label repair keeps the word: the reading over it is the rules' meaning, and a D13 after it still counts"""
    words = "Aap St. ko jao".split()
    tr = {"plan": dict(decisions=[dict(at=1, decision="D19", meaning="SHORT"), dict(at=1, decision="D13", meaning="street")],
                       src=list(range(4))), "rendered": [dict(i=1, j=2, text="Street")]}
    assert rules_sense(tr, 1, words[1]) == "street"
    tr["plan"]["decisions"] = [dict(at=1, decision="D19", meaning="SHORT")]
    assert rules_sense(tr, 1, words[1]) == "street"                 # the span says Street
    tr["rendered"] = [dict(i=1, j=2, text="St")]
    assert rules_sense(tr, 1, words[1]) is None                     # left as written: the mix's meaning, whatever the margin
    tr["plan"]["decisions"] = [dict(at=1, decision="D14", meaning="model")]
    assert rules_sense(tr, 1, words[1]) == "other"                  # another decision rewrote the word


@pytest.mark.parametrize("text,labels,by,i,want", [
    ("Drs. Mehta aur Shah", "B-TITLE.en B-NAME.hi HI B-NAME.hi", {"doctor": 0.0}, 0, "Doctors"),     # a plural form
    ("Dr.-ko dikhao", "B-SHORT.en HI", {"doctor": 0.0}, 0, "Doctor-ko"),                          # one word slot: the ending stays glued
    ("500 Cr-ஐ கட்டுங்க", "B-CARDINAL.en B-SHORT.en TA", {"crore": 0.0}, 1, "Crore-ஐ"),          # a native ending stays glued
])
def test_write_back_shapes(text, labels, by, i, want):
    assert ranker(FakePart(by)).pick(text.split(), labels.split())[i]["word"] == want


class IndexedPart(FakePart):
    """a span part that knows the meanings its head was trained on (heads.pt ``senses``)"""
    def __init__(self, by, senses):
        super().__init__(by)
        self.index = {s: k for k, s in enumerate(senses)}


def test_a_meaning_the_heads_do_not_know_leaves_the_form_to_the_rules():
    sp = ranker(IndexedPart({"doctor": 0.0, "debit": -1.0}, ["doctor", "dear"]))   # debit, drive, ... missing from the heads
    assert sp.pick("Dr entry ₹500".split(), "B-SHORT.en EN B-MONEY.en".split()) == {}
    assert sp.summary()["unknown"] == 1


def test_many_forms_are_read_in_chunks():
    from frontend.planner import sense_pair
    seen = []

    class Counting(FakePart):
        def scores(self, views):
            seen.append(len(views))
            return super().scores(views)
    n = 2 * sense_pair.CHUNK + 3
    words, labels = ["Dr."] * n, ["B-TITLE.en"] * n
    got = ranker(Counting({"doctor": 0.0})).pick(words, labels)
    assert len(got) == n and max(seen) <= sense_pair.CHUNK and sum(seen) == n
