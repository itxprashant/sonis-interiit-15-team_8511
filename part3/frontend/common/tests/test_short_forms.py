"""short forms (``frontend.common.short_forms``), the table ``frontend/data/short_forms.tsv``: the plain rows on words the
tagger left plain, every row on words it tagged a short form (the tagger guard, column ``on``)"""
import pytest

from frontend.common.short_forms import expand, expand_all, load

CASES = [
    ("A/c no. 123456 hai", "en en en hi", "Account number 123456 hai"),
    ("mera mobile no 9876543210 hai", "hi en en en hi", "mera mobile number 9876543210 hai"),
    ("No. I don't think so", "en en en en en", "No. I don't think so"),          # WC-58: no number after it
    ("No. of seats kitni hai", "en en en hi hi", "Number of seats kitni hai"),
    ("no of course not", "en en en en", "no of course not"),
    ("Policy No: 12345", "en en en", "Policy Number: 12345"),
    ("no problem bro", "en en en", "no problem bro"),
    ("Bhai 4 bajgaye yr", "hi hi hi hi", "Bhai 4 bajgaye yaar"),
    ("this yr was good", "en en en en", "this yr was good"),                  # en "yr" is not in the table
    ("pls send the docs , thnx.", "en en en en en en", "please send the docs , thanks."),   # docs: a tag row
    ("Govt. ne kya kiya", "en hi hi hi", "Government ne kya kiya"),
    ("Tata Sons Pvt. Ltd.", "en en en en", "Tata Sons Private Limited."),
    ("Rate 7% p.a. hai", "en en en hi", "Rate 7% per annum hai"),
    ("reference no... 99", "en en en", "reference number... 99"),
    ("kya kr rha h tu", "hi hi hi hi hi", "kya kar raha h tu"),               # single letters stay
    ("aprm knjm late", "ta ta en", "apram konjam late"),
    ("(govt)", "en", "(government)"),
    ("kuch bhi nhi. अरे यार", "hi hi hi hi hi", "kuch bhi nahi. अरे यार"),      # chat spelling keeps its full stop
    ("big prblm. my demat", "en en en en en", "big problem. my demat"),
    # words of their own that a tag row also spells: a plain word stays as written
    ("tab tak ruko", "en hi hi", "tab tak ruko"),
    ("ref dekh lo", "en hi hi", "ref dekh lo"),
    ("cod fish fry", "en en en", "cod fish fry"),
    ("ext wala number", "en hi en", "ext wala number"),
]


@pytest.mark.parametrize("text,langs,want", CASES, ids=[c[0] for c in CASES])
def test_expand_all(text, langs, want):
    t = text.split()
    assert " ".join(expand_all(t, ["PLAIN"] * len(t), langs.split())) == want


def test_non_plain_untouched():
    toks = ["Mr.", "Sharma", "ka", "a/c"]
    assert expand_all(toks, ["ABBREVIATION", "NAME", "PLAIN", "PLAIN"], ["en", "hi", "hi", "en"])[0] == "Mr."


@pytest.mark.parametrize("text,i,want", [
    ("tab tak ruko", 0, "tablet"),               # the tagger called it a short form: every row
    ("Dr. ne cod bheja", 2, "cash on delivery"),
])
def test_tagged_reads_every_row(text, i, want):
    assert expand(text.split(), i, "en") == want


def test_every_row_is_guarded():
    exact, family = load()
    rows = list(exact.values()) + [f[2:] for f in family]
    assert all(r[-1] in ("tag", "plain") for r in rows)
    assert exact[("tab", "en")][-1] == "tag" and exact[("govt", "en")][-1] == "plain"
