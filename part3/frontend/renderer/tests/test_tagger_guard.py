"""The tagger guard on short forms: a word the tagger left plain is the tagger's call that it is a word, so only the
short-form rows that are no word of their own (short_forms.tsv ``on = plain``: govt, a/c, chat spellings) rewrite it. A
short form with several meanings (Dr, St, min, CC), a ``tag`` row (tab, ref, cod) and a weekday are read only when the
tagger tagged them; a weekday only as DATETIME; LETTERS keep their letters unless the form carries its dot (MG St.).
Labels are given by hand (the tagger is not loaded); no transliterator, so plain Hindi words stay in Latin."""
import pytest

from frontend.renderer.pipeline import SpanFrontend


class Labels:
    """the tag seam (tagger/__init__.py) with fixed labels"""
    def __init__(self, labs): self.labs = labs
    def decode(self, word_lists, pairs, ids=None): return [{"labels": self.labs} for _ in word_lists]


CASES = [
    # WC-62 (balance:hi-en:0202): romanised Hindi "sun" (hear) left plain is not Sunday
    ("Sun liya? Aapki car ki servicing & oil change ho gaya hai.", "EN HI HI HI HI HI HI HI HI HI HI HI", "hi-en",
     "Sun liya? Aapki car ki servicing और oil change ho gaya hai।"),
    ("Sun liya?", "HI HI", "hi-en", "Sun liya?"),
    ("naan Sun pannen", "TA EN TA", "ta-en", "naan Sun pannen"),
    # a weekday is a day only when tagged DATETIME
    ("Sun ko delivery", "B-SHORT.en HI EN", "hi-en", "Sun ko delivery"),
    ("Mon-Fri open hai", "B-SHORT.en EN HI", "hi-en", "Mon-Fri open hai"),
    ("Sun ko delivery", "B-DATETIME.en HI EN", "hi-en", "Sunday ko delivery"),
    # plain words that a tag row or a short_sense form also spells
    ("tab tak ruko", "HI HI HI", "hi-en", "tab tak ruko"),
    ("tab tak ruko", "EN HI HI", "hi-en", "tab tak ruko"),
    ("cod bhej do", "EN HI HI", "hi-en", "cod bhej do"),
    ("ref dekh lo", "EN HI HI", "hi-en", "ref dekh lo"),
    ("dr lag raha hai", "HI HI HI HI", "hi-en", "dr lag raha hai"),
    ("Dr ko dikhao", "EN HI HI", "hi-en", "Dr ko dikhao"),
    ("cc kar do", "EN HI HI", "hi-en", "cc kar do"),
    ("min ruko", "EN HI", "hi-en", "min ruko"),
    ("Rohtak Dt. mandi", "B-NAME.en EN EN", "hi-en", "Rohtak Dt. mandi"),
    ("₹500 Dr entry", "B-MONEY.en EN EN", "hi-en", "five hundred rupees Dr entry"),
    ("ur ghar kahan hai", "HI HI HI HI", "hi-en", "ur ghar kahan hai"),          # an English chat row never reads a hi word
    # WC-58: No. is a number only before a number, "of" or after an ID word
    ("No. I don't think so", "EN EN EN EN EN", "hi-en", "No. I don't think so"),
    # LETTERS: the letters hold; a dotted form is read by its sense
    ("ST category ke liye", "B-LETTERS.en EN HI HI", "hi-en", "S T category ke liye"),
    ("CC camera laga do", "B-LETTERS.en EN HI HI", "hi-en", "C C camera laga do"),
    ("DR site ready hai", "B-LETTERS.en EN HI HI", "hi-en", "D R site ready hai"),
    ("MIN value", "B-LETTERS.en EN", "hi-en", "M I N value"),
    ("MG St. pe aao", "B-LETTERS.en I-LETTERS.en HI HI", "hi-en", "M G Street pe aao"),
    # what still expands: plain rows, tagged short forms, a dotted title before a name
    ("govt ne kaha", "EN HI HI", "hi-en", "government ne kaha"),
    ("kr do", "HI HI", "hi-en", "kar do"),
    ("tab tak ruko", "B-SHORT.en HI HI", "hi-en", "tablet tak ruko"),
    ("min balance rakho", "B-SHORT.en EN HI", "hi-en", "minimum balance rakho"),
    ("Rohtak Dt. mandi", "B-NAME.en B-SHORT.en EN", "hi-en", "Rohtak District mandi"),
    ("₹500 Dr entry", "B-MONEY.en B-SHORT.en EN", "hi-en", "five hundred rupees debit entry"),
    ("Dr. Mehta se milo", "HI B-NAME.hi HI HI", "hi-en", "Doctor मेहता se milo"),
    # proposed_abbreviations.csv (30 Nov): every new row and sense is behind the tagger
    ("Jan hai to jahan hai", "HI HI HI HI HI", "hi-en", "Jan hai to jahan hai"),
    ("co bhej do", "EN HI HI", "hi-en", "co bhej do"),
    ("sec ruko", "EN HI", "hi-en", "sec ruko"),
    ("Col mat karo", "EN HI HI", "hi-en", "Col mat karo"),
    ("Rs kitne", "EN HI", "hi-en", "Rs kitne"),
    ("Guj se aaya", "EN HI HI", "hi-en", "Guj se aaya"),
    ("Fr. Jerome aaye", "EN B-NAME.en HI", "hi-en", "Fr. Jerome aaye"),
    ("Insurance Co. Ltd. se baat karo", "EN B-SHORT.en B-SHORT.en HI HI HI", "hi-en", "Insurance Company Limited se baat karo"),
    ("Art. 370 hata", "B-SHORT.en B-CARDINAL.en HI", "hi-en", "Article three hundred seventy hata"),
    ("Jan Dhan account", "B-SHORT.en EN EN", "hi-en", "Jan Dhan account"),
    ("12 Nov ko aana", "B-CARDINAL.en B-SHORT.en HI HI", "hi-en", "twelve November ko aana"),
    ("Md. Shami ne wicket liya", "B-TITLE.en B-NAME.en HI HI HI", "hi-en", "Mohammad Shami ne wicket liya"),
    # wkt is a wicket on a scorecard (the keeper is wk); conc. has no one reading (concentrate, concession, concentrated)
    ("India 5 wkt se jeeta", "EN B-CARDINAL.en B-SHORT.en HI HI", "hi-en", "India five wicket se jeeta"),
    ("senior citizen conc. milega", "EN EN B-SHORT.en HI", "hi-en", "senior citizen conc milega"),
    ("Maj. Gen. Singh", "B-TITLE.en I-TITLE.en B-NAME.en", "hi-en", "Major General सिंह"),
    ("Hon'ble Supreme Court", "B-TITLE.en EN EN", "hi-en", "Honourable Supreme Court"),
    ("pt. ko bukhar", "B-SHORT.en HI HI", "hi-en", "pt ko bukhar"),
    ("21 st century", "B-CARDINAL.en B-SHORT.en EN", "hi-en", "twenty one st century"),
    ("SEC ne fine lagaya", "B-SHORT.en HI HI HI", "hi-en", "S E C ne fine lagaya"),
]


@pytest.mark.parametrize("text,labels,pair,want", CASES, ids=[f"{c[0]}|{c[1]}" for c in CASES])
def test_guard(text, labels, pair, want):
    labs = labels.split()
    fe = SpanFrontend(Labels(labs), None, sanitize=False)
    assert fe(text, pair) == want
