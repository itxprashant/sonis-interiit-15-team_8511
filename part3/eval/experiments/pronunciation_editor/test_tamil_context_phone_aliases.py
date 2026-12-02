from frontend.common.reading.pipeline import detag

from eval.experiments.pronunciation_editor.tamil_context_phone_aliases import (
    alias_verdict,
    keypad_alias_at,
)
from frontend.experiments.pronunciation_editor.tamil_full_frontend import rejoin


def test_phone_number_anchor_requires_written_redundancy():
    for source, expect in (("555-019-CODE (2633)", "CODE"), ("555-019-CODE (2634)", None),
                           ("Dataset CODE (2633)", None), ("555-019-CODE: 2633", None)):
        a = source.index("263")
        assert keypad_alias_at(source, a, a+4) == expect


def test_alias_audit_scores_final_speech_input():
    source = "555-019-CODE (2633)"
    a = source.index("2633")
    target = {"bounds": [a,a+4], "role": "ID", "digits": "2633"}
    # The unexpanded grouped trace still has the digits. The final sweep
    # reads them as a quantity; that is what the speech model receives.
    grouped = {"start": 0,"end": len(source),"kind": "ID","part": ["en","555 019 C O D E 2633)",False]}
    out = {"items": [grouped], "plain": detag(rejoin([grouped]))}
    assert alias_verdict(source, out, target, "CODE") == ("opposite_role", "two thousand six hundred thirty three")
    # A second copy of the spelled cue in final text is not evidence for
    # this source offset. A failed alignment must remain unresolved.
    ambiguous = {"items": [grouped], "plain": out["plain"] + " C O D E two six three three)"}
    assert alias_verdict(source, ambiguous, target, "CODE") == ("unresolved_alignment", None)
