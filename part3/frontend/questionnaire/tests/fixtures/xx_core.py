"""TEST FIXTURE, NOT A REAL LANGUAGE: the number core of the made-up language "xx" (see xx_fixture.py).

Only 0-99 and the digit words; built by the shared reader (frontend/questionnaire/core_engine.py) from the fixture's own tables."""
from __future__ import annotations

from frontend.questionnaire import core_engine as _engine
from frontend.questionnaire.tests.fixtures.xx_words import xw

T = {"num": {str(i): xw(f"num:{i}") for i in range(100)}, "group": {}, "comb": {}, "rule": {}, "followed": "final", "half": {},
     "half_rule": None, "quarter": None, "three_quarter": None, "ordinal": {}, "ord_rule": None, "point": xw("point"),
     "decimal": "digits", "code": "xx"}
_E = _engine.build(T)
SCALES, NUM = _E["SCALES"], _E["NUM"]
cardinal, digits, quantity, ordinal = _E["cardinal"], _E["digits"], _E["quantity"], _E["ordinal"]
