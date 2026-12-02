import functools
import operator
from collections import Counter

from dataset_generation.data.pronunciation_editor.context_scope import CLAUSES as OLD
from dataset_generation.data.pronunciation_editor.context_scope import KINDS, word_bag
from dataset_generation.data.pronunciation_editor.fresh_context import (
    CLAUSES,
    fresh_pair,
)
from frontend.editor.facts import transform_record


def test_fresh_clauses_are_separate_and_both_roles_are_balanced_in_every_block():
    for lang, clauses in CLAUSES.items():
        assert not set(clauses) & set(functools.reduce(operator.iadd, (list(v) for v in OLD[lang].values()), []))
        roles = {i: Counter() for i in range(4)}
        for kind in KINDS:
            for index in range(24):
                p = fresh_pair(600+index, lang, kind, index)
                a, b = p["original"], p["mutation"]
                roles[index % 4][a["target_operation"]] += 1
                assert transform_record(a["target_fact"], p["relation"]) == b["target_fact"]
                if kind == "context":
                    assert word_bag(a["text"]) == word_bag(b["text"])
        for count in roles.values():
            assert count["DIGITS"] == count["QUANTITY"] == 15
