from collections import Counter

import pytest

from dataset_generation.data.pronunciation_editor import build as original
from dataset_generation.data.pronunciation_editor import context_scope as context
from dataset_generation.data.retrieval_research.supervision import read
from frontend.editor.facts import realize
from frontend.experiments.pronunciation_editor.train import (
    dataset_identity,
    validate_inputs,
)


@pytest.mark.parametrize("lang", context.LANGS)
def test_context_role_swap_keeps_words_and_digits_but_changes_required_fact(lang):
    for split, clauses in context.CLAUSES[lang].items():
        for index in range(2*len(clauses)):
            pair = context.pair(804, lang, "context", split, index)
            a, b = pair["original"], pair["mutation"]
            assert context.word_bag(a["text"]) == context.word_bag(b["text"])
            assert a["target_fact"] != b["target_fact"]
            assert {a["target_operation"], b["target_operation"]} == {"DIGITS", "QUANTITY"}
            assert a["text"][slice(*a["target_span"])] == b["text"][slice(*b["target_span"])] == "08041"


def test_extra_zero_has_a_context_dependent_factual_effect_and_realization():
    for kind in ("identifier", "quantity_zero"):
        pair = context.pair(804, "en", kind, "train", 0)
        a, b = pair["original"], pair["mutation"]
        if kind == "identifier":
            assert a["target_fact"]["digits"] == "08041"
            assert b["target_fact"]["digits"] == "008041"
        else:
            assert a["target_fact"] == b["target_fact"] == {"kind": "quantity", "numerator": 8041, "denominator": 1}
        for row in (a, b):
            choices = original.plans(row["text"], row["lang"])
            plan = next(p for p in choices if p["operation"] == row["target_operation"])
            spoken = realize(row["text"], row["lang"], plan)
            assert spoken.startswith(row["text"][:plan["start"]])
            assert spoken.endswith(row["text"][plan["end"]:])


def test_context_build_splits_templates_stems_and_balances_original_roles(tmp_path):
    source = tmp_path/"original"
    original.build(source, 1, 1, 1)
    out = tmp_path/"context"
    manifest = context.build(out, source)
    excluded, _ = context.excluded_stems(source)
    all_stems, all_templates = set(), set()
    splits = {}
    for split in ("train", "validation", "confirmation"):
        pairs = read(out/(split+".pairs.jsonl"))
        splits[split] = pairs
        assert len(pairs) == manifest["files"][split]["pairs"]
        stems = {int(p["original"]["stem_id"]) for p in pairs}
        templates = {p["original"]["context_template"] for p in pairs}
        assert not stems & (all_stems | excluded)
        assert not templates & all_templates
        all_stems |= stems; all_templates |= templates
        for template in templates:
            roles = Counter(p["original"]["target_operation"] for p in pairs
                            if p["original"]["context_template"] == template)
            assert roles["DIGITS"] == roles["QUANTITY"]
    validate_inputs(splits["train"], splits["validation"])
    assert dataset_identity(splits["train"], splits["validation"]) == context.VERSION
    with pytest.raises(ValueError, match="construction version"):
        dataset_identity(splits["train"], read(source/"validation.pairs.jsonl"))
    with pytest.raises(ValueError, match="immutable"):
        context.build(out, source)
