from collections import Counter, defaultdict
from copy import deepcopy

import pytest

from dataset_generation.data.pronunciation_editor.context_order import (
    grouped,
    pair_views,
)
from dataset_generation.data.pronunciation_editor.context_scope import (
    CLAUSES,
    KINDS,
    ROLES,
    pair,
)
from frontend.editor.facts import transform_operation, transform_record
from frontend.experiments.pronunciation_editor.train import capped, validate_inputs


def test_all_development_clauses_balance_order_and_preserve_semantic_mutations():
    splits = {}
    stem = 401
    for split in ("train", "validation"):
        pairs = []
        positions = defaultdict(Counter)
        for lang in ROLES:
            for kind in KINDS:
                for index in range(2*len(CLAUSES[lang][split])):
                    parent = pair(stem, lang, kind, split, index)
                    stem += 1
                    views = pair_views(parent)
                    pairs.extend(views)
                    for view in views:
                        a, b = view["original"], view["mutation"]
                        assert transform_record(a["target_fact"], view["relation"]) == b["target_fact"]
                        assert transform_operation(a["target_operation"], view["relation"]) == b["target_operation"]
                        for side in ("original", "mutation"):
                            r = view[side]
                            roles = ROLES[lang] if r["target_operation"] == "DIGITS" else ROLES[lang][::-1]
                            first = r["text"].index(roles[0]) < r["text"].index(roles[1])
                            positions[(r["base_context_template"], kind)][first] += 1
                            if r["context_order"] == "as_written":
                                assert r["text"] == parent[side]["text"]
                                assert r["target_span"] == parent[side]["target_span"]
        assert all(c[True] == c[False] for c in positions.values())
        assert len(grouped(pairs))*2 == len(pairs)
        splits[split] = pairs
    validate_inputs(splits["train"], splits["validation"])
    cap = capped(splits["train"], 1)
    assert len(cap) == 30 and len(grouped(cap)) == 15
    assert cap == capped(splits["train"], 1)


def test_incomplete_or_changed_parent_views_and_confirmation_are_rejected():
    p = pair(401, "en", "context", "validation", 0)
    views = pair_views(p)
    with pytest.raises(ValueError, match="both order views"):
        grouped(views[:1])
    changed = deepcopy(views)
    changed[1]["mutation"]["target_fact"]["numerator"] = 99
    with pytest.raises(ValueError, match="changed parent"):
        grouped(changed)
    with pytest.raises(ValueError, match="only exposed"):
        pair_views(pair(402, "en", "context", "confirmation", 0))
    p["original"]["text"] += " changed"
    with pytest.raises(ValueError, match="frozen clause"):
        pair_views(p)
