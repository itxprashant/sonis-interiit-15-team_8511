import json
from collections import Counter
from copy import deepcopy

import pytest

from dataset_generation.data.pronunciation_editor import group_confirmation as gc
from dataset_generation.data.retrieval_research.supervision import write
from eval.experiments.pronunciation_editor.report import rule_pick
from frontend.editor.facts import plans, realize, transform_operation, transform_record
from frontend.experiments.pronunciation_editor.nearest_context import choose as nearest
from frontend.experiments.pronunciation_editor.positional_context import (
    choose as positional,
)


def test_new_cohorts_have_exact_relations_groups_and_no_numeral_overlap():
    cohorts, balance, rejects = gc.construct(set())
    assert {k: len(v) for k, v in cohorts.items()} == {"numeric": 360, "context": 360}
    seen = set()
    for pairs in cohorts.values():
        for pair in pairs:
            left, right = pair["original"], pair["mutation"]
            assert transform_record(left["target_fact"], pair["relation"]) == right["target_fact"]
            assert transform_operation(left["target_operation"], pair["relation"]) == right["target_operation"]
            marks = {gc.fingerprint(r["text"]) for r in (left, right)}
            assert not (marks & seen)
            seen.update(marks)
            for r in (left, right):
                good = [p for p in plans(r["text"], r["lang"]) if p["fact"] == r["target_fact"]
                        and p["operation"] == r["target_operation"]
                        and [p["start"], p["end"]] == r["target_span"]]
                assert good
                start, end = r["target_span"]
                for style in ("literal", "expanded"):
                    rendered = realize(r["text"], r["lang"], good[0], style=style)
                    assert rendered.startswith(r["text"][:start])
                    assert rendered.endswith(r["text"][end:])
    assert balance["all"] == {"rows": 720, "first": 360, "last": 360, "nearest": 360}
    assert all(r["reason"] == "numeral_family_collision" for r in rejects)


def test_exact_existing_cue_controls_are_balanced_by_language_and_role_swaps():
    pairs = gc.construct(set())[0]["context"]
    counts = {lang: Counter() for lang in gc.LANGS}
    for pair in pairs:
        a, b = pair["original"], pair["mutation"]
        if pair["relation"]["kind"] == "context":
            assert Counter(a["text"].split()) == Counter(b["text"].split())
        for r in (a, b):
            gold = r["target_operation"]
            counts[r["lang"]]["first"] += positional(r, "first")["operation"] == gold
            counts[r["lang"]]["last"] += positional(r, "last")["operation"] == gold
            counts[r["lang"]]["nearest"] += nearest(r, rule_pick(r))["operation"] == gold
    assert all(c == Counter(first=120, last=120, nearest=120) for c in counts.values())
    damaged = deepcopy(pairs)
    damaged[0]["original"]["nearest_cue_correct"] = True
    with pytest.raises(ValueError, match="declared positional balance"):
        gc.cue_audit(damaged)


def test_money_layouts_cross_all_currencies_and_grouped_numbers_are_grouped():
    for lang in gc.LANGS:
        formats = {}
        for i in range(24):
            pair = gc.numeric_pair(512346+i, lang, "money", i)
            r = pair["original"]
            formats.setdefault(r["format"], set()).add(r["target_fact"]["currency"])
            if "western" in r["format"] or "indian" in r["format"]:
                surface = r["text"][slice(*r["target_span"])]
                assert "," in surface
            assert pair["mutation"]["target_fact"]["currency"] == r["target_fact"]["currency"]
        assert len(formats) == 6
        assert all(currencies == {"INR", "USD", "EUR", "GBP"} for currencies in formats.values())
    for value, suffix in ((500001, "st"), (500002, "nd"), (500003, "rd"),
                          (500011, "th"), (500012, "th"), (500013, "th")):
        r = gc.numeric_pair(value, "en", "ordinal", 0)["original"]
        assert r["text"][slice(*r["target_span"])] == str(value)+suffix


def test_exclusion_is_deterministic_and_preserves_identifier_zeros():
    first = gc.construct(set())[0]
    excluded = {gc.fingerprint(first["numeric"][0]["original"]["text"])}
    a = gc.construct(excluded)
    assert a == gc.construct(excluded)
    assert a[2] and a[2][0]["reason"] == "numeral_family_collision"
    for pairs in a[0].values():
        for pair in pairs:
            assert all(gc.fingerprint(pair[s]["text"]) not in excluded for s in ("original", "mutation"))
    p = gc.numeric_pair(500804, "hi", "identifier", 1)
    assert p["original"]["target_fact"]["digits"] == "0500804"
    assert p["mutation"]["target_fact"]["digits"] == "00500804"
    assert gc.fingerprint(p["original"]["text"]) == gc.fingerprint(p["mutation"]["text"]) == "500804"


def fake_freeze(directory, monkeypatch):
    directory.mkdir()
    artifact = directory/"sample/head.pt"
    artifact.parent.mkdir()
    artifact.write_bytes(b"frozen parameter fixture")
    freeze = artifact.with_name("freeze.json")
    freeze.write_text('{}\n')
    policies = {"no_further_fitting_or_selection": True, "confirmation_data_bound": False,
                    "confirmation_data_read": False, "original_corpus_holdout_read": False,
                    "runtime_sources": {}, "policies": {"sample": {"freeze_sha256": gc.sha(freeze),
                    "files": {"head.pt": gc.sha(artifact)}}}}
    policy_path = directory/"policies.json"
    policy_path.write_text(json.dumps(policies))
    inventory = directory/"files.json"
    inventory.write_text(json.dumps({"files": {"policies.json": gc.sha(policy_path),
        "sample/freeze.json": gc.sha(freeze), "sample/head.pt": gc.sha(artifact)}}))
    monkeypatch.setattr(gc, "MODEL_SHA", gc.sha(policy_path))
    monkeypatch.setattr(gc, "INVENTORY_SHA", gc.sha(inventory))
    return policies


def fake_previous(root):
    for version in gc.PRIOR_VERSIONS:
        directory = root/version
        manifest = {"version": version, "files": {}}
        splits = ("train", "validation") if version == "context_order_v1" else ("train", "validation", "confirmation")
        for split in splits:
            path = directory/(split+".pairs.jsonl")
            write(path, [gc.numeric_pair(101, "en", "identifier", 0)])
            manifest["files"][split] = {"pairs": 1, "sha256": gc.sha(path)}
        (directory/"manifest.json").write_text(json.dumps(manifest))


def test_complete_freezes_exclusions_and_immutable_build(tmp_path, monkeypatch):
    freeze, previous, out = tmp_path/"freeze", tmp_path/"previous", tmp_path/"confirmation"
    fake_freeze(freeze, monkeypatch)
    fake_previous(previous)
    manifest = gc.build(out, freeze, previous)
    assert set(manifest["files"]) == {"numeric", "context"}
    assert manifest["excluded_numeral_fingerprints"] == 1
    assert not manifest["model_predictions_consulted"] and not manifest["original_corpus_holdout_read"]
    assert {p.name for p in out.iterdir()} == {"numeric.pairs.jsonl", "context.pairs.jsonl", "manifest.json"}
    with pytest.raises(ValueError, match="immutable"):
        gc.build(out, freeze, previous)
    (freeze/"sample/head.pt").write_bytes(b"changed parameter fixture")
    with pytest.raises(ValueError, match="frozen policy file changed"):
        gc.verify_policy_freeze(freeze)
    old = previous/gc.PRIOR_VERSIONS[0]/"train.pairs.jsonl"
    old.write_text(old.read_text()+"\n")
    with pytest.raises(ValueError, match="prior construction file changed"):
        gc.prior_fingerprints(previous)


def test_construction_refuses_unfrozen_or_replaced_policy(tmp_path, monkeypatch):
    freeze = tmp_path/"freeze"
    policies = fake_freeze(freeze, monkeypatch)
    policies["no_further_fitting_or_selection"] = False
    (freeze/"policies.json").write_text(json.dumps(policies))
    with pytest.raises(ValueError, match="preregistered model-only freeze"):
        gc.verify_policy_freeze(freeze)
    monkeypatch.setattr(gc, "MODEL_SHA", gc.sha(freeze/"policies.json"))
    with pytest.raises(ValueError, match="frozen before"):
        gc.verify_policy_freeze(freeze)
