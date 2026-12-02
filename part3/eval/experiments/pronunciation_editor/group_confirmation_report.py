"""Complete frozen-group confirmation with family and source-block uncertainty."""
from __future__ import annotations

from collections import defaultdict

from frontend.experiments.pronunciation_editor.nearest_context import choose as nearest
from frontend.experiments.pronunciation_editor.positional_context import (
    choose as positional,
)
from shared.rng import rng_for

from .program_report import source_fixes
from .report import paired_interval, prediction, report, rule_pick

LEARNED = tuple(f"{head}_{arm}" for head in ("group", "index")
                for arm in ("original", "augmentation", "consistency"))
RAW_POLICIES = ("frozen_prefix", "descriptor_offsets", *LEARNED)
CONTRASTS = (
    ("group_consistency", "group_augmentation"),
    ("group_consistency_fixes", "group_augmentation_fixes"),
    ("group_augmentation", "index_augmentation"),
    ("group_augmentation_fixes", "index_augmentation_fixes"),
    ("group_augmentation", "group_original"),
    ("group_augmentation", "frozen_prefix"),
    ("group_augmentation", "descriptor_offsets"),
    ("group_augmentation", "frozen_json_program"),
    ("group_augmentation_fixes", "frozen_prefix_fixes"),
    ("group_augmentation_fixes", "incumbent_fixes"),
)


def complete_controls(pairs, predictions, cohort):
    rows = [r for p in pairs for r in (p["original"], p["mutation"])]
    required = {*RAW_POLICIES, "frozen_json_program", "incumbent_fixes"}
    if set(predictions) != required:
        raise ValueError("every frozen policy and strong control is required")
    result = dict(predictions)
    for name in RAW_POLICIES:
        values = {p["id"]: p for p in predictions[name]}
        report(pairs, predictions[name])  # rejects missing, extra and duplicate IDs
        result[name+"_fixes"] = [prediction(r, source_fixes(r, values[r["id"]]["plan"])) for r in rows]
    result["rule_fixes"] = [prediction(r, rule_pick(r)) for r in rows]
    if cohort == "context":
        for position in ("first", "last"):
            result[position] = [prediction(r, positional(r, position)) for r in rows]
        result["nearest"] = [prediction(r, nearest(r, rule_pick(r))) for r in rows]
    return result


def block_interval(groups, checked, left, right, *, name, samples=2000):
    """Resample complete blocks, retaining row weights when block sizes differ."""
    effects = []
    for _, rows in sorted(groups.items()):
        effects.append((sum(int(checked[left][r["id"]])-int(checked[right][r["id"]]) for r in rows), len(rows)))
    if not effects or any(n == 0 for _, n in effects):
        raise ValueError("nonempty complete source blocks required")
    rng = rng_for("group_confirmation_block_bootstrap", name, str(len(effects)))
    draws = []
    for _ in range(samples):
        drawn = [effects[rng.randrange(len(effects))] for _ in effects]
        draws.append(sum(d for d, _ in drawn)/sum(n for _, n in drawn))
    draws.sort()
    return {"delta": sum(d for d, _ in effects)/sum(n for _, n in effects),
        "equal_block_delta": sum(d/n for d, n in effects)/len(effects),
        "ci95": [draws[int(samples*.025)], draws[int(samples*.975)]],
        "blocks": len(effects), "improved_blocks": sum(d > 0 for d, _ in effects),
        "regressed_blocks": sum(d < 0 for d, _ in effects), "samples": samples, "seed": 4,
        "scope": "descriptive_fixed_source_blocks_not_population_language_inference"}


def summarize(pairs, predictions, cohort):
    if cohort not in ("numeric", "context"):
        raise ValueError("one declared confirmation cohort required")
    predictions = complete_controls(pairs, predictions, cohort)
    rows = [r for p in pairs for r in (p["original"], p["mutation"])]
    reports = {name: report(pairs, values) for name, values in predictions.items()}
    tables = {name: {p["id"]: p for p in values} for name, values in predictions.items()}
    checked = {name: {r["id"]: prediction(r, table[r["id"]]["plan"])["complete_edit"]
                       for r in rows} for name, table in tables.items()}
    blocks, structural = defaultdict(list), defaultdict(list)
    for r in rows:
        block = r["context_template"] if cohort == "context" else r["format_block"]
        blocks[block].append(r)
        structural[block.split(":", 1)[1]].append(r)
    by_block = {}
    for name in predictions:
        by_block[name] = {block: {"n": len(part), "complete_edit": sum(checked[name][r["id"]] for r in part)}
                          for block, part in sorted(blocks.items())}
    contrasts = {}
    for left, right in CONTRASTS:
        family = paired_interval(pairs, predictions[left], predictions[right])
        family.update(selected_validation_descriptive=False, scope="frozen_constructed_confirmation")
        contrasts[left+"_minus_"+right] = {"family": family,
            "language_blocks": block_interval(blocks, checked, left, right, name=cohort+"_language_blocks"),
            "structural_blocks": block_interval(structural, checked, left, right, name=cohort+"_structural_blocks")}
    strata = {}
    if cohort == "context":
        for position in ("first", "last"):
            subset = [p for p in pairs if p["original"]["asserted_role_position"] == position]
            ids = {r["id"] for p in subset for r in (p["original"], p["mutation"])}
            if any(p["mutation"]["asserted_role_position"] != position for p in subset):
                raise ValueError("both mutation sides must retain the role-position stratum")
            strata[position] = {name: report(subset, [p for p in values if p["id"] in ids])
                                for name, values in predictions.items()}
        if len(pairs) == 360 and any(reports[n]["slices"]["all"]["complete_edit"] != 360
                                    for n in ("first", "last", "nearest")):
            raise ValueError("preregistered source-only cue balance changed")
    result = {"reports": reports, "by_block": by_block, "contrasts": contrasts,
        "asserted_role_position": strata, "primary_loss_contrast": "group_consistency_minus_group_augmentation",
        "primary_representation_contrast": "group_augmentation_minus_index_augmentation",
        "no_fitting_or_selection_on_confirmation": True, "original_corpus_holdout_read": False,
        "scope": "constructed_numerical_formats_and_context_clauses_not_human_pronunciation",
        "limitation": "few_constructed_blocks; translated_clauses_are_not_independent_language_samples"}
    return result, predictions
