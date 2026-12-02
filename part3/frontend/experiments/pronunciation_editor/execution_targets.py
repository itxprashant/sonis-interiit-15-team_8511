"""Supervised positive execution classes; never an inference input or executor.

Exact accepted-output equality adds positive labels only. Other realizations
remain unverified. The projected plans deliberately omit executable fields.
"""
from __future__ import annotations

import copy

from frontend.editor.facts import key, plans, realize

POLICY = "positive_execution_supervision_v1"
ARMS = {
    "canonical_original": ("canonical", "original", "none"),
    "canonical_augmentation": ("canonical", "augmentation", "none"),
    "canonical_consistency": ("canonical", "augmentation", "legacy"),
    "execution_original": ("execution", "original", "none"),
    "execution_augmentation": ("execution", "augmentation", "none"),
    "execution_consistency_legacy": ("execution", "augmentation", "legacy"),
    "execution_consistency": ("execution", "augmentation", "quotient"),
}
CONTRASTS = (
    ("execution_augmentation", "canonical_augmentation"),
    ("execution_consistency", "execution_augmentation"),
    ("execution_consistency", "execution_consistency_legacy"),
    ("execution_consistency_legacy", "execution_augmentation"),
    ("canonical_consistency", "canonical_augmentation"),
    ("canonical_augmentation", "canonical_original"),
    ("execution_augmentation", "execution_original"),
)


def supervision(row, choices):
    legal = plans(row["text"], row["lang"])
    if len(choices) != len(legal) or sorted(map(key, choices)) != sorted(map(key, legal)):
        raise ValueError("complete unique source-bound candidates required")
    canonical = [i for i, p in enumerate(choices) if p["fact"] == row["target_fact"]
        and p["operation"] == row["target_operation"] and [p["start"], p["end"]] == row["target_span"]]
    if not canonical:
        raise ValueError("independent canonical target must be legal")
    signature = lambda p: {k: copy.deepcopy(p[k]) for k in ("fact", "operation", "group")}
    canonical_signature = signature(choices[canonical[0]])
    if any(signature(choices[i]) != canonical_signature for i in canonical):
        raise ValueError("one canonical fact/operation/group signature required")
    accepted = {realize(row["text"], row["lang"], choices[i], style=style)
                for i in canonical for style in ("literal", "expanded")}
    extra = [i for i, p in enumerate(choices) if i not in canonical
             and realize(row["text"], row["lang"], p) in accepted]
    positive = sorted(canonical + extra)
    # These views cannot be executed: no source bounds, number or currency.
    projected = [copy.deepcopy(canonical_signature) if i in positive else signature(p)
                 for i, p in enumerate(choices)]
    proofs = [{"candidate_index": i, "candidate": copy.deepcopy(choices[i]),
                   "default_output": realize(row["text"], row["lang"], choices[i]),
                   "accepted_outputs": sorted(accepted)} for i in extra]
    return {"id": row["id"], "canonical": canonical, "execution": positive,
                "loss_plans": projected, "additional_proofs": proofs,
                "target_informed": True, "inference_input": False}


def loss_view(prepared, target):
    if prepared["id"] != target["id"] or len(prepared["plans"]) != len(target["loss_plans"]):
        raise ValueError("aligned loss-only supervision required")
    return {"id": prepared["id"], "plans": copy.deepcopy(target["loss_plans"])}


def positive_statistics(pairs, predictions, targets):
    """Pure-CPU union accuracy and marginal NLL from complete saved logits."""
    import math

    rows = [r for p in pairs for r in (p["original"], p["mutation"])]
    table = {p["id"]: p for p in predictions}
    if len(table) != len(predictions) or set(table) != {r["id"] for r in rows}:
        raise ValueError("complete unique prediction rows required")
    correct, losses = 0, []
    for row in rows:
        pred, target = table[row["id"]], targets[row["id"]]
        logits = pred["logits"]
        if (not logits or any(not math.isfinite(x) for x in logits)
                or len(logits) != len(target["loss_plans"])
                or pred["pick"] != max(range(len(logits)), key=logits.__getitem__)):
            raise ValueError("complete finite legal argmax scores required")
        good = target["execution"]
        if not good or min(good) < 0 or max(good) >= len(logits):
            raise ValueError("positive execution indices required")
        correct += pred["pick"] in good
        top = max(logits)
        good_top = max(logits[i] for i in good)
        all_lse = top + math.log(sum(math.exp(x - top) for x in logits))
        good_lse = good_top + math.log(sum(math.exp(logits[i] - good_top) for i in good))
        losses.append(all_lse - good_lse)
    return {"n": len(rows), "verified_execution_union": correct, "accuracy": correct / len(rows),
                "mean_positive_set_nll": sum(losses) / len(losses),
                "scope": "canonical_program_or_sufficient_positive_full_execution_proof"}
