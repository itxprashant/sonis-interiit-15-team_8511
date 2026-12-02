"""Exact descriptor projection and no-fitting compression of frozen group heads."""
from __future__ import annotations

from fractions import Fraction

from frontend.editor.group_program import FEATURES

from .capacity_audit import row_basis, witness_inventory

POLICY = "frozen_wide_group_compression_replay_v1"
CAPACITY_SHA = "d2ce3b9f5030c8df2153261f36c2e7ad5eb65631656ad7dacf38ee136915bdde"
TRAINING_SHA = "24eb6ed7d403eed040475be9b6b6243012080b702de2436f2ce44df0865757db"
TRANSFER_SHA = "8f634bdeb5e50805866d2d4c56923cba09809ef2e43e9bdbc68277a16a5bd521"
EXPOSED_SHA = "4bae337044876f6b5bf24f8dc97a84e062bd439a8a64ca28e489cd46441acd83"
ARMS = ("wide_original", "wide_augmentation", "wide_consistency")
COUNTS = {"old_numeric_train": 2400, "old_numeric_validation": 720,
              "old_context_train": 5760, "old_context_validation": 1440,
              "exposed_numeric": 720, "exposed_context": 720}
TOLERANCE = .001
RUNTIME_FILES = (
    "frontend/experiments/pronunciation_editor/compact_basis.py",
    "frontend/experiments/pronunciation_editor/compact_inputs.py",
    "frontend/experiments/pronunciation_editor/program_compact.py",
    "eval/experiments/pronunciation_editor/compact_report.py",
    "frontend/experiments/pronunciation_editor/test_compact.py",
    "eval/experiments/pronunciation_editor/test_compact_report.py",
    "frontend/experiments/pronunciation_editor/capacity_audit.py",
    "frontend/experiments/pronunciation_editor/backbone_control.py",
    "frontend/experiments/pronunciation_editor/confirm.py",
    "frontend/experiments/pronunciation_editor/program_choice.py",
    "frontend/experiments/pronunciation_editor/program_residual.py",
    "frontend/experiments/pronunciation_editor/source_features.py",
    "eval/experiments/pronunciation_editor/source_report.py",
    "eval/experiments/pronunciation_editor/report.py",
    "frontend/editor/group_program.py", "frontend/editor/facts.py",
)


def certificate(capacity):
    """Check the rational RREF basis and its exact coordinate right inverse."""
    inventory, _ = witness_inventory()
    matrix = capacity["unique_descriptors"]
    copy = [int(name == "operation:COPY") for name in FEATURES]
    relative = [[a - b for a, b in zip(row, copy)] for row in matrix]
    reduced = row_basis(relative)
    if (capacity["feature_names"] != list(FEATURES) or matrix != [list(v) for v in sorted(inventory)]
            or reduced != capacity["relative_to_copy_basis"] or reduced["rank"] != 7):
        raise ValueError("unchanged witnessed rank-seven relative descriptor basis required")
    basis = [[Fraction(x) for x in row] for row in reduced["rref"]]
    pivots = reduced["pivot_columns"]
    injection = [[int(j == pivot) for pivot in pivots] for j in range(len(FEATURES))]
    if any(basis[i][p] != int(i == j) for i in range(7) for j, p in enumerate(pivots)):
        raise ValueError("RREF pivots must give an exact identity right inverse")
    # The frozen basis has only exactly representable integer entries. Do not
    # quietly generalize the numerical protocol to arbitrary rational bases.
    if any(x.denominator != 1 for row in basis for x in row):
        raise ValueError("the declared integer basis is required")
    result = {"feature_names": list(FEATURES), "rank": 7, "pivot_columns": pivots,
        "basis": [[str(x) for x in row] for row in basis], "injection": injection,
        "copy_descriptor": copy, "inventory": matrix, "right_inverse_exact": True,
        "all_relative_descriptors_reconstruct_exactly": True,
        "transform": "down=(B@up.double())@down.double(); cast_float32_once; up=C; bias=original",
        "common_absolute_score_shift_allowed": True}
    verify_descriptors(matrix, result)
    return result


def verify_descriptors(vectors, proof):
    """Reject an unseen descriptor or a difference outside the certified span."""
    basis = [[Fraction(x) for x in row] for row in proof["basis"]]
    inventory = {tuple(v) for v in proof["inventory"]}
    for vector in vectors:
        if len(vector) != len(FEATURES) or tuple(vector) not in inventory:
            raise ValueError("descriptor outside the audited legal inventory")
        difference = [Fraction(a) - b for a, b in zip(vector, proof["copy_descriptor"])]
        coordinates = [difference[j] for j in proof["pivot_columns"]]
        if any(sum(a * b[j] for a, b in zip(coordinates, basis)) != difference[j]
               for j in range(len(FEATURES))):
            raise ValueError("relative descriptor is outside the exact basis")


def compress(state, proof):
    """Transform on the allocated device; no examples, targets or optimizer."""
    import torch
    shapes = {"down.weight": (256, 5120), "up.weight": (11, 256), "bias": (11,)}
    if (set(state) != set(shapes) or any(tuple(state[k].shape) != v for k, v in shapes.items())
            or any(v.dtype != torch.float32 or not torch.isfinite(v).all() for v in state.values())
            or len({str(v.device) for v in state.values()}) != 1):
        raise ValueError("complete finite float32 rank256 checkpoint required")
    device = state["bias"].device
    basis = torch.tensor([[float(Fraction(x)) for x in row] for row in proof["basis"]],
                         dtype=torch.float64, device=device)
    with torch.no_grad():
        down = ((basis @ state["up.weight"].double()) @ state["down.weight"].double()).float()
        result = {"down.weight": down,
                  "up.weight": torch.tensor(proof["injection"], dtype=torch.float32, device=device),
                  "bias": state["bias"].detach().clone()}
    if sum(v.numel() for v in result.values()) != 35928 or any(not torch.isfinite(v).all() for v in result.values()):
        raise ValueError("finite declared compact checkpoint required")
    return result
