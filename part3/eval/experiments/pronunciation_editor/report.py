"""Exact constructed-target evaluation; no model judge or string-equality gate."""
from __future__ import annotations

from frontend.editor.facts import plans, realize, transform_operation, transform_record
from shared.rng import rng_for
from tagger.rule_chunker import chunk_facts


def rule_pick(row, *, fixes=True):
    text, lang = row["text"], row["lang"]
    lattice = plans(text, lang)
    if fixes:
        # Source syntax only. This shares exactly the learned editor's executor.
        complete = [p for p in lattice if p["operation"] in ("MONEY", "ORDINAL")]
        if complete:
            return max(complete, key=lambda p: p["end"]-p["start"])
    chunks = chunk_facts(text)
    if len(chunks) != 1:
        return lattice[0]
    chunk = chunks[0]
    op = {"AMT": "MONEY", "ID": "DIGITS", "NUM": "QUANTITY"}.get(chunk["type"])
    choices = [p for p in lattice if p["operation"] == op and
               (fixes or (p["start"], p["end"]) == (chunk["start"], chunk["end"]))]
    return max(choices, key=lambda p: p["end"]-p["start"]) if choices else lattice[0]


def prediction(row, plan):
    text = realize(row["text"], row["lang"], plan)
    group = [plan["start"], plan["end"]]
    return {"id": row["id"], "plan": plan, "spoken": text,
                "fact_correct": plan["fact"] == row["target_fact"],
                "operation_correct": plan["operation"] == row["target_operation"],
                "group_correct": group == row["target_span"],
                "complete_edit": plan["fact"] == row["target_fact"] and group == row["target_span"]
                              and plan["operation"] == row["target_operation"]}


def report(pairs, predictions):
    rows = [r for p in pairs for r in (p["original"], p["mutation"])]
    by_id = {p["id"]: p for p in predictions}
    if len(by_id) != len(predictions) or set(by_id) != {r["id"] for r in rows}:
        raise ValueError("complete unique paired predictions required")
    # Recompute checks from legal executed plans rather than trust stored flags.
    checked = {r["id"]: prediction(r, by_id[r["id"]]["plan"]) for r in rows}
    slices = {"all": rows}
    for field in ("lang", "kind", "format"):
        for value in sorted({r[field] for r in rows}):
            slices[field+":"+value] = [r for r in rows if r[field] == value]
    result = {}
    for name, part in slices.items():
        values = [checked[r["id"]] for r in part]
        result[name] = dict(n=len(part), **{k: sum(p[k] for p in values) for k in
                           ("fact_correct", "operation_correct", "group_correct", "complete_edit")})
        result[name]["accuracy"] = result[name]["complete_edit"]/len(part)
        result[name]["copied_unresolved"] = sum(p["plan"]["operation"] == "COPY" for p in values)
    both, consistent = 0, 0
    for pair in pairs:
        a, b = [checked[pair[side]["id"]] for side in ("original", "mutation")]
        both += a["complete_edit"] and b["complete_edit"]
        consistent += (a["plan"]["fact"] is not None and b["plan"]["fact"] is not None
                       and transform_record(a["plan"]["fact"], pair["relation"]) == b["plan"]["fact"]
                       and transform_operation(a["plan"]["operation"], pair["relation"]) == b["plan"]["operation"])
    return {"slices": result, "pairs": {"n": len(pairs), "both_correct": both,
                 "both_correct_fraction": both/len(pairs), "relation_consistent": consistent,
                 "relation_consistent_fraction": consistent/len(pairs)},
                 "label_origin": "mechanical_construction_not_human_pronunciation_or_naturalness"}


def baseline(pairs, *, fixes=True):
    return [prediction(row, rule_pick(row, fixes=fixes)) for p in pairs for row in (p["original"], p["mutation"])]


def paired_interval(pairs, left, right, *, samples=2000):
    a, b = [{r["id"]: r for r in predictions} for predictions in (left, right)]
    ids = {r["id"] for p in pairs for r in (p["original"], p["mutation"])}
    if set(a) != ids or set(b) != ids or len(a) != len(left) or len(b) != len(right):
        raise ValueError("paired interval requires the entire same cohort")
    differences = []
    for pair in pairs:
        value = 0
        for r in (pair["original"], pair["mutation"]):
            value += int(prediction(r, a[r["id"]]["plan"])["complete_edit"])-int(
                prediction(r, b[r["id"]]["plan"])["complete_edit"])
        differences.append(value/2)
    n = len(differences)
    rng = rng_for("editor_paired_bootstrap", str(n))
    draws = sorted(sum(differences[rng.randrange(n)] for _ in range(n))/n for _ in range(samples))
    return {"delta": sum(differences)/n, "ci95": [draws[int(samples*.025)], draws[int(samples*.975)]],
                "families": n, "samples": samples, "seed": 4, "selected_validation_descriptive": True,
                "positive_lower_bound": draws[int(samples*.025)] > 0}
