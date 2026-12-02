"""Construct new mechanical cohorts after the candidate-group policy freeze.

No model inference or selection. Targets come from construction arithmetic;
the unchanged source lattice only verifies coverage after target construction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.editor.facts import (
    atoms,
    fold_digits,
    plans,
    transform_operation,
    transform_record,
)
from shared.paths import EDITOR_DATA, ROOT
from shared.rng import rng_for

from .build import _CUR, _NATIVE, KINDS, LANGS, record

VERSION = "group_confirmation_v1"
MODEL_SHA = "3fc9bbcf7d7c56bf9a00d48a441cf7924282b9b4f2b2c054b95d83a372a097e6"
INVENTORY_SHA = "76ac7be78a910cd2748bfa168d12141dd866d877f8447864edb451992dc3fdea"
PRIOR_VERSIONS = ("mechanical_editor_v1", "context_scope_v2", "context_order_v1", "context_confirmation_v3")
MUTATIONS = ("context", "identifier_zero", "quantity_zero", "identifier_value", "quantity_value")
FRAMES = {
    "en": {"money": "Approve {x} for the revised allocation.",
               "identifier": "Use {x} as the ticket identifier.",
               "quantity": "The shipment contains {x} units.",
               "ordinal": "Stop at the {x} entry in this list."},
    "hi": {"money": "संशोधित आवंटन के लिए {x} मंज़ूर करें।",
               "identifier": "टिकट की पहचान के लिए {x} दर्ज करें।",
               "quantity": "इस खेप में {x} इकाइयाँ हैं।",
               "ordinal": "सूची की {x} पंक्ति पर रुकें।"},
    "ta": {"money": "திருத்திய ஒதுக்கீட்டிற்கு {x} ஒப்புதல் அளிக்கவும்.",
               "identifier": "சீட்டின் அடையாளக் குறியீடாக {x} பயன்படுத்தவும்.",
               "quantity": "இந்தத் தொகுப்பில் {x} அலகுகள் உள்ளன.",
               "ordinal": "பட்டியலில் உள்ள {x} பதிவில் நிறுத்தவும்."},
}
ROLES = {"en": ("reference code", "item count"),
         "hi": ("पहचान कोड", "कुल गिनती"),
         "ta": ("அடையாளக் குறியீடு", "மொத்த எண்ணிக்கை")}
CLAUSES = {
    "en": (
        "The {positive} field is filled; the {negative} field is empty; the filled field contains {x}.",
        "{x} is the value in the filled field; the {positive} field is filled and the {negative} field is blank.",
        "The {negative} field is blank; the {positive} field is filled; its value is {x}.",
        "{x} is in the filled field; the {negative} field is blank and the {positive} field is filled.",
    ),
    "hi": (
        "{positive} वाला खाना भरा है; {negative} वाला खाना खाली है; भरे हुए खाने का मान {x} है।",
        "{x} भरे हुए खाने का मान है; {positive} वाला खाना भरा है और {negative} वाला खाली है।",
        "{negative} वाला खाना खाली है; {positive} वाला खाना भरा है; उसका मान {x} है।",
        "{x} भरे हुए खाने का मान है; {negative} वाला खाना खाली है और {positive} वाला भरा है।",
    ),
    "ta": (
        "{positive} புலம் நிரப்பப்பட்டுள்ளது; {negative} புலம் காலியாக உள்ளது; நிரப்பப்பட்ட புலத்தின் மதிப்பு {x}.",
        "{x} என்பது நிரப்பப்பட்ட புலத்தின் மதிப்பு; {positive} புலம் நிரப்பப்பட்டுள்ளது, {negative} புலம் காலியாக உள்ளது.",
        "{negative} புலம் காலியாக உள்ளது; {positive} புலம் நிரப்பப்பட்டுள்ளது; அதன் மதிப்பு {x}.",
        "{x} என்பது நிரப்பப்பட்ட புலத்தின் மதிப்பு; {negative} புலம் காலியாக உள்ளது, {positive} புலம் நிரப்பப்பட்டுள்ளது.",
    ),
}
# Only explicit construction cues, matching the already fixed diagnostic controls.
CUES = {"DIGITS": frozenset(("code", "कोड", "குறியீடு")),
        "QUANTITY": frozenset(("count", "गिनती", "எண்ணிக்கை"))}
SCALES = {1000: ("thousand", "हजार", "ஆயிரம்"),
          1000000: ("million", "मिलियन", "மில்லியன்"),
          10000000: ("crore", "करोड़", "கோடி")}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_policy_freeze(directory):
    directory = Path(directory)
    if sha(directory/"policies.json") != MODEL_SHA or sha(directory/"files.json") != INVENTORY_SHA:
        raise ValueError("the preregistered model-only freeze is required")
    frozen = json.loads((directory/"policies.json").read_text())
    inventory = json.loads((directory/"files.json").read_text())["files"]
    if (not frozen["no_further_fitting_or_selection"] or frozen["confirmation_data_bound"]
            or frozen["confirmation_data_read"] or frozen["original_corpus_holdout_read"]):
        raise ValueError("policies must have been frozen before new confirmation construction")
    expected = {"policies.json": MODEL_SHA}
    for name, policy in frozen["policies"].items():
        expected[name+"/freeze.json"] = policy["freeze_sha256"]
        expected.update({name+"/"+file: digest for file, digest in policy["files"].items()})
    if inventory != expected:
        raise ValueError("incomplete model-only file inventory")
    for file, digest in inventory.items():
        path = directory/file
        if not path.resolve().is_relative_to(directory.resolve()) or sha(path) != digest:
            raise ValueError("frozen policy file changed: "+file)
    for file, digest in frozen["runtime_sources"].items():
        if sha(ROOT/file) != digest:
            raise ValueError("frozen runtime source changed: "+file)
    return frozen


def fingerprint(text):
    numbers = [a["text"] for a in atoms(text) if a["kind"] == "number"]
    if len(numbers) != 1:
        raise ValueError("exactly one numerical anchor required for exclusion")
    # This normalization is used ONLY for family exclusion, never editing IDs.
    return fold_digits(numbers[0]).replace(",", "").replace(".", "").lstrip("0") or "0"


def prior_fingerprints(root):
    excluded, bindings = set(), {}
    for version in PRIOR_VERSIONS:
        directory = Path(root)/version
        manifest = json.loads((directory/"manifest.json").read_text())
        if manifest["version"] != version:
            raise ValueError("wrong exclusion version")
        expected_splits = {"train", "validation"} if version == "context_order_v1" else {"train", "validation", "confirmation"}
        if set(manifest["files"]) != expected_splits:
            raise ValueError("complete earlier constructed splits required for exclusion")
        files = {}
        for split, info in manifest["files"].items():
            path = directory/(split+".pairs.jsonl")
            if sha(path) != info["sha256"]:
                raise ValueError("prior construction file changed: "+str(path))
            pairs = read(path)
            if len(pairs) != info["pairs"]:
                raise ValueError("prior construction count changed")
            for pair in pairs:
                excluded.update(fingerprint(pair[side]["text"]) for side in ("original", "mutation"))
            files[split] = info["sha256"]
        bindings[version] = {"manifest_sha256": sha(directory/"manifest.json"), "files": files}
    return excluded, bindings


def native(text, lang):
    return text.translate(str.maketrans("0123456789", _NATIVE[lang]))


def indian(number):
    digits = str(number)
    if len(digits) <= 3:
        return digits
    prefix, last = digits[:-3], digits[-3:]
    groups = []
    while prefix:
        groups.append(prefix[-2:]); prefix = prefix[:-2]
    return ",".join([*groups[::-1], last])


def decimal(units, grouping=None):
    whole, frac = divmod(units, 1000)
    formatted = f"{whole:,}" if grouping == "western" else indian(whole) if grouping == "indian" else str(whole)
    return formatted+f".{frac:03d}"


def row(family, side, lang, kind, stem, surface, target, operation, frame, fmt, cohort):
    before, after = frame.split("{x}")
    text = before+surface+after
    span = [len(before), len(before)+len(surface)]
    result = {"id": family+":"+side, "family_id": family, "split": "confirmation", "lang": lang,
                  "kind": kind, "stem_id": str(stem), "format": fmt, "format_block": f"{lang}:{kind}:{fmt}",
                  "cohort": cohort, "text": text, "target_fact": target, "target_operation": operation,
                  "target_span": span, "provenance": {"origin": "mechanical_construction", "spec": VERSION,
                  "human_gold": False, "model_judge": False, "incumbent_reading_target": False}}
    if not any(p["fact"] == target and p["operation"] == operation and [p["start"], p["end"]] == span
               for p in plans(text, lang)):
        raise ValueError("declared construction exceeds unchanged source lattice: "+result["id"])
    return result


def checked_pair(family, left, right, relation):
    if (transform_record(left["target_fact"], relation) != right["target_fact"]
            or transform_operation(left["target_operation"], relation) != right["target_operation"]):
        raise ValueError("constructed relation contradicts absolute targets")
    return {"id": family, "original": left, "mutation": right, "relation": relation}


def numeric_pair(stem, lang, kind, index):
    family = f"{VERSION}:numeric:{lang}:{kind}:{stem}"
    frame = other_frame = FRAMES[lang]["identifier" if kind == "context" else kind]
    changed = stem+17
    relation = {"kind": "value", "ratio": str(Fraction(changed, stem)), "after_digits": str(changed)}
    if kind == "money":
        form, currency = index % 6, tuple(_CUR)[index//6]
        symbol, *names = _CUR[currency]
        local_currency = names[LANGS.index(lang)]
        scale = (10000000, 10000000, 1000000, 1000000, 1000, 100000)[form]
        before_units, after_units = stem, changed
        if form == 4:
            before_units, after_units = stem*100+125, changed*100+375
        elif form == 5:
            before_units, after_units = stem*1000+125, changed*1000+625
        def render(units):
            coefficient = decimal(units, "western" if form == 4 else "indian" if form == 5 else None)
            if form == 0:
                return currency+" "+coefficient+" crore"
            if form == 1:
                return local_currency+" "+native(coefficient, lang)+" "+SCALES[10000000][LANGS.index(lang)]
            if form == 2:
                return coefficient+" million "+symbol
            if form == 3:
                return native(coefficient, lang)+"\u00a0"+SCALES[1000000][LANGS.index(lang)]+"\u00a0"+currency
            return (symbol if form == 4 else currency+" ")+coefficient+(" thousand" if form == 4 else " lakh")
        source, other = render(before_units), render(after_units)
        target = record("money", before_units*scale, 1000, currency=currency)
        second = record("money", after_units*scale, 1000, currency=currency)
        operation = other_op = "MONEY"
        relation = {"kind": "value", "ratio": str(Fraction(after_units, before_units))}
        fmt = ("iso_before_crore", "native_before_native_crore", "symbol_after_million",
               "iso_after_native_million_nbsp", "symbol_western_thousand", "iso_indian_lakh")[form]
    elif kind in ("identifier", "context"):
        source, other = "0"+str(stem), "00"+str(stem) if kind == "identifier" else "0"+str(stem)
        target = record("identifier", source)
        second = record("identifier", other) if kind == "identifier" else record("quantity", stem)
        operation, other_op = "DIGITS", "DIGITS" if kind == "identifier" else "QUANTITY"
        relation = {"kind": "leading_zero"} if kind == "identifier" else {"kind": "context", "digits": source}
        use_native = index % 2 == 1 and lang != "en"
        if use_native:
            source, other = native(source, lang), native(other, lang)
        fmt = "native_digits" if use_native else "ascii_digits"
        if kind == "context":
            other_frame = FRAMES[lang]["quantity"]
        elif index % 4 in (2, 3):
            wrapper = "({x})" if index % 4 == 2 else '"{x}"'
            frame = other_frame = frame.replace("{x}", wrapper)
            fmt += "_parentheses" if index % 4 == 2 else "_quotes"
    elif kind == "quantity":
        form = index % 6
        source, other = str(stem), str(changed)
        target, second = record(kind, stem), record(kind, changed)
        if form in (1, 2):
            source, other = (f"{stem:,}", f"{changed:,}") if form == 1 else (indian(stem), indian(changed))
        elif form == 3:
            source, other = native(source, lang), native(other, lang)
        elif form == 4:
            source, other = "0"+str(stem), "00"+str(stem)
            second, relation = target, {"kind": "leading_zero"}
        elif form == 5:
            scale = 1000000 if index//6 < 2 else 1000
            local = index//6 % 2 == 1
            suffix = SCALES[scale][LANGS.index(lang) if local else 0]
            source, other = decimal(stem)+" "+suffix, decimal(changed)+" "+suffix
            if local:
                source, other = native(source, lang), native(other, lang)
            target, second = record(kind, stem*scale, 1000), record(kind, changed*scale, 1000)
        operation = other_op = "QUANTITY"
        fmt = ("plain", "western_comma", "indian_comma", "native_digits" if lang != "en" else "ascii_control",
               "leading_zero", "scaled_coefficient")[form]
    elif kind == "ordinal":
        def suffix(n):
            return ("th" if n % 100 in (11, 12, 13) else {1:"st", 2:"nd", 3:"rd"}.get(n % 10, "th")) if lang == "en" else {"hi":"वीं", "ta":"வது"}[lang]
        source, other = str(stem)+suffix(stem), str(changed)+suffix(changed)
        use_native = index % 2 == 1 and lang != "en"
        if use_native:
            source, other = native(source, lang), native(other, lang)
        fmt = "native_suffix" if use_native else "ascii_suffix"
        if index % 4 >= 2:
            frame = other_frame = frame.replace("{x}", "({x})")
            fmt += "_parentheses"
        target, second = record(kind, stem), record(kind, changed)
        operation = other_op = "ORDINAL"
    else:
        raise ValueError("unknown numeric kind")
    return checked_pair(family,
        row(family, "original", lang, kind, stem, source, target, operation, frame, fmt, "numeric"),
        row(family, "mutation", lang, kind, stem, other, second, other_op, other_frame, fmt, "numeric"), relation)


def context_pair(stem, lang, kind, clause, repeat):
    if kind not in MUTATIONS or clause not in range(4) or repeat not in range(6):
        raise ValueError("invalid preregistered context cell")
    family = f"{VERSION}:context:{lang}:{clause}:{kind}:{stem}"
    is_identifier = kind.startswith("identifier") or (kind == "context" and repeat % 2 == 0)
    digits = "0"+str(stem)
    changed_digits = "0"+digits if kind.endswith("zero") else "0"+str(stem+17) if kind.endswith("value") else digits
    left_op = "DIGITS" if is_identifier else "QUANTITY"
    right_op = ("QUANTITY" if is_identifier else "DIGITS") if kind == "context" else left_op
    if kind == "context":
        relation = {"kind": "context", "digits": digits}
    elif kind.endswith("zero"):
        relation = {"kind": "leading_zero"}
    else:
        relation = {"kind": "value", "ratio": str(Fraction(stem+17, stem)), "after_digits": changed_digits}
    rows = []
    for side, number, operation in (("original", digits, left_op), ("mutation", changed_digits, right_op)):
        roles = ROLES[lang] if operation == "DIGITS" else ROLES[lang][::-1]
        frame = CLAUSES[lang][clause].format(positive=roles[0], negative=roles[1], x="{x}")
        target = record("identifier", number) if operation == "DIGITS" else record("quantity", int(number))
        use_native = (repeat+clause) % 2 == 1 and lang != "en"
        surface = native(number, lang) if use_native else number
        r = row(family, side, lang, kind, stem, surface, target, operation, frame,
                "native_digits" if use_native else "ascii_digits", "context")
        r.update(context_template=f"{lang}:{VERSION}:{clause}",
                 base_context_template=f"{lang}:{VERSION}:{clause}",
                 asserted_role_position="first" if clause < 2 else "last",
                 nearest_cue_correct=clause in (1, 2))
        rows.append(r)
    if kind == "context":
        bags = [Counter(a["text"].casefold() for a in atoms(r["text"])) for r in rows]
        if bags[0] != bags[1]:
            raise ValueError("role mutation must preserve the exact atom multiset")
    return checked_pair(family, *rows, relation)


def cue_audit(pairs):
    """Construction balance only; no model predictions or target-derived cues."""
    counts = defaultdict(Counter)
    for pair in pairs:
        for side in ("original", "mutation"):
            r = pair[side]
            tokens = atoms(r["text"])
            anchor = next(i for i, a in enumerate(tokens) if a["kind"] == "number")
            cues = [(i, op) for i, a in enumerate(tokens) for op, words in CUES.items()
                    if a["text"].casefold() in words]
            if len(cues) != 2 or len({op for _, op in cues}) != 2:
                raise ValueError("construction needs exactly two opposing explicit cues")
            nearest_distance = min(abs(i-anchor) for i, _ in cues)
            nearest = {op for i, op in cues if abs(i-anchor) == nearest_distance}
            if len(nearest) != 1:
                raise ValueError("no nearest-cue ties permitted in construction")
            choices = {"first": cues[0][1], "last": cues[-1][1], "nearest": nearest.pop()}
            if ((choices["first"] == r["target_operation"]) != (r["asserted_role_position"] == "first")
                    or (choices["nearest"] == r["target_operation"]) != r["nearest_cue_correct"]):
                raise ValueError("clause failed its declared positional balance")
            for group in ("all", r["lang"]):
                counts[group]["rows"] += 1
                for name, choice in choices.items():
                    counts[group][name] += choice == r["target_operation"]
    for values in counts.values():
        if any(2*values[name] != values["rows"] for name in ("first", "last", "nearest")):
            raise ValueError("all fixed cue controls must have exactly 50% accuracy")
    return {k: dict(v) for k, v in sorted(counts.items())}


def construct(excluded):
    pool = list(range(500001, 900000))
    rng_for(VERSION, "global_numeral_families").shuffle(pool)
    remaining = iter(pool)
    used, rejected = set(excluded), []
    cohorts = {"numeric": [], "context": []}
    def take(cohort, make):
        for stem in remaining:
            pair = make(stem)
            marks = {fingerprint(pair[side]["text"]) for side in ("original", "mutation")}
            if marks & used:
                rejected.append({"stem": stem, "cohort": cohort, "reason": "numeral_family_collision"})
                continue
            used.update(marks)
            cohorts[cohort].append(pair)
            return
        raise ValueError("exhausted deterministic fresh-numeral pool")
    for lang in LANGS:
        for kind in KINDS:
            for index in range(24):
                take("numeric", lambda stem, lang=lang, kind=kind, index=index: numeric_pair(stem, lang, kind, index))
        for clause in range(4):
            for kind in MUTATIONS:
                for repeat in range(6):
                    take("context", lambda stem, lang=lang, kind=kind, clause=clause, repeat=repeat: context_pair(stem, lang, kind, clause, repeat))
    audit = cue_audit(cohorts["context"])
    if any(len(pairs) != 360 for pairs in cohorts.values()):
        raise ValueError("complete preregistered cohort counts required")
    return cohorts, audit, rejected


def build(out, model_freeze, previous_root):
    out = Path(out)
    if out.exists():
        raise ValueError("new immutable confirmation directory required")
    verify_policy_freeze(model_freeze)
    excluded, bindings = prior_fingerprints(previous_root)
    cohorts, balance, rejected = construct(excluded)
    manifest = {"version": VERSION, "seed": 4, "label_origin": "mechanical_not_human_or_model_gold",
        "model_policy_sha256": MODEL_SHA, "model_inventory_sha256": INVENTORY_SHA,
        "model_predictions_consulted": False, "original_corpus_holdout_read": False,
        "no_train_or_validation_product": True, "excluded_numeral_fingerprints": len(excluded),
        "exclusion_bindings": bindings, "construction_rejections": rejected,
        "constructor_sha256": sha(Path(__file__)), "oracle_sha256": sha(Path(__file__).with_name("build.py")),
        "runtime_lattice_sha256": sha(ROOT/"frontend/editor/facts.py"),
        "scope": "constructed_single_anchor_mechanical_generalization_not_human_or_natural_corpus_gold",
        "cue_balance": balance, "files": {}}
    for name, pairs in cohorts.items():
        path = out/(name+".pairs.jsonl")
        write(path, pairs)
        rows = [p[s] for p in pairs for s in ("original", "mutation")]
        manifest["files"][name] = {"pairs": len(pairs), "rows": len(rows), "sha256": sha(path), "sealed": True,
            "formats": dict(sorted(Counter(r["format_block"] for r in rows).items())),
            "clauses": dict(sorted(Counter(r["context_template"] for r in rows if "context_template" in r).items()))}
    (out/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2)+"\n")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=EDITOR_DATA/"out"/VERSION)
    p.add_argument("--model-freeze", type=Path, required=True)
    p.add_argument("--previous-root", type=Path, default=EDITOR_DATA/"out")
    a = p.parse_args()
    manifest = build(a.out, a.model_freeze, a.previous_root)
    print(json.dumps({k: manifest[k] for k in ("version", "model_policy_sha256", "cue_balance", "files")}, indent=2))


if __name__ == "__main__":
    main()
